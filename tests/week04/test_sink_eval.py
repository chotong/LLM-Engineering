"""Tests for the Week 4 retained-sink perplexity evaluation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from llm_engineering.model.attention import causal_mask
from llm_engineering.model.transformer import Transformer
from llm_engineering.utils.config import ModelConfig


ROOT = Path(__file__).resolve().parents[2]


def _load_sink_eval():
    """Import the pair-owned script by path; it is not an installed module."""
    path = ROOT / "exercises" / "week-04" / "sink_eval.py"
    spec = importlib.util.spec_from_file_location("w04_sink_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sink_eval = _load_sink_eval()


def _tiny_model(vocab_size: int = 64) -> Transformer:
    """Two blocks at 32 wide: small enough to run twice in a test, deep enough to mask."""
    torch.manual_seed(0)
    config = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=96,
        vocab_size=vocab_size,
        max_context_length=128,
        pos_encoding="rope",
    )
    return Transformer(config).eval()


def _write_trace(asset_dir: Path, **overrides) -> Path:
    """A synthetic three-file asset whose declared digests match its own bytes."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = asset_dir / "sink-model.pt"
    slice_file = asset_dir / "sink-slice.npy"
    checkpoint.write_bytes(b"not a real checkpoint")
    slice_file.write_bytes(b"not a real slice")
    trace = {
        "asset_id": "course-asset:w04-sink-trace/v1",
        "window": 256,
        "sink_positions": [0, 1, 2, 3],
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "slice": slice_file.name,
        "slice_sha256": hashlib.sha256(slice_file.read_bytes()).hexdigest(),
        "attention_mass": [[[0.5, 0.5], [0.5, 0.5]]],
        "config": {"model": {"d_model": 256}},
        "config_fingerprint": "0" * 64,
        "tokenizer_name": "PleIAs/Monad",
        "tokenizer_revision": "d8fce6b01ee5c5575bf00a74f6e6463ab5796112",
        "seed": 1234,
    }
    trace.update(overrides)
    path = asset_dir / "sink-trace.json"
    path.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("batch", [1, 2])
def test_the_sink_mask_adds_the_named_columns_and_stays_causal(batch):
    valid = torch.ones(batch, 8, dtype=torch.bool)
    mask = sink_eval.sink_mask(valid, window=3, sink_positions=[0, 1])
    band = causal_mask(valid, window=3)
    assert mask.shape == band.shape == (batch, 1, 8, 8)
    assert (mask & ~band)[0, 0].sum() > 0              # the sinks widened it
    upper = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
    assert not (mask[0, 0] & upper).any()              # and never above the diagonal


@pytest.mark.parametrize("batch", [1, 2])
def test_retaining_no_sinks_reproduces_the_window_only_mask(batch):
    valid = torch.ones(batch, 6, dtype=torch.bool)
    assert torch.equal(sink_eval.sink_mask(valid, 3, []), causal_mask(valid, window=3))


@pytest.mark.parametrize("batch", [1, 2])
def test_the_sink_mask_is_the_window_mask_plus_exactly_the_named_columns(batch):
    """Every added key is a named sink at or before its query, and nothing else moves."""
    valid = torch.ones(batch, 8, dtype=torch.bool)
    sinks = [0, 1]
    mask = sink_eval.sink_mask(valid, window=3, sink_positions=sinks)
    band = causal_mask(valid, window=3)
    index = torch.arange(8)
    named = torch.zeros(8, dtype=torch.bool)
    named[sinks] = True
    expected = band | (named[None, :] & (index[None, :] <= index[:, None]))[None, None]
    assert torch.equal(mask, expected)
    assert not (band & ~mask).any()                    # the window is never narrowed


def test_a_padded_row_gains_no_sink_key():
    """A sink column is still a key: a padded query or a padded sink stays blocked."""
    valid = torch.tensor([[True, True, True, False, False, False]])
    mask = sink_eval.sink_mask(valid, window=2, sink_positions=[0, 4])
    assert not mask[0, 0, 3:].any()                    # padded queries read nothing
    assert not mask[0, 0, :, 4].any()                  # and a padded sink is unreadable
    assert mask[0, 0, 2, 0]                            # the real sink is retained


def test_the_sink_mask_does_not_broadcast_the_batch_into_the_head_axis():
    """`valid` is [B, S] and the mask is [B, 1, S, S]: a right-aligned `&` gives [B, B, S, S]."""
    valid = torch.tensor([[True] * 6, [True, True, True, True, False, False]])
    mask = sink_eval.sink_mask(valid, window=2, sink_positions=[0])
    assert mask.shape == (2, 1, 6, 6)
    assert mask[0, 0, 5, 0]                            # row 0 is unpadded, so it keeps the sink
    assert not mask[1, 0, 5].any()                     # row 1's query 5 is padding


def test_both_perplexities_are_finite_over_the_scored_positions():
    """A 65-token slice scores 64 positions, and the window-only arm is plain cross-entropy."""
    model = _tiny_model()
    torch.manual_seed(1)
    slice_ids = torch.randint(0, 64, (65,))

    result = sink_eval.evaluate(model, slice_ids, window=8, sink_positions=[0, 1])

    assert set(result) == {"window_only", "with_sinks", "full_context"}
    assert math.isfinite(result["window_only"])
    assert math.isfinite(result["with_sinks"])
    assert math.isfinite(result["full_context"])
    assert result["window_only"] != result["with_sinks"]

    inputs, targets = slice_ids[:-1][None], slice_ids[1:][None]
    assert targets.shape == (1, 64)
    valid = torch.ones_like(inputs, dtype=torch.bool)
    with torch.no_grad():
        logits = model(inputs, attn_mask=causal_mask(valid, window=8))
    expected = torch.exp(
        F.cross_entropy(logits.float().reshape(-1, 64), targets.reshape(-1))
    )
    assert math.isclose(result["window_only"], expected.item(), rel_tol=1e-5)


def test_retaining_no_sinks_reproduces_the_window_only_perplexity():
    model = _tiny_model()
    torch.manual_seed(2)
    slice_ids = torch.randint(0, 64, (65,))
    result = sink_eval.evaluate(model, slice_ids, window=8, sink_positions=[])
    assert result["window_only"] == result["with_sinks"]


def test_load_trace_returns_the_window_and_the_sink_positions_it_declares(tmp_path):
    _write_trace(tmp_path, window=128, sink_positions=[0, 3])
    trace = sink_eval.load_trace(tmp_path)
    assert trace["window"] == 128
    assert trace["sink_positions"] == [0, 3]
    assert trace["asset_id"] == "course-asset:w04-sink-trace/v1"


def test_load_trace_rejects_a_checkpoint_whose_bytes_changed(tmp_path):
    _write_trace(tmp_path)
    (tmp_path / "sink-model.pt").write_bytes(b"a different checkpoint")
    with pytest.raises(ValueError, match="sink-model.pt"):
        sink_eval.load_trace(tmp_path)


def test_load_trace_rejects_a_slice_whose_bytes_changed(tmp_path):
    _write_trace(tmp_path)
    (tmp_path / "sink-slice.npy").write_bytes(b"a different slice")
    with pytest.raises(ValueError, match="sink-slice.npy"):
        sink_eval.load_trace(tmp_path)


def test_load_trace_names_the_key_a_trace_is_missing(tmp_path):
    path = _write_trace(tmp_path)
    trace = json.loads(path.read_text(encoding="utf-8"))
    del trace["sink_positions"]
    path.write_text(json.dumps(trace) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sink_positions"):
        sink_eval.load_trace(tmp_path)


def test_load_trace_reports_a_missing_asset_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        sink_eval.load_trace(tmp_path / "absent")


def test_the_full_context_perplexity_is_the_plain_causal_one():
    model = _tiny_model()
    torch.manual_seed(3)
    slice_ids = torch.randint(0, 64, (65,))
    result = sink_eval.evaluate(model, slice_ids, window=8, sink_positions=[0])

    inputs, targets = slice_ids[:-1][None], slice_ids[1:][None]
    with torch.no_grad():
        logits = model(inputs, attn_mask=causal_mask(torch.ones_like(inputs, dtype=torch.bool)))
    expected = torch.exp(F.cross_entropy(logits.float().reshape(-1, 64), targets.reshape(-1)))
    assert math.isclose(result["full_context"], expected.item(), rel_tol=1e-5)
