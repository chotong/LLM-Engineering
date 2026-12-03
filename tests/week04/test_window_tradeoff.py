"""Tests for the provided Week 4 window-tradeoff run: arithmetic, the record, the plot."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load():
    path = ROOT / "exercises" / "week-04" / "window_tradeoff.py"
    spec = importlib.util.spec_from_file_location("w04_window_tradeoff", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tradeoff = _load()


def _schema():
    return json.loads(tradeoff.SCHEMA_PATH.read_text(encoding="utf-8"))


def test_the_semantic_fraction_counts_the_band_pairs_at_both_points():
    assert tradeoff.semantic_pair_fraction(1024, 256) == 229_504 / 1024**2
    assert tradeoff.semantic_pair_fraction(8192, 1024) == 7_864_832 / 8192**2
    assert tradeoff.semantic_pair_fraction(8, 8) == 36 / 64  # w = S is causal: S(S+1)/2


def test_cached_positions_keep_s_per_full_layer_and_w_per_local_one():
    counts = {name: tradeoff.cached_positions(types, 8192, 1024)
              for name, types in tradeoff.STACKS.items()}
    assert counts == {"dense": 65_536, "all-local": 8_192, "interleaved": 22_528}


def test_a_cpu_run_writes_a_schema_valid_record_with_every_kernel_unmeasured(tmp_path):
    out = tmp_path / "evidence"
    assert tradeoff.main(["--device", "cpu", "--out", str(out),
                          "--asset-dir", str(tmp_path / "missing")]) == 0
    record = json.loads((out / tradeoff.RECORD_NAME).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(_schema()).validate(record)

    assert [(p["sequence_length"], p["window"], p["kernel"]) for p in record["kernels"]] == [
        (s, w, k) for s, w in tradeoff.POINTS for k in tradeoff.KERNELS
    ]
    assert {point["reason"] for point in record["kernels"]} == {"cuda_unavailable"}
    assert record["trio"]["reason"] == "asset_missing"
    assert record["cached_positions"]["interleaved"]["positions"] == 22_528
    assert record["plot"]["sha256"] == hashlib.sha256(
        (out / tradeoff.PLOT_NAME).read_bytes()).hexdigest()
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [tradeoff.RECORD_NAME, tradeoff.PLOT_NAME])


def _asset(tmp_path):
    asset = {
        "asset_id": tradeoff.TRIO_ASSET_ID, "window": 64,
        "buckets": [[0, 64], [64, 505], [505, 1024]],
        "arms": [{"name": name, "layer_types": tradeoff.STACKS[name],
                  "heldout_perplexity": 20.0 + i, "bucket_loss": [3.0, 3.1, 3.2 + i],
                  "config_fingerprint": "0" * 64}
                 for i, name in enumerate(("dense", "all-local", "interleaved"))],
    }
    path = tmp_path / tradeoff.TRIO_NAME
    path.write_text(json.dumps(asset, indent=2) + "\n", encoding="utf-8")
    return path


def test_the_trio_section_reads_the_asset_and_names_its_digest(tmp_path):
    path = _asset(tmp_path)
    section = tradeoff.read_trio(tmp_path)
    assert section["asset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [arm["name"] for arm in section["arms"]] == ["dense", "all-local", "interleaved"]
    assert "config_fingerprint" not in section["arms"][0]

    out = tmp_path / "evidence"
    assert tradeoff.main(["--device", "cpu", "--out", str(out), "--asset-dir", str(tmp_path)]) == 0
    record = json.loads((out / tradeoff.RECORD_NAME).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(_schema()).validate(record)
    assert "reason" not in record["trio"]


def test_the_record_is_validated_before_it_is_written(tmp_path, monkeypatch):
    real = tradeoff.run_protocol

    def one_kernel_short(*args, **kwargs):
        record = real(*args, **kwargs)
        record["kernels"].pop()
        return record

    monkeypatch.setattr(tradeoff, "run_protocol", one_kernel_short)
    out = tmp_path / "evidence"
    with pytest.raises(jsonschema.ValidationError):
        tradeoff.main(["--device", "cpu", "--out", str(out),
                       "--asset-dir", str(tmp_path / "missing")])
    assert not (out / tradeoff.RECORD_NAME).exists()
