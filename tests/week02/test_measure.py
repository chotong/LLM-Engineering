"""Tests for the Week 2 measurement protocol."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import time

import jsonschema
import torch

from llm_engineering.model.transformer import Transformer
from llm_engineering.utils.config import ModelConfig


ROOT = Path(__file__).resolve().parents[2]
SPEC = ModelConfig(n_heads=1, n_layers=1, pos_encoding="sinusoidal")
WINDOWS_NEEDED = 1600
FP32_ASSUMPTIONS = {
    "b_param": 4, "b_grad": 4, "b_act": 4, "b_attn": 4, "b_logits": 4,
    "kappa": 4, "n_attn": 2, "master_weights": 0,
}


def _load_measure():
    """Import the pair-owned script by path; it is not an installed module."""
    path = ROOT / "exercises" / "week-02" / "measure.py"
    spec = importlib.util.spec_from_file_location("w02_measure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


measure = _load_measure()


def test_count_parameters_matches_the_spec_and_the_built_model():
    counts = measure.count_parameters(SPEC)
    assert counts == {"tied": 6_817_280, "untied": 11_011_584}
    assert sum(p.numel() for p in Transformer(SPEC).parameters()) == counts["tied"]
    untied = Transformer(
        ModelConfig(n_heads=1, n_layers=1, pos_encoding="sinusoidal", tie_embeddings=False)
    )
    assert sum(p.numel() for p in untied.parameters()) == counts["untied"]


def test_forward_matmul_flops_reproduce_the_component_breakdown():
    assert measure.forward_matmul_flops(SPEC, batch_size=32, seq_len=1024) == {
        "projections": 68_719_476_736,
        "attention": 68_719_476_736,
        "mlp": 103_079_215_104,
        "vocab": 274_877_906_944,
        "total": 515_396_075_520,
    }


def test_six_nt_is_the_coarse_parameter_dominated_estimate():
    assert measure.six_nt_flops(6_817_280, 32 * 1024) == 1_340_331_786_240


def test_memory_buckets_reproduce_the_fp32_analytic_model():
    buckets = measure.memory_buckets(SPEC, 32, 1024, FP32_ASSUMPTIONS)
    assert buckets["parameters"] == 27_269_120       # 26.0 MiB
    assert buckets["gradients"] == 27_269_120
    assert buckets["adam_moments"] == 54_538_240     # 52.0 MiB
    assert buckets["master_weights"] == 0
    assert buckets["activations"] == 268_435_456     # 256 MiB, kappa = 4
    assert buckets["attention"] == 268_435_456       # 256 MiB, n_attn = 2
    assert buckets["logits"] == 1_073_741_824        # 1.00 GiB
    assert buckets["total"] == sum(
        value for key, value in buckets.items() if key != "total"
    )


def test_each_memory_bucket_uses_its_own_width_and_scales_with_depth():
    """Distinct widths and two layers, so no two buckets can be confused."""
    config = ModelConfig(n_heads=1, n_layers=2, pos_encoding="sinusoidal")
    assumptions = {
        "b_param": 1, "b_grad": 2, "b_act": 3, "b_attn": 16, "b_logits": 8,
        "kappa": 5, "n_attn": 7, "master_weights": 1,
    }
    buckets = measure.memory_buckets(config, 8, 64, assumptions)

    assert buckets["parameters"] == 9_439_744        # 9,439,744 tied params x 1 byte
    assert buckets["gradients"] == 18_879_488        # x 2
    assert buckets["adam_moments"] == 75_517_952     # two fp32 moments, width-independent
    assert buckets["master_weights"] == 37_758_976   # 4 bytes x 1 copy
    assert buckets["activations"] == 7_864_320       # kappa 5 x 8 x 64 x 512 x 2 layers x 3
    assert buckets["attention"] == 7_340_032         # n_attn 7 x 8 x 2 x 64^2 x 16
    assert buckets["logits"] == 33_554_432           # 8 x 64 x 8192 x 8


def test_benchmark_steps_times_only_the_timed_batches():
    calls = []

    def step(raw):
        calls.append(raw)
        return {"loss": float(raw), "lr": 1e-3}

    result = measure.benchmark_steps(step, [1, 2], [3, 4, 5], torch.device("cpu"))

    assert calls == [1, 2, 3, 4, 5]
    assert result["losses"] == [3.0, 4.0, 5.0]
    assert result["elapsed_s"] > 0
    assert result["peak_allocated_bytes"] is None
    assert result["peak_reserved_bytes"] is None


def test_benchmark_steps_scopes_the_clock_and_the_peaks_to_the_timed_steps(monkeypatch):
    """On a GPU the region waits for queued work and resets the peaks after the warmup.

    The CUDA calls are recorded instead of run, so this test needs no GPU. Warmup steps
    sleep 0.2 s, which the clock must not see; the last synchronize sleeps 0.05 s, which it
    must, because until it returns the GPU may still be working on the timed steps.
    """
    events = []

    def synchronize(*args, **kwargs):
        events.append("synchronize")
        if "timed-2" in events:
            time.sleep(0.05)

    fakes = {
        "synchronize": synchronize,
        "reset_peak_memory_stats": lambda *args, **kwargs: events.append("reset"),
        "max_memory_allocated": lambda *args, **kwargs: events.append("read") or 100,
        "max_memory_reserved": lambda *args, **kwargs: events.append("read") or 200,
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(torch.cuda, name, fake)
        if hasattr(torch.cuda.memory, name):
            monkeypatch.setattr(torch.cuda.memory, name, fake)

    def step(raw):
        events.append(raw)
        if raw.startswith("warmup"):
            time.sleep(0.2)
        return {"loss": 1.0, "lr": 1e-3}

    result = measure.benchmark_steps(
        step, ["warmup-1", "warmup-2"], ["timed-1", "timed-2"], torch.device("cuda")
    )

    before_timed = events[events.index("warmup-2") + 1:events.index("timed-1")]
    assert "synchronize" in before_timed and "reset" in before_timed
    after_timed = events[events.index("timed-2") + 1:events.index("read")]
    assert "synchronize" in after_timed
    assert 0.05 <= result["elapsed_s"] < 0.2
    assert (result["peak_allocated_bytes"], result["peak_reserved_bytes"]) == (100, 200)


SYNTHETIC_MODEL = ModelConfig(
    d_model=32, n_heads=1, n_layers=1, vocab_size=64, d_ff=96,
    max_context_length=32, pos_encoding="sinusoidal",
)


def _synthetic_config(tmp_path) -> "measure.ExperimentConfig":
    import numpy as np

    from llm_engineering.utils.config import (
        DataConfig, ExperimentConfig, ScheduleConfig, TrainingConfig,
    )

    shard = tmp_path / "tokens.npy"
    span = SYNTHETIC_MODEL.max_context_length + 1
    ids = np.arange(WINDOWS_NEEDED * span, dtype=np.uint16) % SYNTHETIC_MODEL.vocab_size
    np.save(shard, ids)
    return ExperimentConfig(
        run_name="synthetic",
        model=SYNTHETIC_MODEL,
        data=DataConfig(
            tokens_path=str(shard),
            sequence_length=SYNTHETIC_MODEL.max_context_length,
        ),
        training=TrainingConfig(
            microbatch_size_per_rank=8, max_steps=1, log_interval=1
        ),
        # `warmup_steps` must not exceed `max_steps`, which the loader rejects, and
        # `measure_arm` drives a constant `LambdaLR`, so the schedule is inert here.
        schedule=ScheduleConfig(warmup_steps=0),
    )


def test_a_cpu_protocol_run_emits_a_schema_valid_record_with_cuda_nulls(tmp_path):
    config = _synthetic_config(tmp_path)
    config_path = tmp_path / "synthetic.yaml"
    from llm_engineering.utils.config import save_config

    save_config(config, config_path)
    out = tmp_path / "out"

    assert measure.main(
        ["--config", str(config_path), "--device", "cpu", "--out", str(out)]
    ) == 0

    record = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    schema = json.loads(
        (ROOT / "exercises/week-02/experiment-record.schema.json").read_text("utf-8")
    )
    jsonschema.Draft202012Validator(schema).validate(record)

    assert record["protocol"]["sequence_length"] == config.data.sequence_length
    assert record["environment"]["cuda"] is None
    assert record["environment"]["device_name"] == "cpu"
    assert record["training_run"] is None
    required = [(b, d) for b in [8, 16, 32, 64] for d in ["fp32", "bf16"]]
    assert [(a["batch_size"], a["dtype"]) for a in record["arms"]][:8] == required
    assert len(record["analytic"]["memory_buckets"]) == len(record["arms"])
    for arm in record["arms"]:
        assert arm["peak_allocated_bytes"] is None
        assert arm["peak_reserved_bytes"] is None
        if arm["dtype"] in {"fp32", "bf16"}:
            assert arm["status"] == "null"
            assert arm["reason"] == "cuda_unavailable"
            assert isinstance(arm["loss_mean"], float)
            assert isinstance(arm["tokens_per_s"], float)
    assert record["gaps"]["flops"]["analytic"] == record["analytic"]["forward_flops"]["total"]
    assert record["gaps"]["flops"]["profiler"] == record["profiler"]["flops_total"]
    assert record["gaps"]["memory"]["allocated"] is None
    assert record["gaps"]["memory"]["reserved"] is None
    assert (out / record["plot"]["path"]).is_file()
    if record["fallback"]["used"]:
        assert set(record["fallback"]) == {
            "used", "reference_record_sha256", "trace_sha256"
        }
