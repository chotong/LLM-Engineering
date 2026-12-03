"""Tests for the course-provided Week 5 harness."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import jsonschema
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("w05_harness", ROOT / "exercises/week-05/harness.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


def test_optimizer_state_bytes_counts_tensors_not_step_counters():
    state = {"state": {0: {"step": 3, "exp_avg": torch.zeros(10), "exp_avg_sq": torch.zeros(10)},
                       1: {"momentum_buffer": torch.zeros(2, 4)}}}
    assert harness.optimizer_state_bytes(state) == (10 + 10 + 8) * 4


def test_throughput_is_measured_over_the_second_half():
    # A 5 s start-up before the first step: the whole-run rate would be 1000 / 15, not 100.
    records = [{"tokens": 100 * i, "elapsed_s": 5.0 + i} for i in range(1, 11)]
    assert harness.throughput(records) == (15.0, 100.0)


def test_the_rate_skips_the_first_half():
    records = [{"tokens": 100 * i, "elapsed_s": e} for i, e in enumerate([10.0, 11.0, 12.0, 12.5], start=1)]
    assert harness.throughput(records) == (12.5, 200.0)


def test_a_single_record_falls_back_to_the_whole_run():
    assert harness.throughput([{"tokens": 600, "elapsed_s": 3.0}]) == (3.0, 200.0)


def test_a_record_with_a_diverged_value_is_written_with_null(tmp_path):
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"type": "object", "properties": {"loss": {"type": ["number", "null"]}}}))
    harness.write_record({"loss": math.nan, "curve": [1.0, math.inf]}, tmp_path / "r.json", schema)
    assert json.loads((tmp_path / "r.json").read_text()) == {"loss": None, "curve": [1.0, None]}


def test_a_record_that_breaks_the_schema_is_never_written(tmp_path):
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"type": "object", "required": ["loss"]}))
    with pytest.raises(jsonschema.ValidationError):
        harness.write_record({}, tmp_path / "r.json", schema)
    assert not (tmp_path / "r.json").exists()


def test_loading_an_arm_that_never_trained_names_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="arm 'muon' has not been trained"):
        harness.load_arm(tmp_path, "muon")


def test_the_cpu_environment_records_no_cuda():
    environment = harness.environment("cpu")
    assert environment["cuda"] is None and environment["device_name"] is None


def test_the_harness_turns_tf32_off_before_any_measurement():
    """In a fresh process, as the course image starts one: with TF32 forced on by the variable."""
    env = {**os.environ, "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1", "PYTHONPATH": str(ROOT / "src")}
    probe = ("import importlib.util, os, sys, torch\n"
             "spec = importlib.util.spec_from_file_location('harness', sys.argv[1])\n"
             "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
             "print(os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'], "
             "torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)")
    out = subprocess.run([sys.executable, "-c", probe, str(ROOT / "exercises/week-05/harness.py")], env=env,
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.split() == ["0", "False", "False"]


def test_time_call_returns_the_median_of_the_timed_calls():
    calls = []
    seconds = harness.time_call(lambda: (calls.append(1), time.sleep(0.001)), warmup=2, repeats=5, device="cpu")
    assert len(calls) == 7
    assert seconds > 0.0


def test_a_checkpoint_whose_digest_differs_is_refused_before_training(tmp_path):
    checkpoint = tmp_path / "checkpoint-step-4.pt"
    checkpoint.write_bytes(b"not the staff checkpoint")
    with pytest.raises(ValueError, match="checkpoint-step-4.pt"):
        harness.train_arm("decay-60", None, tmp_path / "runs", "cpu", resume=checkpoint,
                          resume_sha256="0" * 64)
    assert not (tmp_path / "runs").exists()


def test_checkpoint_digests_are_keyed_by_step(tmp_path):
    (tmp_path / "checkpoint-step-4.pt").write_bytes(b"a")
    (tmp_path / "checkpoint.pt").write_bytes(b"b")
    assert harness.checkpoint_digests(tmp_path, final_step=8) == {
        "4": harness.digest(tmp_path / "checkpoint-step-4.pt"),
        "8": harness.digest(tmp_path / "checkpoint.pt"),
    }
