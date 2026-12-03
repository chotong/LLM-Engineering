"""Tests for the Week 5 protocol driver: the arms, the diagnostics and the record.

Every call into the driver happens inside a test body, never in a fixture: in the starter these
functions raise NotImplementedError, and a raising fixture would be a setup error the release's
expected-failure list cannot declare. The cached helpers below run the pair code once.

The six placeholders are the pair's diagnosis and prose, not a pass condition: every test that
needs them filled sets its own values (`_filled`), so no test depends on what a pair wrote there.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import jsonschema
import pytest
import torch

from llm_engineering.utils.config import config_fingerprint, load_config, save_config

ROOT = Path(__file__).resolve().parents[2]
EXERCISE = ROOT / "exercises" / "week-05"
STAFF_RUNS = ROOT / "assets" / "week-05" / "staff-runs"
spec = importlib.util.spec_from_file_location("w05_compare", EXERCISE / "compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
DEBUG_ARGV = ["--config", "configs/week-05-debug.yaml", "--hot-config", "configs/week-05-hot-debug.yaml",
              "--device", "cpu"]


# Test values for the six placeholders. No test depends on them: any filled value passes.
FILLED = {
    "GRAD_NORM_THRESHOLD": 1.0,
    "MAX_ATTN_LOGIT_THRESHOLD": 10.0,
    "OPTIMIZER_COMPARISON": "Test text: the optimizer comparison.",
    "SCHEDULE_COMPARISON": "Test text: the schedule comparison.",
    "PRECISION_COMPARISON": "Test text: the precision comparison.",
    "STABILITY_DIAGNOSIS": "Test text: the stability diagnosis.",
}


@contextmanager
def _filled(**changes):
    """The six placeholders set to `FILLED`, with `changes` on top, restored afterwards."""
    with pytest.MonkeyPatch.context() as patch:
        for name, value in {**FILLED, **changes}.items():
            patch.setattr(compare, name, value)
        yield


@lru_cache(maxsize=None)
def _table():
    arms = compare.arm_table(load_config(ROOT / "configs/week-05.yaml"),
                             load_config(ROOT / "configs/week-05-hot.yaml"))
    return {arm["name"]: arm for arm in arms}


@lru_cache(maxsize=None)
def _debug_table():
    arms = compare.arm_table(load_config(ROOT / "configs/week-05-debug.yaml"),
                             load_config(ROOT / "configs/week-05-hot-debug.yaml"))
    return {arm["name"]: arm for arm in arms}


def _main(*argv):
    previous = Path.cwd()
    os.chdir(ROOT)                  # the configs and the shard are repository-relative
    try:
        return compare.main([*argv])
    finally:
        os.chdir(previous)


_SCRATCH = tempfile.TemporaryDirectory(prefix="w05-debug-")   # removed when the process exits


@lru_cache(maxsize=None)
def _debug_run():
    """One full CPU debug protocol (`--all-arms`), shared by the tests that read its record."""
    scratch = Path(_SCRATCH.name)
    out, runs = scratch / "out", scratch / "runs"
    with _filled():
        assert _main(*DEBUG_ARGV, "--all-arms", "--out", str(out), "--runs-dir", str(runs)) == 0
    return out, runs


def _staff_dir(tmp_path):
    """The debug run's staff arms, laid out as the provided directory."""
    staff = tmp_path / "staff"
    for arm in _debug_table().values():
        if arm["trained_by"] == "staff":
            shutil.copytree(_debug_run()[1] / arm["name"], staff / arm["name"])
    return staff


def _branch_checkpoint():
    branch = load_config(ROOT / "configs/week-05-debug.yaml").training.checkpoint_interval
    return _debug_run()[1] / "baseline" / f"checkpoint-step-{branch}.pt"


def _record():
    return json.loads((_debug_run()[0] / "experiment.json").read_text())


TWELVE = ("baseline", "decay-60", "decay-100", "precision-probe", "muon", "cosine", "hot-noqk", "hot-qk",
          "baseline-seed-43", "baseline-seed-44", "muon-seed-43", "muon-seed-44")


def test_the_arm_table_is_the_twelve_arms_in_running_order():
    assert tuple(_table()) == TWELVE == compare.ARM_NAMES


def test_the_pair_trains_four_short_arms_and_staff_the_rest():
    trained_by = {name: arm["trained_by"] for name, arm in _table().items()}
    assert {name for name, who in trained_by.items() if who == "pair"} == {
        "decay-60", "precision-probe", "hot-noqk", "hot-qk"}
    assert set(trained_by.values()) == {"pair", "staff"}


def _differences(a, b):
    left, right = json.loads(json.dumps(asdict(a), default=str)), json.loads(json.dumps(asdict(b), default=str))
    return {(section, key) for section in left for key in left[section] if isinstance(left[section], dict)
            and left[section][key] != right[section][key]} | ({("run_name",)} if a.run_name != b.run_name else set())


@pytest.mark.parametrize("seed", [43, 44])
def test_a_baseline_seed_differs_from_the_baseline_in_seed_name_and_checkpoint_only(seed):
    table = _table()
    assert _differences(table["baseline"]["config"], table[f"baseline-seed-{seed}"]["config"]) == {
        ("run_name",), ("rng", "seed"), ("training", "checkpoint_interval")}
    assert table[f"baseline-seed-{seed}"]["config"].rng.seed == seed


@pytest.mark.parametrize("seed", [43, 44])
def test_a_muon_seed_differs_from_muon_in_seed_and_name_only(seed):
    table = _table()
    assert _differences(table["muon"]["config"], table[f"muon-seed-{seed}"]["config"]) == {
        ("run_name",), ("rng", "seed")}


def test_each_decay_leg_is_a_tenth_of_its_prefix_and_decays_from_its_resume_point():
    table = _table()
    decay_60, decay_100 = table["decay-60"]["config"], table["decay-100"]["config"]
    assert (decay_60.training.max_steps, table["decay-60"]["resume"]) == (10_164, ("baseline", 9_240))
    assert (decay_100.training.max_steps, table["decay-100"]["resume"]) == (16_940, ("baseline", 15_400))
    assert decay_60.schedule.decay_start_frac * 10_164 == pytest.approx(9_240)
    assert decay_100.schedule.decay_start_frac * 16_940 == pytest.approx(15_400)


def test_cosine_spends_exactly_the_decay_60_lineage_s_budget():
    cosine = _table()["cosine"]["config"]
    assert (cosine.schedule.schedule, cosine.training.max_steps) == ("cosine", 10_164)
    assert (cosine.schedule.decay_start_frac, cosine.schedule.min_lr_frac) == (None, None)


def test_only_the_baseline_writes_a_mid_run_checkpoint():
    intervals = {name: arm["config"].training.checkpoint_interval for name, arm in _table().items()}
    assert intervals.pop("baseline") == 9_240
    assert set(intervals.values()) == {None}


def test_the_hot_arms_differ_only_in_qk_norm():
    noqk, qk = deepcopy(_table()["hot-noqk"]["config"]), _table()["hot-qk"]["config"]
    assert (noqk.model.qk_norm, qk.model.qk_norm) == (False, True)
    noqk.model.qk_norm, noqk.run_name = True, qk.run_name
    assert noqk == qk


@pytest.mark.parametrize("name", TWELVE)
def test_every_arm_is_a_config_the_boundary_accepts(name, tmp_path):
    """Arms are built in memory, so load_config never sees them unless this test shows it one."""
    config = _table()[name]["config"]
    save_config(config, tmp_path / f"{name}.yaml")
    assert load_config(tmp_path / f"{name}.yaml") == config


def test_the_staff_run_data_are_the_staff_arms_of_the_arm_table():
    staff = {name for name, arm in _table().items() if arm["trained_by"] == "staff"}
    assert {path.name for path in STAFF_RUNS.iterdir() if path.is_dir()} == staff
    for name in sorted(staff):
        summary = json.loads((STAFF_RUNS / name / "arm.json").read_text())
        assert summary["config_fingerprint"] == config_fingerprint(_table()[name]["config"]), name
        assert not {"thresholds", "first_crossing", "diagnostics", "write_up"} & set(summary), name


def test_adamw_keeps_eight_bytes_a_parameter_and_muon_less():
    table = _table()
    adamw = compare.analytic_optimizer_state_bytes(table["baseline"]["config"])
    muon = compare.analytic_optimizer_state_bytes(table["muon"]["config"])
    assert adamw == 2 * compare.parameter_bytes(table["baseline"]["config"])
    assert muon < adamw


@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
def test_newton_schulz_flops_counts_the_matmuls_of_each_iteration(shape):
    assert compare.newton_schulz_flops(shape, steps=1) == 64
    assert compare.newton_schulz_flops(shape, steps=5) == 320


def test_the_optimizer_step_measurement_times_both_rules_and_newton_schulz():
    table = _debug_table()
    profile = compare.optimizer_step_profile(table["baseline"]["config"], table["muon"]["config"], "cpu")
    assert set(profile) == {"adamw_step_s", "muon_step_s", "newton_schulz_s", "newton_schulz_flops"}
    assert all(profile[key] > 0 for key in profile)


def test_the_measurement_times_each_rule_once_and_newton_schulz_on_muon_s_backward_gradients(monkeypatch):
    built, stepped, timed, orthogonalized, forwards, backward = [], [], [], [], [], {}
    real_build_optimizer = compare.build_optimizer

    def build_optimizer(model, config):
        optimizer = real_build_optimizer(model, config)
        optimizer.register_step_post_hook(lambda opt, args, kwargs: stepped.append(type(opt).__name__))
        built.append(optimizer)
        return optimizer

    def time_call(fn, warmup, repeats, device):
        stepped.clear()
        orthogonalized_before = len(orthogonalized)
        fn()
        timed.append((list(stepped), len(orthogonalized) > orthogonalized_before, warmup, repeats))
        return 1.0

    def newton_schulz(tensor, steps):
        orthogonalized.append((tensor, steps))
        return tensor

    class RecordingTransformer(compare.Transformer):
        """The course model, keeping a copy of each gradient its backward pass accumulates."""
        def __init__(self, config):
            super().__init__(config)
            for parameter in self.parameters():
                parameter.register_post_accumulate_grad_hook(
                    lambda p: backward.__setitem__(p, p.grad.clone()))

        def forward(self, tokens, *args, **kwargs):
            forwards.append({tokens.device.type, *(p.device.type for p in self.parameters())})
            return super().forward(tokens, *args, **kwargs)

    monkeypatch.setattr(compare, "build_optimizer", build_optimizer)
    monkeypatch.setattr(compare.harness, "time_call", time_call)
    monkeypatch.setattr(compare, "newton_schulz", newton_schulz)
    monkeypatch.setattr(compare, "Transformer", RecordingTransformer)
    table = _debug_table()
    steps = table["muon"]["config"].optimizer.ns_steps
    profile = compare.optimizer_step_profile(table["baseline"]["config"], table["muon"]["config"], "cpu")

    # One forward pass in all, outside the timed calls. One timed call steps AdamW once, one steps
    # Muon once, and one steps neither and runs Newton-Schulz.
    assert len(forwards) == 1
    assert sorted((optimizers, ran_newton_schulz) for optimizers, ran_newton_schulz, _, _ in timed) == [
        ([], True), (["AdamW"], False), (["Muon"], False)]
    assert {(warmup, repeats) for _, _, warmup, repeats in timed} == {(compare.TIMING_WARMUP, compare.TIMING_REPEATS)}
    muon = next(optimizer for optimizer in built if type(optimizer).__name__ == "Muon")
    hidden = [p for group in muon.param_groups if group.get("use_muon") for p in group["params"]]
    # Newton-Schulz ran once on each hidden matrix's gradient, the one the backward pass left there.
    assert sorted(id(tensor) for tensor, _ in orthogonalized) == sorted(id(p.grad) for p in hidden)
    assert {ns_steps for _, ns_steps in orthogonalized} == {steps}
    assert all(p in backward and torch.equal(p.grad, backward[p]) for p in hidden)
    assert profile["newton_schulz_flops"] == sum(compare.newton_schulz_flops(p.grad.shape, steps) for p in hidden)
    # The one forward pass ran on the device it was given, here the CPU.
    assert forwards == [{"cpu"}]


def test_a_non_finite_value_counts_as_a_crossing(monkeypatch):
    monkeypatch.setattr(compare, "GRAD_NORM_THRESHOLD", 1.0)
    monkeypatch.setattr(compare, "MAX_ATTN_LOGIT_THRESHOLD", 10.0)
    records = [{"step": 10, "grad_norm": 0.1, "max_attn_logit": 1.0, "spike_score": None},
               {"step": 20, "grad_norm": math.nan, "max_attn_logit": 1e9, "spike_score": 0.2}]
    crossing = compare.first_crossing(records, spike_sigma=6.0)
    assert crossing == {"grad_norm": 20, "max_attn_logit": 20, "spike_score": None}


def test_the_cpu_protocol_writes_a_schema_valid_record_and_three_plots():
    record = _record()
    jsonschema.validate(record, json.loads((EXERCISE / "experiment-record.schema.json").read_text()))
    assert [arm["name"] for arm in record["arms"]] == list(compare.ARM_NAMES)
    assert [arm["trained_by"] for arm in record["arms"]] == [a["trained_by"] for a in _debug_table().values()]
    assert set(record["optimizer_step"]) == {"adamw_step_s", "muon_step_s", "newton_schulz_s",
                                             "newton_schulz_flops"}
    assert record["environment"]["cuda"] is None
    for plot in record["plots"].values():
        assert (_debug_run()[0] / plot["path"]).is_file()


def test_the_gpu_job_trains_only_the_pair_arms_and_reads_the_staff_ones(tmp_path):
    staff, runs, checkpoint = _staff_dir(tmp_path), tmp_path / "runs", _branch_checkpoint()
    with _filled():
        assert _main(*DEBUG_ARGV, "--out", str(tmp_path / "out"), "--runs-dir", str(runs),
                     "--provided-dir", str(staff), "--checkpoint", str(checkpoint)) == 0
    assert sorted(path.name for path in runs.iterdir() if path.is_dir()) == sorted(compare.PAIR_ARMS)
    record = json.loads((tmp_path / "out" / "experiment.json").read_text())
    by_name = {arm["name"]: arm for arm in record["arms"]}
    assert by_name["decay-60"]["resume"] == {"arm": "baseline", "step": _debug_table()["decay-60"]["resume"][1]}


def test_collect_assembles_the_same_record_without_training(tmp_path):
    first = _record()["arms"]
    runs = _debug_run()[1]
    summaries = {path: path.read_bytes() for path in runs.glob("*/arm.json")}
    with _filled():
        assert _main(*DEBUG_ARGV, "--all-arms", "--collect", "--out", str(tmp_path), "--runs-dir", str(runs)) == 0
    assert {path: path.read_bytes() for path in runs.glob("*/arm.json")} == summaries
    again = json.loads((tmp_path / "experiment.json").read_text())["arms"]
    assert [(a["name"], a["config_fingerprint"], a["final_loss"]) for a in again] == \
           [(a["name"], a["config_fingerprint"], a["final_loss"]) for a in first]


def test_collect_names_an_unfilled_conclusion_and_writes_no_record(tmp_path):
    runs = _debug_run()[1]          # train the shared run before a placeholder is emptied
    with _filled(STABILITY_DIAGNOSIS=None), pytest.raises(ValueError, match="fill in STABILITY_DIAGNOSIS in"):
        _main(*DEBUG_ARGV, "--all-arms", "--collect", "--out", str(tmp_path), "--runs-dir", str(runs))
    assert not (tmp_path / "experiment.json").exists()


def test_the_gpu_job_stops_while_a_conclusion_is_unfilled_and_collect_then_writes_the_record(
        tmp_path, capsys):
    staff, checkpoint = _staff_dir(tmp_path), _branch_checkpoint()   # before a placeholder is emptied
    out, runs = tmp_path / "out", tmp_path / "runs"
    with _filled(GRAD_NORM_THRESHOLD=None):
        assert _main(*DEBUG_ARGV, "--out", str(out), "--runs-dir", str(runs),
                     "--provided-dir", str(staff), "--checkpoint", str(checkpoint)) == 0
    assert not (out / "experiment.json").exists()
    assert (runs / compare.OPTIMIZER_STEP).is_file()
    assert "Fill in GRAD_NORM_THRESHOLD in" in capsys.readouterr().out

    with _filled():                 # the threshold is filled in again
        assert _main(*DEBUG_ARGV, "--collect", "--out", str(out), "--runs-dir", str(runs),
                     "--provided-dir", str(staff)) == 0
    record = json.loads((out / "experiment.json").read_text())
    jsonschema.validate(record, json.loads((EXERCISE / "experiment-record.schema.json").read_text()))
    assert {arm["name"]: arm for arm in record["arms"]}["decay-60"]["trained_by"] == "pair"


def test_collect_before_the_job_says_to_run_the_job_first(tmp_path):
    with pytest.raises(FileNotFoundError, match="without --collect"):
        _main(*DEBUG_ARGV, "--collect", "--out", str(tmp_path / "out"), "--runs-dir", str(tmp_path / "runs"))


def _fake_staff_dir(tmp_path):
    """Summaries with the debug arm table's fingerprints and no records: enough for the checks
    that run before any training."""
    staff = tmp_path / "staff"
    for arm in _debug_table().values():
        if arm["trained_by"] == "staff":
            (staff / arm["name"]).mkdir(parents=True)
            (staff / arm["name"] / "arm.json").write_text(json.dumps(
                {"name": arm["name"], "config_fingerprint": config_fingerprint(arm["config"]),
                 "checkpoints": {}}))
    return staff


def test_a_staff_arm_from_another_config_is_refused_before_training(tmp_path):
    staff = _fake_staff_dir(tmp_path)
    summary = json.loads((staff / "cosine" / "arm.json").read_text())
    summary["config_fingerprint"] = "0" * 64
    (staff / "cosine" / "arm.json").write_text(json.dumps(summary))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"")
    with pytest.raises(ValueError, match="'cosine'(.|\n)*--all-arms"):
        _main(*DEBUG_ARGV, "--out", str(tmp_path / "out"), "--runs-dir", str(tmp_path / "runs"),
              "--provided-dir", str(staff), "--checkpoint", str(checkpoint))
    assert not (tmp_path / "runs").exists()


def test_a_missing_staff_arm_is_named_as_missing_from_the_provided_dir(tmp_path):
    staff = _fake_staff_dir(tmp_path)
    shutil.rmtree(staff / "cosine")
    with pytest.raises(FileNotFoundError, match="'cosine'(.|\n)*--provided-dir"):
        _main(*DEBUG_ARGV, "--out", str(tmp_path / "out"), "--runs-dir", str(tmp_path / "runs"),
              "--provided-dir", str(staff), "--checkpoint", str(tmp_path / "absent.pt"))
    assert not (tmp_path / "runs").exists()


def test_a_wrong_staff_checkpoint_is_refused_before_the_measurement(tmp_path):
    staff = _fake_staff_dir(tmp_path)
    step = _debug_table()["decay-60"]["resume"][1]
    summary = json.loads((staff / "baseline" / "arm.json").read_text())
    summary["checkpoints"] = {str(step): "0" * 64}
    (staff / "baseline" / "arm.json").write_text(json.dumps(summary))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"not the staff checkpoint")
    with pytest.raises(ValueError, match="is not the checkpoint arm 'decay-60' resumes from"):
        _main(*DEBUG_ARGV, "--out", str(tmp_path / "out"), "--runs-dir", str(tmp_path / "runs"),
              "--provided-dir", str(staff), "--checkpoint", str(checkpoint))
    assert not (tmp_path / "runs").exists()


def test_a_missing_staff_checkpoint_says_where_it_lives(tmp_path):
    with pytest.raises(FileNotFoundError, match=f"{re.escape(str(compare.STAFF_CHECKPOINT))}.*--all-arms"):
        _main(*DEBUG_ARGV, "--out", str(tmp_path / "out"), "--runs-dir", str(tmp_path / "runs"),
              "--provided-dir", str(_fake_staff_dir(tmp_path)), "--checkpoint", str(tmp_path / "absent.pt"))


def test_the_analytic_optimizer_state_is_what_the_run_kept():
    for arm in _record()["arms"]:
        assert arm["optimizer_state_bytes"]["analytic"] == arm["optimizer_state_bytes"]["measured"], arm["name"]


def test_a_decay_leg_s_tokens_continue_from_where_its_parent_stopped():
    decay_60 = {arm["name"]: arm for arm in _record()["arms"]}["decay-60"]
    assert decay_60["curves"]["tokens"][-1] == decay_60["steps"] * 2 * 64   # batch 2 x S 64


def _summary_record(step, loss, skipped=False):
    return {"step": step, "tokens": step * 128, "elapsed_s": step * 0.5, "loss": loss, "lr": 1e-3,
            "grad_norm": 0.5, "spike_score": None, "max_attn_logit": 4.0, "skipped": skipped}


def test_an_arm_s_result_reads_its_completed_steps_and_the_machine_it_trained_on():
    arm = _table()["baseline"]
    summary = {
        "config_fingerprint": config_fingerprint(arm["config"]),
        "environment": {"python": "3.11.9", "torch": "2.8.0", "cuda": "12.8", "device_name": "H100",
                        "hostname": "gpu-7"},
        "token_offset": 0,
        "optimizer_state_bytes": 0,
        "records": [_summary_record(5, 3.0), _summary_record(6, math.inf, skipped=True), _summary_record(10, 2.0)],
    }
    result = compare.arm_result(arm, summary)
    assert result["curves"]["step"] == [5, 10]
    assert (result["final_loss"], result["steps"]) == (2.0, 10)
    assert (result["diagnostics"]["skipped_steps"], result["diagnostics"]["non_finite_loss_steps"]) == (1, 1)
    assert result["environment"]["hostname"] == "gpu-7"
    assert result["trained_by"] == "staff"


def test_the_diagnostic_peaks_are_the_finite_ones():
    records = [{"grad_norm": 2.0, "max_attn_logit": 3.0, "spike_score": None, "skipped": False, "loss": 1.0},
               {"grad_norm": math.inf, "max_attn_logit": math.nan, "spike_score": math.inf, "skipped": False,
                "loss": math.nan}]
    assert compare.diagnostics(records) == {"max_grad_norm": 2.0, "max_attn_logit": 3.0, "max_spike_score": None,
                                            "skipped_steps": 0, "non_finite_loss_steps": 1}
