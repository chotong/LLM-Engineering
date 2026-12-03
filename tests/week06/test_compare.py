"""Tests for the Week 6 driver: the pair's two formulas, the run modes and the record.

Every call into the driver happens inside a test body, never in a fixture: in the starter the
two formulas raise NotImplementedError, and a raising fixture would be a setup error the
release's expected-failure list cannot declare.

The three conclusions are the pair's prose, not a pass condition: every test that needs them
filled sets its own values (`_filled`), so no test depends on what a pair wrote there.

The driver tests launch torchrun on two CPU ranks, so they keep to one world, two parity steps
and two message sizes.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys

import jsonschema
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
EXERCISE = ROOT / "exercises" / "week-06"
spec = importlib.util.spec_from_file_location("w06_compare", EXERCISE / "compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
SMOKE = ["--worlds", "2", "--parity-steps", "2", "--max-bytes", "16384"]


@contextmanager
def _filled(**changes):
    """The three conclusions set to test text, with `changes` on top, restored afterwards."""
    with pytest.MonkeyPatch.context() as patch:
        for name in compare.PLACEHOLDERS:
            patch.setattr(compare, name, f"Test text: {name.lower()}.")
        for name, value in changes.items():
            patch.setattr(compare, name, value)
        yield


def _main(*argv):
    previous = Path.cwd()
    os.chdir(ROOT)                  # the configs and the shard are repository-relative
    try:
        return compare.main([*argv])
    finally:
        os.chdir(previous)


def _schema():
    return json.loads(compare.SCHEMA_PATH.read_text())


@pytest.mark.parametrize("collective, factor", [("all_reduce", 1.5), ("reduce_scatter", 0.75), ("all_gather", 0.75)])
def test_bus_bandwidth_scales_the_algorithmic_rate_by_the_ring_s_bytes_per_rank(collective, factor):
    assert compare.bus_bandwidth(collective, 4_000_000, 0.002, 4) == pytest.approx(2e9 * factor)


def test_predicted_state_follows_what_each_strategy_shards():
    p = 1000
    assert compare.predicted_state_bytes("none", p, 4) == {"parameters": 4000, "gradients": 4000, "optimizer": 8000}
    assert compare.predicted_state_bytes("ddp", p, 4) == {"parameters": 4000, "gradients": 4000, "optimizer": 8000}
    assert compare.predicted_state_bytes("zero1", p, 4) == {"parameters": 4000, "gradients": 4000, "optimizer": 2000}
    assert compare.predicted_state_bytes("fsdp2", p, 4) == {"parameters": 1000, "gradients": 1000, "optimizer": 2000}


def _fake_staff(directory: Path) -> Path:
    """Staff GPU summaries in the worker's shape, with made-up numbers."""
    directory.mkdir(parents=True)
    environment = {"python": "3.12.0", "torch": "2.13.0", "cuda": "12.9", "device_name": "NVIDIA H100",
                   "hostname": "gpu-1"}
    for world in compare.STAFF_WORLDS:
        rows = [{"bytes": size, "all_reduce_s": 2e-5 * k, "reduce_scatter_s": 1e-5 * k, "all_gather_s": 1e-5 * k,
                 "identity_max_abs_diff": 0.0} for k, size in enumerate((4096, 1 << 30), start=1)]
        strategies = ("none",) if world == 1 else compare.STRATEGIES
        held = {"parameters": 4000, "gradients": 4000, "optimizer": 8000}
        probes = [{"strategy": strategy, "rank": rank, "parameters": 1000, "held": held,
                   "memory": {"baseline": 0, "after_setup": 1e9, "after_backward": 2e9, "after_step": 3e9, "peak": 4e9},
                   "step_s": 0.1}
                  for strategy in strategies for rank in range(world)]
        summary = {"environment": environment, "world": world, "collectives": rows if world > 1 else [],
                   "probe": probes, "topology": "GPU0\tX\n"}
        (directory / f"gpu-world-{world}.json").write_text(json.dumps(summary))
    return directory


def test_a_cpu_run_without_staff_runs_writes_the_record_and_three_plots(tmp_path):
    out, runs = tmp_path / "out", tmp_path / "runs"
    for name in ("reference", next(iter(compare.PARITY_ARMS))):      # rows an earlier run left behind
        (runs / "cpu-world-2" / name).mkdir(parents=True)
        (runs / "cpu-world-2" / name / "metrics.jsonl").write_text('{"step": 7, "loss": 1.0}\n')
    with _filled():
        assert _main(*SMOKE, "--runs-dir", str(runs), "--out", str(out),
                     "--staff-dir", str(tmp_path / "no-staff-runs")) == 0
    record = json.loads((out / compare.RECORD_NAME).read_text())
    jsonschema.validate(record, _schema())
    assert record["staff"] == record["staff_digests"] == {} and record["protocol"]["staff_worlds"] == []
    own = record["own"]["cpu-world-2"]
    assert [row["bytes"] for row in own["collectives"]] == [4096, 16384]
    assert set(own["parity"]) == {"reference", *compare.PARITY_ARMS}
    for name in compare.PARITY_ARMS:
        assert own["parity"][name]["max_abs_param_diff"] < 1e-4, name
        assert own["parity"][name]["step"] == own["parity"]["reference"]["step"] == [1, 2]
    assert {(probe["strategy"], probe["rank"]) for probe in own["probe"]} == {
        (strategy, rank) for strategy in compare.STRATEGIES for rank in range(2)}
    for probe in own["probe"]:          # equal up to the padding of a shard
        for part in ("parameters", "gradients", "optimizer"):
            assert probe["held"][part] == pytest.approx(probe["predicted"][part], rel=0.01), part
    assert set(record["conclusions"]) == {"collectives", "memory", "communication_budget"}
    for name, file_name in compare.PLOT_NAMES.items():
        assert record["plots"][name] == compare.harness.digest(out / file_name)
    assert record["protocol"]["parity_steps"] == 2
    assert "max_steps: 2" in (out / "config.yaml").read_text()     # the config as the arms trained it


def test_a_run_with_an_unfilled_conclusion_stops_before_the_record_and_collect_then_writes_it(tmp_path, capsys):
    out, runs, staff = tmp_path / "out", tmp_path / "runs", _fake_staff(tmp_path / "staff")
    argv = [*SMOKE, "--runs-dir", str(runs), "--out", str(out), "--staff-dir", str(staff)]
    with _filled(COMMUNICATION_BUDGET=None):
        assert _main(*argv) == 0
    assert not (out / compare.RECORD_NAME).exists()
    assert (runs / "cpu-world-2.json").is_file()
    assert "Fill in COMMUNICATION_BUDGET in compare.py" in capsys.readouterr().out

    summary = (runs / "cpu-world-2.json").read_bytes()
    with _filled():                 # the conclusion is filled in now
        assert _main(*argv, "--collect") == 0
    assert (runs / "cpu-world-2.json").read_bytes() == summary      # nothing was measured again
    record = json.loads((out / compare.RECORD_NAME).read_text())
    jsonschema.validate(record, _schema())
    assert record["conclusions"]["communication_budget"] == "Test text: communication_budget."
    assert set(record["staff_digests"]) == {f"gpu-world-{n}.json" for n in compare.STAFF_WORLDS}
    assert record["protocol"]["staff_worlds"] == list(compare.STAFF_WORLDS)


def test_collect_names_an_unfilled_conclusion_and_writes_nothing(tmp_path):
    with _filled(COLLECTIVES=None, MEMORY=" \n"), pytest.raises(ValueError, match="COLLECTIVES, MEMORY"):
        _main("--collect", "--runs-dir", str(tmp_path / "runs"), "--out", str(tmp_path / "out"),
              "--staff-dir", str(_fake_staff(tmp_path / "staff")))
    assert not (tmp_path / "out").exists()


def test_halves_are_priced_as_one_all_reduce_of_their_summed_time():
    row = {"bytes": 4096, "all_reduce_s": 5e-5, "reduce_scatter_s": 1e-5, "all_gather_s": 2e-5}
    summary = compare._with_formulas({"world": 4, "collectives": [row], "probe": []})
    expected = compare.bus_bandwidth("all_reduce", 4096, 3e-5, 4)
    assert summary["collectives"][0]["halves_bus_bandwidth"] == pytest.approx(expected)


def test_the_parameter_difference_is_the_largest_over_every_tensor(tmp_path):
    weights = {"a": torch.zeros(3), "b": torch.zeros(2, 2)}
    for name, shift in (("reference", 0.0), ("arm", 0.25)):
        (tmp_path / name).mkdir()
        moved = {key: value.clone() for key, value in weights.items()}
        moved["b"][1, 0] -= shift
        torch.save({"model": moved}, tmp_path / name / "checkpoint.pt")
    assert compare._max_abs_difference(tmp_path / "arm", tmp_path / "reference") == 0.25


@pytest.mark.skipif(torch.cuda.is_available(), reason="with a GPU visible, --worker is the GPU run")
def test_worker_alone_on_cpu_refuses_without_the_reference(tmp_path, monkeypatch):
    torchrun = {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0", "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(compare.harness._free_port())}
    if sys.platform == "linux":
        torchrun["GLOO_SOCKET_IFNAME"] = "lo"
    for name, value in torchrun.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit, match="no GPU is visible"):
        compare.main(["--worker", "--runs-dir", str(tmp_path)])
