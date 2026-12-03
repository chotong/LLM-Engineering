"""The Week 6 harness: the collective sweep, the state probe and the launcher."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from llm_engineering.model.transformer import Transformer
from llm_engineering.training.trainer import Trainer
from llm_engineering.utils.config import load_config
from tests.multiprocess import run_ranks

ROOT = Path(__file__).resolve().parents[2]


def _harness():
    spec = importlib.util.spec_from_file_location("w06_harness", ROOT / "exercises/week-06/harness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["w06_harness"] = module
    spec.loader.exec_module(module)
    return module


def _sweep(rank, world):
    return _harness().collectives_sweep((4096, 16384), torch.device("cpu"), warmup=1, repeats=2)


def test_the_sweep_times_three_collectives_and_checks_the_identity_at_each_size():
    rows = run_ranks(_sweep, 2)[0]
    assert [row["bytes"] for row in rows] == [4096, 16384]
    for row in rows:
        assert row["all_reduce_s"] > 0 and row["reduce_scatter_s"] > 0 and row["all_gather_s"] > 0
        assert row["identity_max_abs_diff"] < 1e-5


def _timer(rank, world):
    """`time_collective` on calls that all-reduce, then sleep on rank 1 only."""
    def calls(delays):
        delays = iter(delays if rank == 1 else [0.0] * len(delays))
        def fn():
            dist.all_reduce(torch.zeros(1))
            time.sleep(next(delays))
        return fn
    harness, cpu = _harness(), torch.device("cpu")
    # One warm-up call, then five timed: the median, 50 ms, lies between a fast and a slow repeat.
    typical = harness.time_collective(calls([0.0, 0.05, 0.05, 0.0, 0.05, 2.0]), 1, 5, cpu)
    # A slow warm-up call: untimed, and the barrier keeps rank 0 from waiting it out in its timed call.
    after_slow_warmup = harness.time_collective(calls([1.0, 0.0]), 1, 1, cpu)
    return typical, after_slow_warmup


def test_the_timer_reports_the_slowest_rank_s_median_after_the_warm_up():
    for typical, after_slow_warmup in run_ranks(_timer, 2):
        # Loose upper bounds for a busy grader: rank 0's median is ~0, the min 0, the mean 0.43 s.
        assert 0.05 <= typical < 0.35
        assert after_slow_warmup < 0.5


def _wrong_gather_on_rank_1(rank, world):
    if rank == 1:
        gather = dist.all_gather_single
        def wrong(output, shard):
            gather(output, shard)
            output += 1
        dist.all_gather_single = wrong      # this rank's process only
    return _harness().collectives_sweep((4096,), torch.device("cpu"), warmup=0, repeats=1)


def test_the_identity_check_reports_a_wrong_result_on_any_rank_to_every_rank():
    for rows in run_ranks(_wrong_gather_on_rank_1, 2):
        assert rows[0]["identity_max_abs_diff"] == pytest.approx(1.0)


def _probe(rank, world, strategy):
    config = load_config(ROOT / "configs/week-06-debug.yaml")
    config.distributed.strategy = strategy
    return _harness().state_probe(config, torch.device("cpu"), steps=1)


# Bytes per parameter each rank holds at two ranks: parameters, gradients, optimizer state.
# ZeRO-1's moments cover a slice of ceil(P/2) elements.
@pytest.mark.parametrize("strategy, held", [("ddp", lambda p: (4 * p, 4 * p, 8 * p)),
                                            ("zero1", lambda p: (4 * p, 4 * p, 8 * -(-p // 2))),
                                            ("fsdp2", lambda p: (2 * p, 2 * p, 4 * p))])
def test_the_probe_counts_the_bytes_each_rank_holds(strategy, held):
    config = load_config(ROOT / "configs/week-06-debug.yaml")
    count = _harness().parameter_count(config.model)
    for result in run_ranks(_probe, 2, strategy):
        assert result["strategy"] == strategy and result["parameters"] == count
        assert result["memory"] is None and result["step_s"] is None     # CPU: bytes only
        assert tuple(result["held"][key] for key in ("parameters", "gradients", "optimizer")) == held(count)


def test_a_failing_rank_fails_the_launch(tmp_path):
    script = tmp_path / "fail.py"
    script.write_text("import os, sys\nsys.exit(int(os.environ['RANK']) == 1)\n")
    with pytest.raises(subprocess.CalledProcessError):
        _harness().launch(2, [], script=script)


def _probe_and_trainer(rank, world, run_dir):
    """This rank's weights after two DDP probe steps, and after two `Trainer` steps on the same rows."""
    harness, cpu = _harness(), torch.device("cpu")
    train = harness.course_train()
    config = load_config(ROOT / "configs/week-06-debug.yaml")
    config.distributed.strategy = "ddp"
    probed = []
    def wrap(model, config, device):                # keeps the model the probe trains
        probed.append(train.wrap_for_strategy(model, config, device))
        return probed[0]
    harness.course_train = lambda: SimpleNamespace(wrap_for_strategy=wrap)
    harness.state_probe(config, cpu, steps=2)

    torch.manual_seed(config.rng.seed)              # the probe's initial weights
    model, optimizer = train.wrap_for_strategy(Transformer(config.model), config, cpu)
    constant = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)    # the probe has no schedule
    trainer = Trainer(model, optimizer, constant, None, config.training, run_dir, cpu, "ddp")
    rows = torch.Generator().manual_seed(config.rng.seed + rank)
    shape = (config.training.microbatch_size_per_rank, config.data.sequence_length + 1)
    for _ in range(2):
        trainer.train_step(torch.randint(0, config.model.vocab_size, shape, generator=rows))
    return probed[0][0].module.state_dict(), model.module.state_dict()


def test_a_probe_step_is_a_trainer_step(tmp_path):
    for probed, trained in run_ranks(_probe_and_trainer, 2, str(tmp_path)):
        for name, value in trained.items():
            torch.testing.assert_close(probed[name], value, msg=name)
