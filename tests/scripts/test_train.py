"""Tests for the course training entry point's provided wiring."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from llm_engineering.training.optimizers import cosine_with_warmup
from llm_engineering.utils.config import ExperimentConfig
from llm_engineering.utils.logging import append_jsonl
from scripts.train import build_loader, mirror_to_wandb, restore_optimizer_state

WINDOWS = torch.arange(200)   # a dataset: window i is the number i


def test_cosine_with_warmup_is_zero_one_zero_at_the_three_pinned_steps():
    assert cosine_with_warmup(0, 100, 1000) == 0.0
    assert cosine_with_warmup(100, 100, 1000) == 1.0
    assert cosine_with_warmup(1000, 100, 1000) == 0.0


def _config(batch, max_steps, seed=7):
    config = ExperimentConfig()
    config.training.microbatch_size_per_rank = batch
    config.training.max_steps = max_steps
    config.rng.seed = seed
    config.data.num_workers = 0
    return config


def _flat(loader):
    return [index for batch in loader for index in batch.tolist()]


def test_a_fresh_loader_is_the_shuffling_loader_weeks_two_to_four_trained_on():
    config = _config(batch=4, max_steps=20)
    before = DataLoader(WINDOWS, batch_size=4, shuffle=True,
                        generator=torch.Generator().manual_seed(7), drop_last=True)
    assert _flat(build_loader(WINDOWS, config)) == _flat(before)


@pytest.mark.parametrize("step", [3, 10])
def test_a_resumed_loader_continues_the_uninterrupted_order(step):
    config = _config(batch=4, max_steps=20)
    whole = _flat(build_loader(WINDOWS, config))
    resumed = _flat(build_loader(WINDOWS, config, samples_seen=step * 4, start_step=step))
    assert resumed[: (20 - step) * 4] == whole[step * 4 : 20 * 4]


def test_a_leg_at_twice_the_batch_continues_from_the_windows_its_parent_drew():
    """The CBS branch: the parent drew 3 x 4 windows; the leg reads on from there, 8 at a time."""
    parent = _config(batch=4, max_steps=20)
    whole = _flat(build_loader(WINDOWS, parent))
    leg = _config(batch=8, max_steps=10)
    resumed = _flat(build_loader(WINDOWS, leg, samples_seen=12, start_step=3))
    assert resumed[:56] == whole[12:68]


def test_two_ranks_draw_the_global_batches_one_process_draws_at_twice_the_batch():
    one = list(build_loader(WINDOWS, _config(batch=4, max_steps=3)))
    two = list(build_loader(WINDOWS, _config(batch=2, max_steps=3), world_size=2))
    assert all(torch.equal(a, b) for a, b in zip(one, two)) and len(one) == len(two)


def test_two_ranks_drop_a_short_last_batch_fresh_or_resumed():
    """198 windows do not split into global batches of 4: every batch is still whole."""
    config = _config(batch=2, max_steps=3)
    fresh = build_loader(WINDOWS[:198], config, world_size=2)
    resumed = build_loader(WINDOWS[:198], config, samples_seen=4, start_step=1, world_size=2)
    assert {len(batch) for batch in [*fresh, *resumed]} == {4}


def test_a_resume_that_would_run_past_one_epoch_is_refused():
    config = _config(batch=4, max_steps=20)
    with pytest.raises(ValueError, match="needs 270 windows, and one epoch holds 200"):
        build_loader(WINDOWS, config, samples_seen=190, start_step=0)


def test_a_restored_optimizer_keeps_its_own_hyperparameters_and_the_saved_moments():
    parent_weight = torch.nn.Parameter(torch.ones(3))
    parent = torch.optim.AdamW([parent_weight], lr=0.1)
    LambdaLR(parent, lambda step: 1.0)            # records initial_lr, as a real run does
    parent_weight.grad = torch.ones(3)
    parent.step()
    leg_weight = torch.nn.Parameter(torch.ones(3))
    leg = torch.optim.AdamW([leg_weight], lr=0.1 * math.sqrt(2))
    restore_optimizer_state(leg, parent.state_dict())
    assert leg.param_groups[0]["lr"] == 0.1 * math.sqrt(2)
    assert "initial_lr" not in leg.param_groups[0]
    torch.testing.assert_close(leg.state[leg_weight]["exp_avg"], parent.state[parent_weight]["exp_avg"])


def test_a_resume_with_nothing_left_to_train_is_refused():
    config = _config(batch=4, max_steps=10)
    with pytest.raises(ValueError, match="set training.max_steps past 10"):
        build_loader(WINDOWS, config, samples_seen=40, start_step=10)


def test_the_wandb_mirror_logs_every_metrics_line_at_its_step(tmp_path, monkeypatch):
    logged = []
    run = types.SimpleNamespace(
        log=lambda values, step=None: logged.append((step, values)), finish=lambda: None
    )
    fake = types.SimpleNamespace(init=lambda **kwargs: run, Image=lambda path: path)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    for step in (10, 20):
        append_jsonl(tmp_path / "metrics.jsonl", step=step, loss=9.0 - step / 10)
    (tmp_path / "loss.png").write_bytes(b"")

    mirror_to_wandb(tmp_path, ExperimentConfig(run_name="test"), "abc", "project")

    assert logged[:2] == [(10, {"loss": 8.0}), (20, {"loss": 7.0})]
    assert logged[2] == (None, {"loss_curve": str(tmp_path / "loss.png")})


ROOT = Path(__file__).resolve().parents[2]


def test_training_turns_tf32_off_so_fp32_means_fp32():
    """In a fresh process, as the course image starts one: with TF32 forced on by the variable."""
    env = {**os.environ, "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1",
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")])}
    probe = ("import os, torch, scripts.train; print(os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'], "
             "torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)")
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    assert out.split() == ["0", "False", "False"]
