"""Tests for the first optimizer loop."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import statistics

import pytest
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from llm_engineering.data.dataset import shift_window
from llm_engineering.model.transformer import Transformer
from llm_engineering.training.distributed import DistributedDataParallel, ZeroRedundancyAdamW
from llm_engineering.training.trainer import (
    MAX_CONSECUTIVE_SKIPS,
    DynamicLossScaler,
    Trainer,
    spike_score,
)
from llm_engineering.utils.checkpoint import load_checkpoint
from llm_engineering.utils.config import ModelConfig, TrainingConfig, load_config
from llm_engineering.utils.logging import read_jsonl
from tests.multiprocess import run_ranks


RAW = torch.tensor([[4, 17]])


def _trainer(model_config, run_dir, *, max_steps, log_interval, lr=1e-2, loader=None, **training):
    torch.manual_seed(0)
    model = Transformer(model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = LambdaLR(optimizer, lambda step: 1.0)
    config = TrainingConfig(
        microbatch_size_per_rank=RAW.shape[0], max_steps=max_steps, log_interval=log_interval,
        **training,
    )
    return Trainer(
        model, optimizer, scheduler, loader or [RAW], config, run_dir, torch.device("cpu")
    )


def test_train_step_returns_a_finite_loss_and_the_learning_rate_it_used(
    small_model_config, tmp_path
):
    trainer = _trainer(small_model_config, tmp_path, max_steps=1, log_interval=1)
    result = trainer.train_step(RAW)

    assert set(result) == {"loss", "lr", "grad_norm", "max_attn_logit", "loss_scale", "skipped"}
    assert result["skipped"] is False and result["loss_scale"] is None
    assert math.isfinite(result["loss"])
    assert result["lr"] == 1e-2


def test_train_step_reports_the_rate_its_update_used_not_the_next_one(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=2, log_interval=1)
    trainer.lr_scheduler = LambdaLR(trainer.optimizer, lambda step: 1.0 / (step + 1))
    assert [trainer.train_step(RAW)["lr"] for _ in range(2)] == pytest.approx([1e-2, 5e-3])


def test_thirty_steps_on_one_repeated_batch_more_than_halve_the_loss(
    small_model_config, tmp_path
):
    trainer = _trainer(small_model_config, tmp_path, max_steps=30, log_interval=30)
    first = trainer.train_step(RAW)["loss"]
    for _ in range(29):
        last = trainer.train_step(RAW)["loss"]
    assert last < first / 2


def test_train_writes_one_jsonl_line_per_log_interval(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=10, log_interval=2)
    trainer.train()

    records = read_jsonl(tmp_path / "metrics.jsonl")
    assert len(records) == 10 // 2
    assert [record["step"] for record in records] == [2, 4, 6, 8, 10]
    assert set(records[0]) == {
        "step", "loss", "lr", "tokens", "elapsed_s",
        "grad_norm", "spike_score", "max_attn_logit", "loss_scale", "skipped",
    }
    assert records[-1]["tokens"] == 10 * RAW.shape[0] * (RAW.shape[1] - 1)
    assert trainer.step == 10


def test_the_trainer_measures_the_attention_logit_on_logged_steps_only(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=4, log_interval=2)
    trainer.train()
    records = read_jsonl(tmp_path / "metrics.jsonl")
    assert all(r["max_attn_logit"] is not None for r in records)
    trainer.config.max_steps = 6
    assert trainer.train_step(RAW)["max_attn_logit"] is None    # step 5: not logged


def test_the_attention_modules_are_disarmed_once_a_logged_step_is_measured(
    small_model_config, tmp_path
):
    trainer = _trainer(small_model_config, tmp_path, max_steps=4, log_interval=2)
    trainer.train()
    assert trainer.attention
    assert all(module.record_max_logit is False for module in trainer.attention)


def test_a_final_step_off_the_interval_carries_its_attention_logit(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=5, log_interval=2)
    trainer.train()
    records = read_jsonl(tmp_path / "metrics.jsonl")
    assert [r["step"] for r in records] == [2, 4, 5]
    assert all(r["max_attn_logit"] is not None for r in records)


@pytest.mark.parametrize("planted", [(3.0, 7.0), (7.0, 3.0)])
def test_the_logged_attention_logit_is_the_largest_over_the_layers(small_model_config, tmp_path, planted):
    trainer = _trainer(small_model_config, tmp_path, max_steps=1, log_interval=1)
    for module, value in zip(trainer.attention, planted, strict=True):
        module.register_forward_hook(lambda m, args, out, value=value: setattr(m, "max_logit", value))
    assert trainer.train_step(RAW)["max_attn_logit"] == 7.0


def test_the_entry_point_writes_the_four_run_files(project_root, tmp_path, monkeypatch):
    from scripts.train import main

    monkeypatch.chdir(project_root)
    exit_code = main(
        ["--config", "configs/debug.yaml", "--run-dir", str(tmp_path), "--device", "cpu"]
    )

    assert exit_code == 0
    for name in ("config.yaml", "metrics.jsonl", "checkpoint.pt", "loss.png"):
        assert (tmp_path / name).is_file(), name
    assert set(torch.load(tmp_path / "checkpoint.pt", weights_only=True)) == {"model", "optimizer", "step", "samples_seen", "lr_scheduler", "config_fingerprint"}
    assert len(read_jsonl(tmp_path / "metrics.jsonl")) == 10


def test_the_scaler_starts_at_the_spec_values():
    scaler = DynamicLossScaler()
    assert (scaler.scale, scaler.growth_interval, scaler.growth_factor, scaler.backoff_factor) == (2.0**16, 2000, 2.0, 0.5)


def test_the_scale_doubles_after_a_full_streak_of_finite_steps():
    scaler = DynamicLossScaler(scale=16.0, growth_interval=3)
    scaler.update(finite=True)
    scaler.update(finite=True)
    assert scaler.scale == 16.0
    scaler.update(finite=True)
    assert (scaler.scale, scaler.streak) == (32.0, 0)


def test_an_overflow_halves_the_scale_and_restarts_the_streak():
    scaler = DynamicLossScaler(scale=16.0, growth_interval=3)
    scaler.update(finite=True)
    scaler.update(finite=True)
    scaler.update(finite=False)
    assert (scaler.scale, scaler.streak) == (8.0, 0)
    for _ in range(3):
        scaler.update(finite=True)
    assert scaler.scale == 16.0


def test_a_static_scale_neither_grows_nor_backs_off():
    scaler = DynamicLossScaler(scale=16.0, growth_interval=1, dynamic=False)
    scaler.update(finite=True)
    scaler.update(finite=False)
    assert scaler.scale == 16.0


def _grad_norm_by_hand(model_config, raw):
    torch.manual_seed(0)
    model = Transformer(model_config)
    inputs, labels = raw[:, :-1], raw[:, 1:]
    F.cross_entropy(model(inputs).flatten(0, 1), labels.flatten()).backward()
    return torch.linalg.vector_norm(
        torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])
    ).item()


def test_the_logged_grad_norm_is_the_pre_clip_norm(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=1, log_interval=1, grad_clip=1e-6)
    result = trainer.train_step(RAW)
    assert result["grad_norm"] == pytest.approx(_grad_norm_by_hand(small_model_config, RAW), rel=1e-5)
    assert result["grad_norm"] > 1e-6


def test_the_clip_bounds_the_update_the_optimizer_takes(small_model_config, tmp_path):
    """Under SGD at lr 1 the step is the gradient itself, so its norm is the clipped norm."""
    trainer = _trainer(small_model_config, tmp_path, max_steps=1, log_interval=1, grad_clip=1e-3)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=1.0)
    trainer.lr_scheduler = LambdaLR(trainer.optimizer, lambda step: 1.0)
    before = [p.detach().clone() for p in trainer.model.parameters()]
    result = trainer.train_step(RAW)
    moved = torch.linalg.vector_norm(
        torch.stack([(p.detach() - b).norm() for p, b in zip(trainer.model.parameters(), before)])
    ).item()
    assert result["grad_norm"] > 1e-2
    assert moved == pytest.approx(1e-3, rel=1e-3)


def test_the_logged_grad_norm_does_not_depend_on_the_loss_scale(small_model_config, tmp_path):
    """Unscale, then measure: the norm is always in true units, whatever the scale."""
    plain = _trainer(small_model_config, tmp_path / "plain", max_steps=1, log_interval=1)
    scaled = _trainer(small_model_config, tmp_path / "scaled", max_steps=1, log_interval=1,
                      loss_scale="static")
    plain_result, scaled_result = plain.train_step(RAW), scaled.train_step(RAW)
    assert scaled_result["loss_scale"] == 2.0**16
    assert scaled_result["loss"] == pytest.approx(plain_result["loss"], rel=1e-6)   # the unscaled loss
    assert scaled_result["grad_norm"] == pytest.approx(plain_result["grad_norm"], rel=1e-4)


def _poison(trainer):
    """Make every gradient of one weight infinite: a synthetic overflow, no fp16 GEMM needed."""
    weight = next(trainer.model.parameters())
    return weight.register_hook(lambda grad: grad * float("inf"))


def test_an_overflow_under_a_scaler_skips_the_step_and_advances_nothing(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=1, log_interval=1, loss_scale="dynamic")
    before = [p.detach().clone() for p in trainer.model.parameters()]
    _poison(trainer)
    result = trainer.train_step(RAW)
    assert result["skipped"] is True
    assert trainer.lr_scheduler.last_epoch == 0
    assert len(trainer.optimizer.state) == 0
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
    assert trainer.scaler.scale == 2.0**15
    assert result["loss_scale"] == 2.0**16          # the scale the skipped step ran at


def test_without_a_scaler_a_non_finite_norm_is_logged_and_the_step_taken(small_model_config, tmp_path):
    """loss_scale none is the configuration that exists to diverge; it must not be rescued."""
    trainer = _trainer(small_model_config, tmp_path, max_steps=1, log_interval=1)
    _poison(trainer)
    result = trainer.train_step(RAW)
    assert result["skipped"] is False and not math.isfinite(result["grad_norm"])
    assert trainer.lr_scheduler.last_epoch == 1


def test_z_loss_adds_the_mean_squared_log_normalizer(small_model_config, tmp_path):
    raw = torch.tensor([[4, 17, 9, 33, 2], [8, 51, 3, 70, 26]])
    trainer = _trainer(small_model_config, tmp_path, max_steps=1, log_interval=1, z_loss_weight=0.5)
    torch.manual_seed(0)
    model = Transformer(small_model_config)
    # A large head makes log Z differ between positions, so the mean of its squares is not
    # the square of its mean.
    with torch.no_grad():
        for m in (trainer.model, model):
            m.lm_head.weight.mul_(30.0)
    logits = model(raw[:, :-1])
    expected = F.cross_entropy(logits.flatten(0, 1), raw[:, 1:].flatten()) + 0.5 * torch.logsumexp(logits, -1).pow(2).mean()
    assert trainer.train_step(raw)["loss"] == pytest.approx(expected.item(), rel=1e-5)


def test_bf16_autocast_tracks_the_fp32_loss(small_model_config, tmp_path):
    fp32 = _trainer(small_model_config, tmp_path / "fp32", max_steps=1, log_interval=1)
    bf16 = _trainer(small_model_config, tmp_path / "bf16", max_steps=1, log_interval=1, precision="bf16")
    assert bf16.train_step(RAW)["loss"] == pytest.approx(fp32.train_step(RAW)["loss"], rel=2e-2)
    assert all(p.dtype == torch.float32 for p in bf16.model.parameters())   # fp32 master weights


def test_bf16_runs_the_forward_in_bf16(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=1, log_interval=1, precision="bf16")
    dtypes = []
    trainer.model.lm_head.register_forward_hook(lambda module, args, out: dtypes.append(out.dtype))
    trainer.train_step(RAW)
    assert dtypes == [torch.bfloat16]


def test_the_spike_score_is_the_loss_in_standard_deviations_of_the_window():
    history = deque([1.0, 1.2, 0.8, 1.0], maxlen=4)
    mean, std = 1.0, statistics.pstdev([1.0, 1.2, 0.8, 1.0])
    assert spike_score(history, 3.0) == pytest.approx((3.0 - mean) / std)
    assert spike_score(deque([1.0, 1.2], maxlen=4), 3.0) is None     # window not full yet
    assert spike_score(deque([1.0] * 4, maxlen=4), 2.0) == 0.0       # a flat window scores 0


def test_a_loss_window_holding_a_non_finite_loss_scores_nan_and_does_not_raise():
    assert math.isnan(spike_score(deque([1.0, 2.0, 3.0, math.nan], maxlen=4), 2.0))
    assert math.isnan(spike_score(deque([1.0, 2.0, 3.0, math.inf], maxlen=4), 2.0))


def test_the_logged_spike_score_excludes_the_step_it_scores(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=6, log_interval=1, spike_window=3)
    trainer.train()
    records = read_jsonl(tmp_path / "metrics.jsonl")
    losses = [r["loss"] for r in records]
    assert [r["spike_score"] for r in records[:3]] == [None, None, None]
    for t in range(3, 6):
        window = deque(losses[t - 3:t], maxlen=3)
        assert records[t]["spike_score"] == pytest.approx(spike_score(window, losses[t]))


def test_the_final_step_is_logged_even_off_the_interval(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=7, log_interval=3)
    trainer.train()
    assert [r["step"] for r in read_jsonl(tmp_path / "metrics.jsonl")] == [3, 6, 7]


def test_a_skipped_step_gets_its_own_record_and_consumes_no_budget(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=4, log_interval=2, loss_scale="dynamic",
                       loader=[RAW] * 10)
    handle = _poison(trainer)
    original = trainer.train_step

    def overflow_once(raw):
        result = original(raw)
        handle.remove()          # only the first attempt overflows
        return result

    trainer.train_step = overflow_once
    trainer.train()
    records = read_jsonl(tmp_path / "metrics.jsonl")
    assert [(r["step"], r["skipped"]) for r in records] == [(1, True), (2, False), (4, False)]
    assert trainer.step == 4
    assert trainer.samples_seen == 5 * RAW.shape[0]      # five windows drawn, one skipped
    assert len(trainer.losses) == 4                      # completed steps only


def test_an_unrecoverable_overflow_stops_the_run_and_names_the_scale(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=2, log_interval=1, loss_scale="static",
                       loader=[RAW] * 40)
    _poison(trainer)
    assert trainer.train_step(RAW)["skipped"] is True     # every attempt overflows
    with pytest.raises(RuntimeError, match="32 consecutive steps overflowed at loss scale 65536.0"):
        trainer.train()
    assert trainer.samples_seen == MAX_CONSECUTIVE_SKIPS * RAW.shape[0]


def test_the_skip_bound_counts_consecutive_skips_only(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=40, log_interval=40,
                       loss_scale="static", loader=[RAW] * 80)
    weight = next(trainer.model.parameters())
    original, calls = trainer.train_step, []

    def every_other(raw):
        calls.append(raw)
        handle = weight.register_hook(lambda g: g * float("inf")) if len(calls) % 2 else None
        try:
            return original(raw)
        finally:
            if handle is not None:
                handle.remove()

    trainer.train_step = every_other
    trainer.train()                      # 40 skips in all, never two in a row
    assert (trainer.step, len(calls)) == (40, 80)


def test_checkpoints_are_written_every_interval_under_their_step(small_model_config, tmp_path):
    trainer = _trainer(small_model_config, tmp_path, max_steps=5, log_interval=5, checkpoint_interval=2,
                       loader=[RAW] * 10)
    trainer.train()
    assert sorted(p.name for p in tmp_path.glob("checkpoint-step-*.pt")) == [
        "checkpoint-step-2.pt", "checkpoint-step-4.pt"
    ]
    state = load_checkpoint(tmp_path / "checkpoint-step-4.pt")
    assert set(state) == {"model", "optimizer", "step", "samples_seen"}
    assert (state["step"], state["samples_seen"]) == (4, 4 * RAW.shape[0])


def test_samples_seen_continues_from_a_resumed_prefix_at_another_batch_size(small_model_config, tmp_path):
    """A leg resumed from a parent that drew 12 windows keeps counting from 12, at its own batch."""
    batch = torch.cat([RAW, RAW])
    trainer = _trainer(small_model_config, tmp_path, max_steps=3, log_interval=3, loader=[batch] * 5)
    trainer.samples_seen = 12
    trainer.train()
    assert trainer.samples_seen == 12 + 3 * 2
    assert trainer.checkpoint_state()["samples_seen"] == 18


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_a_run_resumed_from_its_step_checkpoint_repeats_the_uninterrupted_run(
    optimizer, project_root, tmp_path, monkeypatch
):
    """Weights, moments, step, schedule and data order all carry over, so on CPU a resumed
    run under the same config reproduces the uninterrupted run's steps 5-8 exactly."""
    from copy import deepcopy

    from scripts.train import run_training
    from llm_engineering.utils.config import load_config

    monkeypatch.chdir(project_root)
    config = load_config("configs/debug.yaml")
    config.training.max_steps, config.training.checkpoint_interval = 8, 4
    config.optimizer.weight_decay = 0.1
    if optimizer == "muon":
        config.optimizer.name = "muon"
        config.optimizer.momentum, config.optimizer.ns_steps, config.optimizer.update_rms_scale = 0.95, 5, 0.2
    run_training(config, tmp_path / "whole", "cpu")
    leg = deepcopy(config)
    leg.training.checkpoint_interval = None
    run_training(leg, tmp_path / "leg", "cpu", resume=tmp_path / "whole" / "checkpoint-step-4.pt")

    whole = read_jsonl(tmp_path / "whole" / "metrics.jsonl")[4:]
    resumed = read_jsonl(tmp_path / "leg" / "metrics.jsonl")
    assert [r["step"] for r in resumed] == [5, 6, 7, 8]
    for key in ("loss", "lr", "grad_norm"):
        assert [r[key] for r in resumed] == pytest.approx([r[key] for r in whole], rel=1e-6), key
    final = load_checkpoint(tmp_path / "leg" / "checkpoint.pt")
    assert (final["step"], final["samples_seen"]) == (8, 8 * config.training.microbatch_size_per_rank)


# ---- Week 6: the strategy hook ----

ROOT = Path(__file__).resolve().parents[2]
# small_model_config's values: a fixture is not visible inside a spawned rank.
TINY = ModelConfig(d_model=64, n_heads=2, n_layers=2, vocab_size=100, d_ff=192,
                   max_context_length=64, pos_encoding="rope")
# configs/week-05-debug.yaml for 3 steps in fp32 on CPU, measured before the strategy hook.
WEEK_5_DEBUG_LOSSES = [9.010706901550293, 8.99258804321289, 9.021181106567383]


def test_without_a_process_group_a_run_reproduces_its_week_5_losses(tmp_path):
    from scripts.train import run_training
    config = load_config(ROOT / "configs/week-05-debug.yaml")
    config.training.max_steps, config.training.log_interval = 3, 1
    config.training.checkpoint_interval, config.training.precision = None, "fp32"
    config.data.tokens_path = str(ROOT / config.data.tokens_path)
    run = run_training(config, tmp_path, "cpu")
    assert [r["loss"] for r in read_jsonl(run / "metrics.jsonl")] == pytest.approx(WEEK_5_DEBUG_LOSSES, rel=1e-4)


def _two_rank_trainer(rank, world, strategy, root):
    torch.manual_seed(0)
    model = Transformer(TINY)
    if strategy == "ddp":
        model = DistributedDataParallel(model, 4096)
        optimizer = torch.optim.AdamW(model.module.parameters(), lr=1e-3)
    else:
        optimizer = ZeroRedundancyAdamW(model.parameters(), lr=1e-3)
    batches = [torch.randint(0, TINY.vocab_size, (4, 9), generator=torch.Generator().manual_seed(s)) for s in range(2)]
    config = TrainingConfig(microbatch_size_per_rank=2, max_steps=2, log_interval=1, grad_clip=1.0)
    lr_scheduler = LambdaLR(optimizer, lambda step: 1.0)
    run_dir = Path(root) / f"rank-{rank}"
    run_dir.mkdir()                           # the Trainer does not create its run directory
    trainer = Trainer(model, optimizer, lr_scheduler, batches, config, run_dir,
                      torch.device("cpu"), strategy)
    rows, train_step = [], trainer.train_step
    trainer.train_step = lambda raw: (rows.append(raw.clone()), train_step(raw))[1]
    trainer.train()
    state = trainer.checkpoint_state()
    metrics = run_dir / "metrics.jsonl"
    records = read_jsonl(metrics) if metrics.exists() else None
    return records, sorted(state), sorted(state["model"])[:3], rows[0]


@pytest.mark.parametrize("strategy", ["ddp", "zero1"])
def test_two_ranks_log_once_the_whole_batch_loss_and_checkpoint_weights_only(strategy, tmp_path):
    (records, keys, model_keys, rows), (other, _, _, other_rows) = run_ranks(
        _two_rank_trainer, 2, strategy, str(tmp_path))
    raw = torch.randint(0, TINY.vocab_size, (4, 9), generator=torch.Generator().manual_seed(0))
    assert torch.equal(rows, raw[:2]) and torch.equal(other_rows, raw[2:]), "each rank trains its own rows"
    assert other is None, "only rank 0 writes metrics"
    assert [r["tokens"] for r in records] == [32, 64], "tokens count the global batch"
    assert keys == ["model", "samples_seen", "step"]
    assert not any(key.startswith("module.") for key in model_keys)
    # the logged loss and gradient norm are the whole batch's, which one process computes at the
    # same weights
    torch.manual_seed(0)
    model = Transformer(TINY)
    inputs, labels = shift_window(raw)
    loss = F.cross_entropy(model(inputs).flatten(0, 1), labels.flatten())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), math.inf).item()
    assert records[0]["loss"] == pytest.approx(loss.item(), rel=1e-5)
    assert records[0]["grad_norm"] == pytest.approx(norm, rel=1e-5)
