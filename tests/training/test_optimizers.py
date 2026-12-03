"""Tests for the Week 5 optimizers and learning-rate schedules."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch.optim.lr_scheduler import LambdaLR

from llm_engineering.model.transformer import Transformer
from llm_engineering.training.optimizers import (
    AdamW,
    Muon,
    build_optimizer,
    build_scheduler,
    newton_schulz,
    wsd_with_warmup,
)
from llm_engineering.utils.config import ModelConfig, OptimizerConfig, ScheduleConfig, load_config

ROOT = Path(__file__).resolve().parents[2]

# Five quintic Newton-Schulz steps on a random Gaussian matrix, seeds 0-4, shapes 64x192,
# 192x64, 512x1536, 1536x512 and 96x384 (torch 2.13.0): singular values 0.6818-1.1344. The
# band widens that by 0.05 each side. It holds for these rectangular shapes only: a square
# random matrix has near-zero singular values that five steps do not lift (0.09-0.29).
SINGULAR_VALUE_BAND = (0.63, 1.19)


def test_wsd_warms_up_holds_then_decays_linearly_to_its_floor():
    # warmup 10, decay from step 80 of 100 to 0.1
    assert wsd_with_warmup(0, 10, 100, 0.8, 0.1) == 0.0
    assert wsd_with_warmup(5, 10, 100, 0.8, 0.1) == 0.5
    assert wsd_with_warmup(10, 10, 100, 0.8, 0.1) == 1.0
    assert wsd_with_warmup(80, 10, 100, 0.8, 0.1) == 1.0
    assert wsd_with_warmup(90, 10, 100, 0.8, 0.1) == pytest.approx(0.55)
    assert wsd_with_warmup(100, 10, 100, 0.8, 0.1) == pytest.approx(0.1)


def test_wsd_with_no_decay_leg_holds_one_through_the_final_step():
    """decay_start_frac 1.0 is a stable run: LambdaLR evaluates the multiplier at max_steps
    after the last update, and a zero-length decay must not divide by zero there."""
    assert [wsd_with_warmup(step, 4, 20, 1.0, 0.0) for step in range(4, 21)] == [1.0] * 17


def _one_parameter_optimizer(lr=0.1):
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)


def _lrs(optimizer, scheduler, steps):
    rates = []
    for _ in range(steps):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return rates


@pytest.mark.parametrize("schedule", ["cosine", "wsd"])
def test_a_fast_forwarded_scheduler_continues_the_uninterrupted_learning_rate(schedule):
    config = ScheduleConfig(
        schedule=schedule, warmup_steps=5,
        decay_start_frac=0.6 if schedule == "wsd" else None,
        min_lr_frac=0.0 if schedule == "wsd" else None,
    )
    whole = _one_parameter_optimizer()
    uninterrupted = _lrs(whole, build_scheduler(whole, config, 50), 50)
    resumed = _one_parameter_optimizer()
    tail = _lrs(resumed, build_scheduler(resumed, config, 50, start_step=30), 20)
    assert tail == pytest.approx(uninterrupted[30:])


def test_a_decay_branch_starts_at_the_stable_rate_it_resumes_from():
    """The branch is a new schedule: max_steps = s + leg, decay_start_frac = s / max_steps."""
    stable = ScheduleConfig(schedule="wsd", warmup_steps=5, decay_start_frac=1.0, min_lr_frac=0.0)
    parent = _one_parameter_optimizer()
    parent_lrs = _lrs(parent, build_scheduler(parent, stable, 100), 60)
    branch = ScheduleConfig(schedule="wsd", warmup_steps=5, decay_start_frac=60 / 66, min_lr_frac=0.0)
    leg = _one_parameter_optimizer()
    leg_lrs = _lrs(leg, build_scheduler(leg, branch, 66, start_step=60), 6)
    assert parent_lrs[-1] == pytest.approx(0.1)
    assert leg_lrs[0] == pytest.approx(0.1)          # continuous at the branch point
    assert leg_lrs == sorted(leg_lrs, reverse=True)  # then decaying
    assert leg_lrs[-1] < 0.1 / 5


def test_adamw_matches_torch_adamw_over_ten_steps_in_fp64():
    torch.manual_seed(0)
    ours_parameter = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
    reference_parameter = ours_parameter.detach().clone().requires_grad_()
    hyperparameters = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    ours = AdamW([ours_parameter], **hyperparameters)
    reference = torch.optim.AdamW(
        [reference_parameter], **hyperparameters, amsgrad=False, maximize=False, foreach=False
    )
    for _ in range(10):
        grad = torch.randn(7, 5, dtype=torch.float64)
        ours_parameter.grad, reference_parameter.grad = grad.clone(), grad.clone()
        ours.step()
        reference.step()
        torch.testing.assert_close(ours_parameter, reference_parameter, rtol=0, atol=1e-12)


def test_adamw_takes_the_rate_the_scheduler_writes_into_its_group():
    torch.manual_seed(0)
    ours = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    theirs = ours.detach().clone().requires_grad_()
    optimizers = [AdamW([ours], lr=1e-2), torch.optim.AdamW([theirs], lr=1e-2, foreach=False)]
    schedulers = [LambdaLR(optimizer, lambda step: 0.5**step) for optimizer in optimizers]
    for _ in range(5):
        grad = torch.randn_like(ours)
        ours.grad, theirs.grad = grad.clone(), grad.clone()
        for optimizer, scheduler in zip(optimizers, schedulers):
            optimizer.step()
            scheduler.step()
    torch.testing.assert_close(ours, theirs, rtol=0, atol=1e-12)


def test_adamw_decays_the_weight_itself_not_the_gradient():
    """A zero gradient leaves both moments at zero, so only the decoupled decay moves the weight.
    Decay added to the gradient instead would take one full learning-rate step: 4 - 0.1 = 3.9."""
    parameter = torch.nn.Parameter(torch.full((3,), 4.0, dtype=torch.float64))
    optimizer = AdamW([parameter], lr=0.1, weight_decay=0.5)
    parameter.grad = torch.zeros(3, dtype=torch.float64)
    optimizer.step()
    torch.testing.assert_close(parameter.detach(), torch.full((3,), 4.0 * (1 - 0.1 * 0.5), dtype=torch.float64))


def test_adamw_bias_correction_makes_the_first_step_one_learning_rate_long():
    """After one step m/(1-b1) = g and v/(1-b2) = g**2, so the update is lr * g / (|g| + eps)."""
    parameter = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
    optimizer = AdamW([parameter], lr=0.01, betas=(0.9, 0.999), eps=0.0, weight_decay=0.0)
    parameter.grad = torch.tensor([3.0, -2.0, 0.5, -0.1], dtype=torch.float64)
    optimizer.step()
    torch.testing.assert_close(parameter.detach(), -0.01 * torch.sign(parameter.grad))


def test_adamw_counts_its_steps_as_a_python_int():
    """The course checkpoints store `step` as an int. A tensor counter could not resume them."""
    parameter = torch.nn.Parameter(torch.ones(3))
    optimizer = AdamW([parameter], lr=1e-3)
    parameter.grad = torch.ones(3)
    optimizer.step()
    assert type(optimizer.state[parameter]["step"]) is int


def test_adamw_keeps_its_state_under_the_torch_names():
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = AdamW([parameter])
    parameter.grad = torch.ones(2)
    optimizer.step()
    assert set(optimizer.state[parameter]) == {"step", "exp_avg", "exp_avg_sq"}


@pytest.mark.parametrize("shape", [(64, 192), (192, 64)], ids=["wide", "tall"])
def test_newton_schulz_pushes_every_singular_value_into_the_pinned_band(shape):
    torch.manual_seed(0)
    matrix = torch.randn(*shape)
    singular_values = torch.linalg.svdvals(newton_schulz(matrix, steps=5))
    # Five quintic steps do not reach 1 exactly; they land every singular value in a band
    # around it.
    assert singular_values.min() > SINGULAR_VALUE_BAND[0]
    assert singular_values.max() < SINGULAR_VALUE_BAND[1]


def test_newton_schulz_keeps_the_input_dtype_and_shape():
    matrix = torch.randn(8, 24, dtype=torch.bfloat16)
    result = newton_schulz(matrix, steps=5)
    assert result.shape == (8, 24) and result.dtype == torch.bfloat16


def test_newton_schulz_computes_in_fp32_whatever_the_input_dtype():
    torch.manual_seed(0)
    matrix = torch.randn(8, 24, dtype=torch.bfloat16)
    assert torch.equal(newton_schulz(matrix, steps=5), newton_schulz(matrix.float(), steps=5).bfloat16())


def test_a_muon_step_moves_a_hidden_matrix_by_the_update_rms_it_matches_to_adamw():
    """An orthogonal m x n matrix (m <= n) has RMS 1/sqrt(n); scaled by 0.2 * sqrt(max(m, n))
    the update's RMS is 0.2, the typical RMS of an AdamW update."""
    torch.manual_seed(0)
    matrix = torch.nn.Parameter(torch.zeros(32, 96))
    optimizer = Muon([matrix], [], lr=1.0, momentum=0.95, ns_steps=5, update_rms_scale=0.2, weight_decay=0.0)
    matrix.grad = torch.randn(32, 96)
    optimizer.step()
    rms = matrix.detach().pow(2).mean().sqrt().item()
    assert 0.2 * SINGULAR_VALUE_BAND[0] < rms < 0.2 * SINGULAR_VALUE_BAND[1]


def test_three_muon_steps_follow_the_update_rule_by_hand():
    """Nesterov momentum, orthogonalization, the RMS scale and decoupled decay, in that order."""
    torch.manual_seed(0)
    matrix = torch.nn.Parameter(torch.randn(8, 24))
    expected = matrix.detach().clone()
    buffer = torch.zeros_like(expected)
    optimizer = Muon([matrix], [torch.nn.Parameter(torch.zeros(1))], lr=0.05, momentum=0.9,
                     ns_steps=3, update_rms_scale=0.2, weight_decay=0.1)
    for _ in range(3):
        grad = torch.randn(8, 24)
        matrix.grad = grad.clone()
        optimizer.step()
        buffer = 0.9 * buffer + grad
        update = newton_schulz(grad + 0.9 * buffer, 3) * 0.2 * math.sqrt(24)
        expected = expected * (1 - 0.05 * 0.1) - 0.05 * update
    torch.testing.assert_close(matrix.detach(), expected)


def test_newton_schulz_applies_the_quintic_to_each_normalized_singular_value():
    """The iteration acts on the singular values alone, each through the same polynomial."""
    torch.manual_seed(0)
    matrix = torch.randn(16, 48)
    sigma = torch.linalg.svdvals(matrix) / matrix.norm()
    for _ in range(5):
        sigma = 3.4445 * sigma - 4.7750 * sigma**3 + 2.0315 * sigma**5
    result = torch.linalg.svdvals(newton_schulz(matrix, steps=5))
    torch.testing.assert_close(result.sort().values, sigma.sort().values, rtol=1e-4, atol=1e-4)


def test_muon_gives_every_non_matrix_parameter_the_adamw_update():
    torch.manual_seed(0)
    norm_weight = torch.nn.Parameter(torch.ones(16))
    reference = torch.nn.Parameter(torch.ones(16))
    muon = Muon([torch.nn.Parameter(torch.zeros(4, 4))], [norm_weight], lr=0.01, momentum=0.95,
                ns_steps=5, update_rms_scale=0.2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    adamw = AdamW([reference], lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    for _ in range(3):
        grad = torch.randn(16)
        norm_weight.grad, reference.grad = grad.clone(), grad.clone()
        muon.step()
        adamw.step()
    torch.testing.assert_close(norm_weight, reference)


def test_muon_is_one_optimizer_with_two_groups_and_one_learning_rate():
    muon = Muon([torch.nn.Parameter(torch.zeros(4, 4))], [torch.nn.Parameter(torch.zeros(4))], lr=0.02,
                momentum=0.95, ns_steps=5, update_rms_scale=0.2)
    assert [group["use_muon"] for group in muon.param_groups] == [True, False]
    assert {group["lr"] for group in muon.param_groups} == {0.02}


MUON = OptimizerConfig(name="muon", momentum=0.95, ns_steps=5, update_rms_scale=0.2)


def _groups(model, config):
    optimizer = build_optimizer(model, config)
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return [
        (group.get("use_muon", False), sorted(names[id(p)] for p in group["params"]))
        for group in optimizer.param_groups
    ]


@pytest.mark.parametrize("attention", ["mha", "mla"])
def test_every_parameter_lands_in_exactly_one_group(attention):
    extra = {"d_c": 16, "d_r": 8} if attention == "mla" else {}
    model = Transformer(ModelConfig(d_model=64, n_heads=2, n_layers=2, vocab_size=128,
                                    max_context_length=32, attention=attention, **extra))
    grouped = [name for _, names in _groups(model, MUON) for name in names]
    assert sorted(grouped) == sorted(name for name, _ in model.named_parameters())


def test_the_rule_is_by_role_not_shape_so_the_tied_embedding_takes_adamw():
    """The tied embedding is 2-D, like every hidden matrix, and is also the output head."""
    model = Transformer(ModelConfig(d_model=64, n_heads=2, n_layers=1, vocab_size=128,
                                    max_context_length=32, tie_embeddings=True))
    (muon_flag, muon_names), (adamw_flag, adamw_names) = _groups(model, MUON)
    assert (muon_flag, adamw_flag) == (True, False)
    assert "token_embedding.weight" in adamw_names
    assert all(model.get_parameter(name).ndim == 2 for name in muon_names)
    assert "blocks.0.mlp.fc1.weight" in muon_names and "blocks.0.attn.q_proj.weight" in muon_names
    assert "blocks.0.attn_norm.weight" in adamw_names


def test_an_untied_head_also_takes_adamw():
    model = Transformer(ModelConfig(d_model=64, n_heads=2, n_layers=1, vocab_size=128,
                                    max_context_length=32, tie_embeddings=False))
    (_, muon_names), (_, adamw_names) = _groups(model, MUON)
    assert {"token_embedding.weight", "lm_head.weight"} <= set(adamw_names)
    assert not {"token_embedding.weight", "lm_head.weight"} & set(muon_names)


def _old_cosine(step, warmup_steps, max_steps):
    """scripts/train.py's schedule before Week 5, verbatim, as the reference."""
    if warmup_steps > 0 and step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


# The Week 2-4 configs in this repository; the staff's own run configs are checked separately.
WEEK_TWO_TO_FOUR_CONFIGS = [
    "configs/base.yaml", "configs/debug.yaml", "configs/week-02.yaml", "configs/week-03.yaml",
    "configs/week-03-chinchilla.yaml", "configs/week-04.yaml", "configs/week-04-debug.yaml",
]


def assert_same_optimizer_and_schedule_as_before_week_five(config):
    """The AdamW hyperparameters and LR curve scripts/train.py built before Week 5."""
    with torch.device("meta"):
        model = Transformer(config.model)
    ours = build_optimizer(model, config.optimizer)
    before = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr,
                               weight_decay=config.optimizer.weight_decay)
    assert isinstance(ours, AdamW) and len(ours.param_groups) == 1
    for key in ("lr", "eps", "weight_decay"):
        assert ours.param_groups[0][key] == before.param_groups[0][key], key
    assert tuple(ours.param_groups[0]["betas"]) == tuple(before.param_groups[0]["betas"])
    assert [id(p) for p in ours.param_groups[0]["params"]] == [id(p) for p in model.parameters()]
    scheduler = build_scheduler(ours, config.schedule, config.training.max_steps)
    max_steps, warmup_steps = config.training.max_steps, config.schedule.warmup_steps
    for step in sorted({0, 1, warmup_steps, max_steps // 2, max_steps}):
        assert scheduler.lr_lambdas[0](step) == _old_cosine(step, warmup_steps, max_steps)


@pytest.mark.parametrize("relative", WEEK_TWO_TO_FOUR_CONFIGS)
def test_a_week_two_to_four_config_builds_the_optimizer_and_schedule_it_always_had(relative):
    assert_same_optimizer_and_schedule_as_before_week_five(load_config(ROOT / relative))


@pytest.mark.parametrize("name", ["adamw", "muon"])
def test_build_optimizer_carries_every_configured_hyperparameter(name):
    muon_fields = {"momentum": 0.85, "ns_steps": 3, "update_rms_scale": 0.3} if name == "muon" else {}
    config = OptimizerConfig(name=name, lr=0.02, betas=[0.8, 0.9], eps=1e-6, weight_decay=0.3,
                             **muon_fields)
    model = Transformer(ModelConfig(d_model=64, n_heads=2, n_layers=1, vocab_size=128,
                                    max_context_length=32))
    for group in build_optimizer(model, config).param_groups:
        assert (group["lr"], tuple(group["betas"]), group["eps"], group["weight_decay"]) == (
            0.02, (0.8, 0.9), 1e-6, 0.3
        )
        for key, value in muon_fields.items():
            assert group[key] == value, key
