"""Optimizers and learning-rate schedules, written from their update rules.

`AdamW` keeps two moment estimates per parameter, corrects both for starting at zero, and
shrinks the weights directly rather than adding decay to the gradient. `Muon` gives each
hidden matrix one momentum buffer and replaces the update by its nearest orthogonal matrix,
found with five Newton-Schulz steps; everything that is not a hidden matrix takes AdamW.
`build_optimizer` decides which rule a parameter gets by its role in the model.

`cosine_with_warmup` and `wsd_with_warmup` are learning-rate multipliers, and
`build_scheduler` wraps one in a `LambdaLR`. Warmup-stable-decay separates the decay from the
horizon: a stable run can be branched at any checkpoint into a short decay leg, which is how
one run serves several token budgets.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from llm_engineering.utils.config import OptimizerConfig, ScheduleConfig


def _adamw_update(
    parameter: torch.Tensor,
    grad: torch.Tensor,
    state: dict,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> None:
    """One AdamW step on one tensor, in place.

    Three optimizers use it: `AdamW` itself, `Muon` for the parameters that are not hidden
    matrices, and `ZeroRedundancyAdamW` for its flat slice.
    """
    if not state:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(parameter)
        state["exp_avg_sq"] = torch.zeros_like(parameter)
    state["step"] += 1
    step = state["step"]
    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
    # Decoupled decay: shrink the weight directly, outside the adaptive step.
    parameter.mul_(1 - lr * weight_decay)
    exp_avg.lerp_(grad, 1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    # Both moments start at zero, so early estimates are too small by these factors.
    bias_correction1 = 1 - beta1**step
    bias_correction2 = 1 - beta2**step
    denominator = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
    parameter.addcdiv_(exp_avg, denominator, value=-lr / bias_correction1)


class AdamW(torch.optim.Optimizer):
    """Adam with decoupled weight decay, the rule `torch.optim.AdamW` implements.

    Per parameter it keeps `exp_avg` (the first moment) and `exp_avg_sq` (the second), both
    fp32 like the parameter: eight bytes of state per parameter. `params` become one param
    group in the order given, because a checkpoint maps optimizer state to parameters by
    position.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                _adamw_update(
                    parameter, parameter.grad, self.state[parameter], group["lr"],
                    beta1, beta2, group["eps"], group["weight_decay"],
                )


# Jordan (2024), "Muon: An optimizer for hidden layers in neural networks": the quintic
# coefficients (a, b, c) = (3.4445, -4.7750, 2.0315), chosen so a few steps push every
# singular value of a normalized matrix into a band around 1, trading exact orthogonality
# for speed. The same post runs five steps.
NEWTON_SCHULZ_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def newton_schulz(matrix: torch.Tensor, steps: int) -> torch.Tensor:
    """Approximately orthogonalize `matrix`: keep its singular vectors, move its singular values toward 1.

    The iteration converges only for singular values up to about 1.26 (the classic cubic
    iteration allows up to the square root of 3), so the input is first divided by its
    Frobenius norm, which bounds the largest by 1. A tall matrix is transposed so
    the Gram matrix `x @ x.T` is the small one. It runs in fp32, where reference
    implementations use bf16: the course's hidden matrices, at most 512 x 1536, are small
    enough that fp32 costs little, and fp32 keeps the result independent of the run's precision.
    """
    a, b, c = NEWTON_SCHULZ_COEFFICIENTS
    x = matrix.float()
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    if tall:
        x = x.T
    return x.to(matrix.dtype)


class Muon(torch.optim.Optimizer):
    """Orthogonalized momentum for the hidden matrices, AdamW for every other parameter.

    One optimizer with two param groups, flagged `use_muon`, sharing one learning rate and
    one weight decay, so a single `LambdaLR` scales both. A hidden matrix keeps one momentum
    buffer, four bytes of state per parameter against AdamW's eight. The buffer starts at zero
    and sums, `buffer = momentum * buffer + g`, with no `1 - momentum` on the gradient as an
    average would have. Its update is the
    Nesterov look-ahead `g + momentum * buffer`, orthogonalized by `newton_schulz` and scaled
    by `update_rms_scale * sqrt(max(rows, cols))`, which brings its RMS to AdamW's (Liu et al.,
    2025, "Muon is Scalable for LLM Training", use 0.2). That shared scale is what lets Muon
    reuse AdamW's `lr` and `weight_decay`.
    """

    def __init__(
        self,
        muon_params,
        adamw_params,
        lr=1e-3,
        momentum=0.95,
        ns_steps=5,
        update_rms_scale=0.2,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    ):
        defaults = dict(
            lr=lr, momentum=momentum, ns_steps=ns_steps, update_rms_scale=update_rms_scale,
            betas=tuple(betas), eps=eps, weight_decay=weight_decay,
        )
        groups = [
            {"params": list(muon_params), "use_muon": True},
            {"params": list(adamw_params), "use_muon": False},
        ]
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not group["use_muon"]:
                    beta1, beta2 = group["betas"]
                    _adamw_update(
                        parameter, parameter.grad, state, group["lr"], beta1, beta2,
                        group["eps"], group["weight_decay"],
                    )
                    continue
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                buffer = state["momentum_buffer"]
                buffer.mul_(group["momentum"]).add_(parameter.grad)
                update = parameter.grad.add(buffer, alpha=group["momentum"])
                update = newton_schulz(update, group["ns_steps"])
                update.mul_(group["update_rms_scale"] * math.sqrt(max(parameter.shape)))
                parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.add_(update, alpha=-group["lr"])


def build_optimizer(model: nn.Module, config: OptimizerConfig) -> torch.optim.Optimizer:
    """One optimizer over every parameter, each with the rule its role in the model calls for.

    `parameters()` lists a tied weight once, so a tied head is seen once, as the
    embedding. Under Muon, the token embedding and the output head take AdamW although both
    are 2-D: they map between the vocabulary and the stream rather than transforming the
    stream, and tied they are one tensor. Every other 2-D parameter is a hidden matrix and
    takes Muon, including latent-attention bottlenecks. Everything else, such as the norm
    weights, takes AdamW. Every group keeps the order of `parameters()`: under AdamW that is
    one group of all of them, which is how the staff checkpoint's optimizer state loads.
    """
    parameters = list(model.parameters())
    if config.name == "adamw":
        return AdamW(parameters, lr=config.lr, betas=config.betas, eps=config.eps,
                     weight_decay=config.weight_decay)
    vocabulary = {id(model.token_embedding.weight), id(model.lm_head.weight)}
    hidden = [p for p in parameters if p.ndim == 2 and id(p) not in vocabulary]
    rest = [p for p in parameters if p.ndim != 2 or id(p) in vocabulary]
    return Muon(hidden, rest, lr=config.lr, momentum=config.momentum, ns_steps=config.ns_steps,
                update_rms_scale=config.update_rms_scale, betas=config.betas, eps=config.eps,
                weight_decay=config.weight_decay)


def cosine_with_warmup(step: int, warmup_steps: int, max_steps: int) -> float:
    """Learning-rate multiplier: linear warmup, then cosine decay to zero."""
    if warmup_steps > 0 and step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def wsd_with_warmup(
    step: int,
    warmup_steps: int,
    max_steps: int,
    decay_start_frac: float,
    min_lr_frac: float,
) -> float:
    """Learning-rate multiplier: linear warmup, constant, then linear decay to `min_lr_frac`.

    The decay starts at `decay_start_frac * max_steps`. At `decay_start_frac = 1.0` there is
    no decay leg and the multiplier stays 1.0 through `max_steps`, which is what a stable run
    that will be branched later uses.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return step / warmup_steps
    decay_start = decay_start_frac * max_steps
    if step <= decay_start:
        return 1.0
    progress = min(1.0, (step - decay_start) / (max_steps - decay_start))
    return 1.0 - (1.0 - min_lr_frac) * progress


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ScheduleConfig,
    max_steps: int,
    start_step: int = 0,
) -> LambdaLR:
    """The configured schedule, positioned so the next update uses step `start_step`'s rate.

    A resumed run passes the step it resumes at. The schedule is built from *this* run's
    config rather than restored from the checkpoint, because a decay branch is by definition a
    different schedule from the stable run it branches off.
    """
    if config.schedule == "wsd":
        def multiplier(step: int) -> float:
            return wsd_with_warmup(
                step, config.warmup_steps, max_steps, config.decay_start_frac, config.min_lr_frac
            )
    else:
        def multiplier(step: int) -> float:
            return cosine_with_warmup(step, config.warmup_steps, max_steps)
    if start_step > 0:
        # LambdaLR scales each group's `initial_lr`; a fresh optimizer has none yet.
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
    return LambdaLR(optimizer, multiplier, last_epoch=start_step - 1)
