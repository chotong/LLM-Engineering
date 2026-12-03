"""The training loop: one step, the loop that repeats it, and what the loop measures.

`train_step` zeroes the gradients, runs forward and loss under autocast at the configured
precision, scales the loss when an fp16 run needs it, backpropagates, divides the scale back
out, and measures the gradient norm before clipping. That one norm is the diagnostic, the
clip's input and the overflow test: under a loss scaler a non-finite norm skips the step.
Parameters stay fp32 throughout, so the optimizer always updates fp32 master weights.
`train` repeats it to `max_steps`, keeps the loss spike score over the last `spike_window`
steps, logs a JSONL record every `log_interval` steps and at the last one, and writes a
checkpoint every `checkpoint_interval` steps.

Under a process group (Week 6) every rank runs this loop on its own rows of the global batch.
DDP synchronizes the gradients after backward. ZeRO-1 synchronizes them inside its optimizer's
`clip_grad_norm_`, so the clip sees the norm over every rank. The loss is averaged over ranks.
The largest attention logit is measured on rank 0's rows only, without a collective.
Only rank 0 writes metrics. A checkpoint taken under a strategy holds the weights only.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from llm_engineering.data.dataset import shift_window
from llm_engineering.utils.checkpoint import save_checkpoint
from llm_engineering.utils.config import TrainingConfig
from llm_engineering.utils.logging import append_jsonl


PRECISIONS = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


class DynamicLossScaler:
    """Scale the loss so small fp16 gradients stay representable, and back off on overflow.

    fp16 has five exponent bits, so gradients below about 6e-8 flush to zero. Multiplying the
    loss by `scale` multiplies every gradient by it too, lifting them into range; the trainer
    divides them back before using them. Each step reports whether its gradients were
    finite. Every `growth_interval` finite steps in a row the scale grows by `growth_factor`,
    and an overflow shrinks it by `backoff_factor` and restarts the streak. With
    `dynamic=False` the scale is fixed.
    """

    def __init__(self, scale=2.0**16, growth_interval=2000, growth_factor=2.0,
                 backoff_factor=0.5, dynamic=True):
        self.scale = scale
        self.growth_interval = growth_interval
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.dynamic = dynamic
        self.streak = 0

    def update(self, finite: bool) -> None:
        if not self.dynamic:
            return
        if not finite:
            self.scale *= self.backoff_factor
            self.streak = 0
            return
        self.streak += 1
        if self.streak == self.growth_interval:
            self.scale *= self.growth_factor
            self.streak = 0


# A healthy fp16 start backs off from 2**16 in about 5-8 consecutive skips. 32 in a row means
# the scale cannot recover: a static scale, or an overflow in the forward pass, which loss
# scaling does not reach.
MAX_CONSECUTIVE_SKIPS = 32


def spike_score(history: deque, loss: float) -> float | None:
    """`(loss - mean) / std` over the completed steps in `history`; None until the window is full."""
    if len(history) < history.maxlen:
        return None
    mean = statistics.fmean(history)
    # Not statistics.pstdev: it raises on a nan or an inf, and a diverging run must score nan.
    std = math.sqrt(statistics.fmean((x - mean) ** 2 for x in history))
    return (loss - mean) / std if std != 0 else 0.0


class Trainer:
    """Owns the loop. Swap the optimizer or the scheduler by passing a different one."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        train_loader,
        config: TrainingConfig,
        run_dir: str | Path,
        device: torch.device,
        strategy: str = "none",
    ):
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_loader = train_loader
        self.config = config
        self.run_dir = Path(run_dir)
        self.device = device
        self.step = 0
        # Windows drawn from the loader, stepped or skipped; a resumed run continues from it.
        self.samples_seen = 0
        self.scaler = (
            None if config.loss_scale == "none"
            else DynamicLossScaler(dynamic=config.loss_scale == "dynamic")
        )
        self.losses = deque(maxlen=config.spike_window)
        # The attention modules that can report their largest logit.
        self.attention = [m for m in model.modules() if hasattr(m, "record_max_logit")]
        self.strategy = strategy
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

    def train_step(self, raw: Tensor) -> dict:
        """One optimizer step, or one skipped step, on one `[B, S+1]` raw window batch."""
        raw = raw.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        inputs, labels = shift_window(raw)
        # Measure the largest attention logit only on steps that will be logged. This call
        # completes step `self.step + 1`.
        upcoming = self.step + 1
        logged = upcoming % self.config.log_interval == 0 or upcoming == self.config.max_steps
        for module in self.attention:
            module.record_max_logit = logged
        precision = self.config.precision
        with torch.autocast(self.device.type, dtype=PRECISIONS[precision], enabled=precision != "fp32"):
            logits = self.model(inputs)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
            if self.config.z_loss_weight:
                # z-loss pulls log Z = logsumexp(logits) toward 0, keeping the softmax normalizer small.
                normalizer = torch.logsumexp(logits.float(), dim=-1)
                loss = loss + self.config.z_loss_weight * normalizer.pow(2).mean()
        for module in self.attention:
            module.record_max_logit = False     # measured; later forwards stay free
        scale = self.scaler.scale if self.scaler is not None else 1.0
        (loss * scale).backward()
        if self.strategy == "ddp":
            self.model.finish_gradient_synchronization()
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        if scale != 1.0:
            for parameter in parameters:
                parameter.grad.div_(scale)
        # Measured on every step, clipped or not: it leads the loss, and it is the overflow test.
        # `.item()` waits for the GPU once a step; the skip decision needs the value on the host.
        max_norm = math.inf if self.config.grad_clip is None else self.config.grad_clip
        if self.strategy == "zero1":
            # The optimizer reduce-scatters the gradients into one averaged slice per rank and
            # clips by the norm over all slices.
            norm = self.optimizer.clip_grad_norm_(max_norm)
        else:
            norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()        # FSDP2: the norm over every rank's shard
        grad_norm = norm.item()
        # The rate this update used, read before the scheduler advances to the next one.
        lr = self.optimizer.param_groups[0]["lr"]
        skipped = self.scaler is not None and not math.isfinite(grad_norm)
        if skipped:
            # clip_grad_norm_ has written nan into the gradients; drop them.
            self.optimizer.zero_grad(set_to_none=True)
        else:
            self.optimizer.step()
            self.lr_scheduler.step()
        if self.scaler is not None:
            self.scaler.update(finite=not skipped)
        measured = [m.max_logit for m in self.attention if m.max_logit is not None]
        return {
            "loss": self._mean_over_ranks(loss),
            "lr": lr,
            "grad_norm": grad_norm,
            "max_attn_logit": max(measured) if measured else None,
            "loss_scale": scale if self.scaler is not None else None,
            "skipped": skipped,
        }

    def _mean_over_ranks(self, loss: Tensor) -> float:
        """The loss of the whole global batch: each rank's mean, averaged over the equal slices."""
        if self.world_size == 1:
            return loss.item()
        total = loss.detach().clone()
        dist.all_reduce(total)
        return total.item() / self.world_size

    def train(self) -> None:
        """Run to `config.max_steps`; log every `log_interval` steps and the last one."""
        self.model.train()
        metrics_path = self.run_dir / "metrics.jsonl"
        started = time.perf_counter()
        tokens = 0
        consecutive_skips = 0
        batches = iter(self.train_loader)
        while self.step < self.config.max_steps:
            try:
                raw = next(batches)
            except StopIteration:
                batches = iter(self.train_loader)
                raw = next(batches)
            self.samples_seen += raw.shape[0]
            tokens += raw.shape[0] * (raw.shape[1] - 1)
            # This rank's rows of the global batch; on one device, the whole batch.
            result = self.train_step(raw.chunk(self.world_size)[self.rank])
            record = dict(result, tokens=tokens, elapsed_s=time.perf_counter() - started)
            if result["skipped"]:
                consecutive_skips += 1
                if consecutive_skips == MAX_CONSECUTIVE_SKIPS:
                    raise RuntimeError(
                        f"{MAX_CONSECUTIVE_SKIPS} consecutive steps overflowed at loss scale "
                        f"{result['loss_scale']}; lower the scale, or look for an overflow in "
                        f"the forward pass, which scaling cannot fix"
                    )
                # Its own record, now: the step counter did not move, so the interval test
                # would miss this step or log another twice.
                if self.rank == 0:
                    append_jsonl(metrics_path, step=self.step + 1, spike_score=None, **record)
                continue
            consecutive_skips = 0
            score = spike_score(self.losses, result["loss"])
            self.losses.append(result["loss"])
            self.step += 1
            logged = self.step % self.config.log_interval == 0 or self.step == self.config.max_steps
            if logged and self.rank == 0:
                append_jsonl(metrics_path, step=self.step, spike_score=score, **record)
            interval = self.config.checkpoint_interval
            if interval is not None and self.step % interval == 0:
                save_checkpoint(
                    self.checkpoint_state(), self.run_dir / f"checkpoint-step-{self.step}.pt"
                )

    def checkpoint_state(self) -> dict:
        """What a resumed run reads back: the weights, the optimizer's moments, and where it was.

        Under any strategy it holds the weights only, by design: one checkpoint format serves
        every distributed run, and resuming a distributed run is out of scope. Every rank calls
        it, because FSDP2 gathers its shards here, and rank 0 writes the result.
        """
        if self.strategy == "none":
            return {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step": self.step,
                "samples_seen": self.samples_seen,
            }
        if self.strategy == "ddp":
            weights = self.model.module.state_dict()      # without DDP's `module.` prefix
        elif self.strategy == "fsdp2":
            weights = {name: value.full_tensor() if isinstance(value, DTensor) else value
                       for name, value in self.model.state_dict().items()}
        else:
            weights = self.model.state_dict()
        return {"model": weights, "step": self.step, "samples_seen": self.samples_seen}
