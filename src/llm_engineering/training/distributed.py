"""Data parallelism from raw collectives: DDP and ZeRO-1.

Every rank runs this code on its own rows of the global batch. `DistributedDataParallel`
keeps a whole replica on every rank and averages the gradients with all-reduce, bucket by
bucket, while backward is still running. `ZeroRedundancyAdamW` keeps the whole model too, but
each rank keeps AdamW's moments for only one 1/N slice of the parameters: it reduce-scatters
the gradients, updates its slice, and all-gathers the updated slices. Both stand on one
identity: all-reduce = reduce-scatter + all-gather.

`ZeroRedundancyAdamW` is named after `torch.distributed.optim.ZeroRedundancyOptimizer`, which
wraps any optimizer. This one is AdamW only.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn

from llm_engineering.training.optimizers import _adamw_update


class DistributedDataParallel(nn.Module):
    """Replicate the model on every rank and average the gradients, one all-reduce per bucket.

    Construction broadcasts rank 0's parameters, so every replica starts identical. The
    parameters are grouped into buckets of at most `bucket_size` bytes, in reverse
    registration order, which is roughly the order backward produces their gradients. A hook
    on each parameter launches its bucket's all-reduce as soon as the bucket's last gradient is
    ready, so later buckets travel while backward still computes earlier layers.
    `bucket_size=None` makes one bucket: the all-reduce waits for the whole backward pass.
    Call `finish_gradient_synchronization()` after `backward()` and before anything reads
    `.grad`: it waits for every bucket and leaves the average over ranks in each `.grad`.
    The wrapped model is `self.module`, and `self.buckets` is the list of buckets, each a list
    of parameters. The tests read both.
    """

    def __init__(self, module: nn.Module, bucket_size: int | None = None):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        parameters = list(module.parameters())

        for p in parameters:
            dist.broadcast(p.data, src=0)

        self.buckets = []
        bucket = []
        bucket_bytes = 0
        for p in reversed(parameters):
            p_bytes = p.numel() * p.element_size()
            if bucket and bucket_size is not None and bucket_bytes + p_bytes > bucket_size:
                self.buckets.append(bucket)
                bucket = []
                bucket_bytes = 0
            bucket.append(p)
            bucket_bytes += p_bytes
        self.buckets.append(bucket)

        self.bucket_of = {}
        for i, bucket in enumerate(self.buckets):
            for p in bucket:
                self.bucket_of[p] = i
        self.arrived = [0] * len(self.buckets)
        self.in_flight = []

        for p in parameters:
            p.register_post_accumulate_grad_hook(self.gradient_ready)

    def gradient_ready(self, p):
        i = self.bucket_of[p]
        self.arrived[i] += 1
        if self.arrived[i] == len(self.buckets[i]):
            flat = torch.cat([q.grad.reshape(-1) for q in self.buckets[i]])
            work = dist.all_reduce(flat, async_op=True)    # flat ← Σ_r flat_r
            self.in_flight.append((work, flat, i))

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        """Wait for every bucket's all-reduce and write the averaged gradients back.

        Call it once after each backward, before the clip and the step. A second call before
        the next backward changes nothing.
        """
        for work, flat, i in self.in_flight:
            work.wait()
            flat = flat / self.world_size                   # ḡ = (Σ_r g_r) / N
            offset = 0
            for p in self.buckets[i]:
                n = p.numel()
                p.grad.copy_(flat[offset:offset + n].view_as(p.grad))
                offset += n
        self.in_flight = []
        self.arrived = [0] * len(self.buckets)


class ZeroRedundancyAdamW(torch.optim.Optimizer):
    """AdamW whose state is split across ranks: each rank keeps the moments of one 1/N slice.

    Construction broadcasts rank 0's parameters, as DDP does, then takes all parameters,
    flattened and concatenated, as one vector of P elements (P counts elements, not bytes),
    padded with zeros to a multiple of N. Rank r owns the slice `[r*s, (r+1)*s)`, where
    `s = ceil(P/N)` is `self.shard_size` and `r*s` is `self.shard_start`. `params` may be a
    generator, such as `model.parameters()`, which can be iterated only once. `_flat` builds
    the padded vector from a list of tensors, and `_copy_into_parameters` writes one back.

    `clip_grad_norm_` reduce-scatters the gradients, so each rank holds the averaged gradient
    of its own slice in `self.grad_shard`, and clips it by the norm over every rank's slice.
    Neither it nor `step` needs to write anything back into the parameters' `.grad`.
    `step` cuts this rank's slice out of the current parameters, updates it with Week 5's AdamW
    rule and all-gathers the updated slices into every rank's parameters. Call
    `clip_grad_norm_` before every `step`, with `max_norm=math.inf` to measure without
    clipping: it is the call that synchronizes the gradients. The update is elementwise and
    every parameter takes the same weight decay, so one flat slice follows exactly the rule
    AdamW applies to each tensor.

    The state lives in `self.state["shard"]`: the slice's two AdamW moments and its step count,
    and no other tensor. The tests and the state probe count every tensor there. `state_dict()`
    holds only this rank's slice, so a ZeRO-1 run checkpoints its weights only.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.world_size = dist.get_world_size()
        parameters = self.param_groups[0]["params"]
        for parameter in parameters:
            dist.broadcast(parameter.data, src=0)
        count = sum(p.numel() for p in parameters)
        self.shard_size = math.ceil(count / self.world_size)
        self.shard_start = dist.get_rank() * self.shard_size
        self.grad_shard = None

    def _flat(self, tensors) -> torch.Tensor:
        """The tensors flattened into one vector, zero-padded to N slices of `shard_size`."""
        flat = torch.cat([t.reshape(-1) for t in tensors])
        return torch.nn.functional.pad(flat, (0, self.shard_size * self.world_size - flat.numel()))

    @torch.no_grad()
    def _copy_into_parameters(self, flat: torch.Tensor) -> None:
        """Copy a padded flat vector of all N slices into the parameters; drop the padding."""
        offset = 0
        for parameter in self.param_groups[0]["params"]:
            count = parameter.numel()
            parameter.copy_(flat[offset:offset + count].view_as(parameter))
            offset += count

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Reduce-scatter the gradients into this rank's slice and clip it by the global norm.

        Returns the norm before clipping, over every rank's slice, as
        `torch.nn.utils.clip_grad_norm_` returns it for unsharded gradients.
        """
        parameters = self.param_groups[0]["params"]
        flat_grad = self._flat([p.grad for p in parameters])
        grad_chunks = list(flat_grad.split(self.shard_size))

        grad_shard = torch.empty_like(grad_chunks[0])
        dist.reduce_scatter(grad_shard, grad_chunks)          # g_r ← Σ_k chunk_k[r]
        grad_shard = grad_shard / self.world_size             # g_r ← g_r / N

        norm_squared = (grad_shard * grad_shard).sum()        # ‖g_r‖²
        dist.all_reduce(norm_squared)                         # ‖g‖² = Σ_r ‖g_r‖²
        norm = norm_squared.sqrt()                            # ‖g‖

        scale = max_norm / (norm + 1e-6)                      # c = max_norm / (‖g‖ + 1e-6)
        if scale < 1:
            grad_shard = grad_shard * scale                   # g_r ← c · g_r

        self.grad_shard = grad_shard
        return norm

    @torch.no_grad()
    def step(self) -> None:
        if self.grad_shard is None:
            raise RuntimeError("call clip_grad_norm_ before step: it reduce-scatters the gradients")

        group = self.param_groups[0]
        parameters = group["params"]
        beta1, beta2 = group["betas"]

        start = self.shard_start
        end = self.shard_start + self.shard_size
        param_shard = self._flat(parameters)[start:end]       # θ_r

        _adamw_update(
            param_shard, self.grad_shard, self.state["shard"], group["lr"],
            beta1, beta2, group["eps"], group["weight_decay"],
        )

        param_chunks = [torch.empty_like(param_shard) for _ in range(self.world_size)]
        dist.all_gather(param_chunks, param_shard)            # θ ← [θ_0, θ_1, …, θ_{N−1}]
        self._copy_into_parameters(torch.cat(param_chunks))

        self.grad_shard = None
