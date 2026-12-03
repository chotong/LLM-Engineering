"""Course-provided Week 6 harness: launch the ranks, time the collectives, probe the state.

`compare.py` decides what is measured and what the numbers mean. This module does the
mechanics:

- `launch` runs a script on N CPU ranks under torchrun (`python -m torch.distributed.run`),
  so a laptop needs no launcher of its own.
- `time_collective` times one collective as the lecture prices it: every rank released
  together by a barrier, the median of repeated calls, the slowest rank's median.
- `collectives_sweep` times all-reduce, reduce-scatter and all-gather at each size, and checks
  that all-reduce equals reduce-scatter followed by all-gather on the same input.
- `state_probe` builds the model for one strategy through `scripts/train.py`'s
  `wrap_for_strategy` and runs steps by hand. It counts the parameters, gradients and
  optimizer state each rank holds, and on a GPU the memory allocated after each phase and the
  step time.
- `parameter_count`, `local_bytes` and `optimizer_state_bytes` count what a model, a tensor
  and an optimizer hold.
- `digest`, `write_record` and `environment` live in `llm_engineering.utils.experiment`.
"""

from __future__ import annotations

import gc
import importlib.util
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from llm_engineering.data.dataset import shift_window
from llm_engineering.model.transformer import Transformer
from llm_engineering.training.trainer import PRECISIONS
from llm_engineering.utils.config import ExperimentConfig, ModelConfig
from llm_engineering.utils.experiment import digest, environment, write_record  # noqa: F401  (compare.py calls them as harness.*)

ROOT = Path(__file__).resolve().parents[2]
LAUNCH_TIMEOUT_S = 1800     # a rank that never reaches the rendezvous fails the run, not hangs it


def course_train():
    """`scripts/train.py`, loaded by path: `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location("w06_course_train", ROOT / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def launch(world: int, argv: list[str], script=None) -> None:
    """Run `script` (default: compare.py) with `argv` on `world` CPU ranks; raise if one fails.

    The ranks meet at a fixed address on this machine, 127.0.0.1 and a free port. torchrun's
    `--standalone` rendezvous can hang on macOS while it looks up the IPv6 loopback. Each rank
    gets one thread, so N ranks do not fight over the cores.
    """
    script = script or Path(__file__).with_name("compare.py")
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    environment.setdefault("OMP_NUM_THREADS", "1")
    if sys.platform == "linux":
        environment.setdefault("GLOO_SOCKET_IFNAME", "lo")    # loopback: no network needed
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
                    f"--nproc-per-node={world}", "--master-addr=127.0.0.1",
                    f"--master-port={_free_port()}", str(script), *argv],
                   check=True, env=environment, timeout=LAUNCH_TIMEOUT_S)


def time_collective(fn, warmup: int, repeats: int, device) -> float:
    """The slowest rank's median seconds per call of `fn`, after `warmup` untimed calls."""
    cuda = device.type == "cuda"
    for _ in range(warmup):
        fn()
    seconds = []
    for _ in range(repeats):
        dist.barrier()
        if cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - started)
    median = torch.tensor([statistics.median(seconds)], dtype=torch.float64, device=device)
    dist.all_reduce(median, op=dist.ReduceOp.MAX)
    return median.item()


def collectives_sweep(sizes, device, warmup: int, repeats: int) -> list[dict]:
    """Time the three collectives on fp32 tensors of each size in bytes; check the identity."""
    world, rank = dist.get_world_size(), dist.get_rank()
    rows = []
    for nbytes in sizes:
        count = nbytes // 4
        if count % world:
            raise ValueError(f"{nbytes} bytes of fp32 do not split into {world} equal shards")
        full = torch.ones(count, device=device)
        shard = torch.empty(count // world, device=device)
        gathered = torch.empty(count, device=device)
        row = {
            "bytes": nbytes,
            "all_reduce_s": time_collective(lambda: dist.all_reduce(full), warmup, repeats, device),
            "reduce_scatter_s": time_collective(lambda: dist.reduce_scatter_single(shard, full), warmup, repeats, device),
            "all_gather_s": time_collective(lambda: dist.all_gather_single(gathered, shard), warmup, repeats, device),
        }
        x = torch.randn(count, generator=torch.Generator().manual_seed(rank)).to(device)
        reduced = x.clone()
        dist.all_reduce(reduced)
        dist.reduce_scatter_single(shard, x)
        dist.all_gather_single(gathered, shard)
        difference = (reduced - gathered).abs().max()
        dist.all_reduce(difference, op=dist.ReduceOp.MAX)
        row["identity_max_abs_diff"] = difference.item()
        rows.append(row)
    return rows


def parameter_count(config: ModelConfig) -> int:
    """Parameters of the course model at `config`, counted on the meta device (no memory)."""
    with torch.device("meta"):
        return sum(p.numel() for p in Transformer(config).parameters())


def local_bytes(tensor) -> int:
    """Bytes of `tensor` on this rank: a sharded (DTensor) tensor counts its local part, None 0."""
    if tensor is None:
        return 0
    local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    return local.numel() * local.element_size()


def optimizer_state_bytes(optimizer) -> int:
    """Bytes of optimizer state this rank holds: every tensor in `optimizer.state`."""
    return sum(local_bytes(value) for state in optimizer.state.values()
               for value in state.values() if torch.is_tensor(value))


def _allocated(device, baseline):
    return max(0, torch.cuda.memory_allocated(device) - baseline) if device.type == "cuda" else None


def state_probe(config: ExperimentConfig, device, steps: int) -> dict:
    """Train `config`'s model for `steps` steps on random tokens, under its strategy, by hand.

    Each step runs what `Trainer.train_step` runs: zero the gradients, forward and loss under
    the configured autocast, backward, the strategy's synchronization and clip, the optimizer
    step. Returns `held`, the bytes this rank holds after the first step, on any device: its
    local parameters, their gradients and the tensors in `optimizer.state`. On a GPU it also
    returns the memory allocated after setup, after the first backward (synchronized) and
    after the first step, and the peak, each counted above `baseline`, the memory already
    allocated when the probe began; and the median step time from the third step on.
    """
    cuda = device.type == "cuda"
    baseline = None
    if cuda:
        # A model from an earlier probe in this process may still be alive: DDP's gradient
        # hooks hold it in a reference cycle that gc cannot free. Count only what this probe adds.
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    torch.manual_seed(config.rng.seed)
    model, optimizer = course_train().wrap_for_strategy(Transformer(config.model).to(device), config, device)
    strategy = config.distributed.strategy
    precision = config.training.precision
    max_norm = math.inf if config.training.grad_clip is None else config.training.grad_clip
    rank = dist.get_rank() if dist.is_initialized() else 0
    generator = torch.Generator().manual_seed(config.rng.seed + rank)
    shape = (config.training.microbatch_size_per_rank, config.data.sequence_length + 1)
    memory = {"baseline": baseline, "after_setup": _allocated(device, baseline)}
    seconds = []
    for step in range(steps):
        raw = torch.randint(0, config.model.vocab_size, shape, generator=generator).to(device)
        if cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        inputs, labels = shift_window(raw)
        with torch.autocast(device.type, dtype=PRECISIONS[precision], enabled=precision != "fp32"):
            loss = F.cross_entropy(model(inputs).flatten(0, 1).float(), labels.flatten())
        loss.backward()
        if strategy == "ddp":
            model.finish_gradient_synchronization()
        if strategy == "zero1":
            optimizer.clip_grad_norm_(max_norm)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        if step == 0:
            memory["after_backward"] = _allocated(device, baseline)
        optimizer.step()
        if cuda:
            torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - started)
        if step == 0:
            memory["after_step"] = _allocated(device, baseline)
            held = {"parameters": sum(local_bytes(p) for p in model.parameters()),
                    "gradients": sum(local_bytes(p.grad) for p in model.parameters()),
                    "optimizer": optimizer_state_bytes(optimizer)}
    return {
        "strategy": strategy,
        "parameters": parameter_count(config.model),
        "held": held,
        "memory": {**memory, "peak": max(0, torch.cuda.max_memory_allocated(device) - baseline)} if cuda else None,
        "step_s": statistics.median(seconds[2:]) if cuda and steps > 2 else None,
    }
