"""Run a function on several gloo ranks, each in a fresh process, and collect what each returns.

`fn` must be defined at module level in an importable module (a test module is one), because
the spawned processes import it by name. It is called as `fn(rank, world, *args)` inside an
initialized process group. What it returns must be torch-saveable.
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _entry(rank, world, store, fn, args, out):
    if sys.platform == "linux":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")    # no network in the grader's sandbox
    torch.set_num_threads(1)
    # A rank that waits for a collective the others never call fails after a minute, not thirty.
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=60))
    try:
        torch.save(fn(rank, world, *args), Path(out) / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


def run_ranks(fn, world: int, *args) -> list:
    """Call `fn(rank, world, *args)` on `world` gloo ranks; return their results in rank order."""
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_entry, args=(world, str(Path(tmp) / "store"), fn, args, tmp), nprocs=world)
        return [torch.load(Path(tmp) / f"rank-{rank}.pt", weights_only=False) for rank in range(world)]
