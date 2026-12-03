#!/usr/bin/env python3
r"""Train the course model: config in, one run directory out.

Run from the repository root, because config paths and `data.tokens_path` are relative:

    python scripts/train.py --config configs/debug.yaml
    python scripts/train.py --config configs/week-05.yaml
    python scripts/train.py --config <leg.yaml> --resume runs/week-05/baseline/checkpoint-step-9240.pt
    torchrun --nnodes 1 --nproc-per-node 4 --master-addr 127.0.0.1 --master-port 29500 \
        scripts/train.py --config <config with distributed.strategy>

Writes `<run-dir>/{config.yaml, metrics.jsonl, checkpoint.pt, loss.png}` and prints the configuration
fingerprint that identifies the run. `--resume` continues from a checkpoint: the weights,
the optimizer's moments, the step, and the position in the shuffled data, under the resuming
config's own optimizer settings and schedule. That is how a decay leg branches off a stable run.
`--wandb PROJECT` also copies the finished run's config, metrics and loss plot to Weights &
Biases. The run directory stays the record.

Under torchrun each process is one rank: it trains on its rows of the global batch with the
config's `distributed.strategy`, and rank 0 writes the run directory.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write PNGs on a headless compute node

import torch

# The course image enables TF32 for every fp32 matmul through this variable, which PyTorch
# reads once, at the first matmul. Week 5 compares fp32 against bf16, so fp32 has to mean
# fp32: the variable is set before any matmul runs, and both switches are turned off.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.utils.data import DataLoader

from llm_engineering.data.dataset import TokenWindows
from llm_engineering.model.transformer import Transformer
from llm_engineering.training.distributed import DistributedDataParallel, ZeroRedundancyAdamW
from llm_engineering.training.optimizers import build_optimizer, build_scheduler
from llm_engineering.training.trainer import Trainer
from llm_engineering.utils.checkpoint import load_checkpoint, save_checkpoint
from llm_engineering.utils.config import (
    ExperimentConfig,
    config_fingerprint,
    load_config,
    save_config,
)
from llm_engineering.utils.logging import read_jsonl
from llm_engineering.utils.plotting import plot_loss_curve
from llm_engineering.utils.rng import set_seed


def build_loader(windows, config: ExperimentConfig, samples_seen: int = 0, start_step: int = 0,
                 world_size: int = 1) -> DataLoader:
    """The training loader, positioned `samples_seen` windows into its shuffled order.

    A fresh run (`samples_seen == 0`) shuffles with a generator seeded from `rng.seed`. A
    resumed run rebuilds that same permutation and starts it where its parent stopped, so a
    decay leg reads windows no earlier step read, and no batch is loaded to get there.
    Under N ranks it yields global batches of N times the per-rank batch, in the one-process
    order, and each rank trains on its own rows.
    """
    batch = config.training.microbatch_size_per_rank * world_size
    generator = torch.Generator().manual_seed(config.rng.seed)
    if samples_seen == 0:
        return DataLoader(windows, batch_size=batch, shuffle=True, generator=generator,
                          drop_last=True, num_workers=config.data.num_workers)
    if config.training.max_steps <= start_step:
        raise ValueError(
            f"resuming at step {start_step} with training.max_steps {config.training.max_steps} "
            f"leaves nothing to train: set training.max_steps past {start_step}"
        )
    needed = samples_seen + (config.training.max_steps - start_step) * batch
    if needed > len(windows):
        raise ValueError(
            f"resuming at window {samples_seen} for {config.training.max_steps - start_step} "
            f"steps of {batch} needs {needed} windows, and one epoch holds {len(windows)}"
        )
    # The shuffling loader draws one seed from its generator before its sampler draws the
    # permutation (torch 2.13). Replaying both draws reproduces its order exactly.
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    order = torch.randperm(len(windows), generator=generator)[samples_seen:].tolist()
    return DataLoader(windows, batch_size=batch, sampler=order, drop_last=True,
                      num_workers=config.data.num_workers)


def restore_optimizer_state(optimizer: torch.optim.Optimizer, saved: dict) -> None:
    """Load a checkpoint's optimizer state under this optimizer's own hyperparameters.

    A branch is a different config: its learning rate, betas and decay come from the config it
    was built from, not from the run it branches off. `load_state_dict` restores the saved
    hyperparameters along with the moments, so the saved groups are swapped for these first.
    """
    optimizer.load_state_dict(
        {"state": saved["state"], "param_groups": optimizer.state_dict()["param_groups"]}
    )


def mirror_to_wandb(run_dir: Path, config, fingerprint: str, project: str) -> None:
    """Log a finished run's config, metrics and loss plot as one Weights & Biases run."""
    import wandb  # optional: `pip install wandb`, then `wandb login` once

    run = wandb.init(
        project=project,
        name=config.run_name,
        config={**asdict(config), "config_fingerprint": fingerprint},
        dir=run_dir,
    )
    for record in read_jsonl(run_dir / "metrics.jsonl"):
        run.log({key: value for key, value in record.items() if key != "step"},
                step=record["step"])
    run.log({"loss_curve": wandb.Image(str(run_dir / "loss.png"))})
    run.finish()


def init_from_torchrun(backend: str | None = None) -> torch.device:
    """Join the process group torchrun describes; return this rank's device.

    torchrun starts one process per rank and sets RANK, WORLD_SIZE, LOCAL_RANK and the
    rendezvous address. A rank takes GPU LOCAL_RANK with NCCL when there is a GPU, and the CPU
    with gloo otherwise.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend or ("nccl" if device.type == "cuda" else "gloo"))
    return device


def wrap_for_strategy(model, config: ExperimentConfig, device):
    """The model to train and its optimizer, under `config.distributed.strategy`."""
    strategy = config.distributed.strategy
    if strategy == "ddp":
        model = DistributedDataParallel(model, config.distributed.bucket_size)
        return model, build_optimizer(model.module, config.optimizer)
    if strategy == "zero1":
        o = config.optimizer
        return model, ZeroRedundancyAdamW(model.parameters(), lr=o.lr, betas=o.betas, eps=o.eps,
                                          weight_decay=o.weight_decay)
    if strategy == "fsdp2":
        # An explicit mesh: without one, FSDP2 probes the default device, which fails on macOS.
        mesh = init_device_mesh(torch.device(device).type, (dist.get_world_size(),))
        for block in model.blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
    return model, build_optimizer(model, config.optimizer)


def run_training(config: ExperimentConfig, run_dir, device, resume=None) -> Path:
    """Build and train one run, write its checkpoint, and return its directory."""
    run_dir = Path(run_dir)
    device = torch.device(device)
    strategy = config.distributed.strategy
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    if strategy != "none" and not distributed:
        raise ValueError(
            f"distributed.strategy {strategy!r} needs a process group, and one process makes "
            f"none: launch the run with torchrun on two or more processes (--nproc-per-node 2 "
            f"or more), or set distributed.strategy to 'none'"
        )
    if strategy == "none" and world > 1:
        raise ValueError(
            f"{world} ranks are running with distributed.strategy 'none', so each would train "
            f"on its own rows alone: set distributed.strategy"
        )
    if resume is not None and strategy != "none":
        raise ValueError(
            f"--resume needs distributed.strategy 'none': a {strategy!r} checkpoint holds the "
            f"weights only, without the optimizer state a resumed run continues from"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.rng.seed, config.rng.deterministic)
    fingerprint = config_fingerprint(config)
    if rank == 0:
        save_config(config, run_dir / "config.yaml")
        print(f"config fingerprint: {fingerprint}")

    windows = TokenWindows(
        config.data.tokens_path, config.data.sequence_length, config.model.vocab_size
    )
    model = Transformer(config.model).to(device)
    step = samples_seen = 0
    if resume is not None:
        checkpoint = load_checkpoint(resume, device)
        step, samples_seen = checkpoint["step"], checkpoint["samples_seen"]
        model.load_state_dict(checkpoint["model"])
    model, optimizer = wrap_for_strategy(model, config, device)
    if resume is not None:
        restore_optimizer_state(optimizer, checkpoint["optimizer"])
    loader = build_loader(windows, config, samples_seen, step, world_size=world)
    lr_scheduler = build_scheduler(
        optimizer, config.schedule, config.training.max_steps, start_step=step
    )

    trainer = Trainer(
        model, optimizer, lr_scheduler, loader, config.training, run_dir, device, strategy
    )
    trainer.step, trainer.samples_seen = step, samples_seen
    trainer.train()
    state = trainer.checkpoint_state()     # every rank: FSDP2 gathers its shards here
    if rank == 0:
        save_checkpoint(
            {**state, "lr_scheduler": lr_scheduler.state_dict(), "config_fingerprint": fingerprint},
            run_dir / "checkpoint.pt",
        )
        records = [record for record in read_jsonl(run_dir / "metrics.jsonl") if not record["skipped"]]
        figure = plot_loss_curve(
            [record["step"] for record in records],
            [record["loss"] for record in records],
            title=config.run_name,
        )
        figure.savefig(run_dir / "loss.png")
    return run_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train the course model")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--resume", type=Path, default=None,
                        help="a checkpoint to continue from, under this config")
    parser.add_argument(
        "--wandb", metavar="PROJECT", default=None,
        help="after training, copy the run to this Weights & Biases project",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    device = args.device
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        device = init_from_torchrun(config.distributed.backend)
    try:
        run_dir = run_training(config, args.run_dir or Path("runs") / config.run_name, device, args.resume)
        if args.wandb and (not distributed or dist.get_rank() == 0):
            mirror_to_wandb(run_dir, config, config_fingerprint(config), args.wandb)
    finally:
        if distributed:
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
