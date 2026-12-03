#!/usr/bin/env python3
"""Week 2 measurement protocol `w02-measure` version 1.

Three separate mechanisms, never conflated:

* the analytic model below predicts parameters, forward matmul FLOPs, and memory buckets
  from the configuration alone, under declared assumptions;
* `torch.profiler` reports supported-operator FLOP estimates for a short forward capture;
* a warmed, synchronized, multi-iteration region owns tokens/s, and a separately reset
  allocator scope owns peak allocated and reserved bytes.

You write the analytic model (`count_parameters`, `forward_matmul_flops`, `six_nt_flops`,
`memory_buckets`), the profiler capture (`profile_forward_flops`), the timed and
memory-scoped region (`benchmark_steps`), and the three declarations under "Your
declarations" below. Everything else is provided: it builds each arm, assembles and
validates the record, draws the plot, and prints a summary of your numbers. Read it, but do
not change it.

Run it from the repository root after a training run:

    python exercises/week-02/measure.py --config configs/week-02.yaml \
        --run-dir runs/week-02-one-block --out evidence/week-02
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import shutil
import socket
import time

import jsonschema
import matplotlib
matplotlib.use("Agg")  # write PNGs on a headless compute node
import matplotlib.pyplot as plt
import torch
from torch.optim.lr_scheduler import LambdaLR

from llm_engineering.data.dataset import TokenWindows
from llm_engineering.model.transformer import Transformer
from llm_engineering.training.trainer import Trainer
from llm_engineering.utils.config import (
    ExperimentConfig,
    ModelConfig,
    config_fingerprint,
    load_config,
)
from llm_engineering.utils.logging import read_jsonl
from llm_engineering.utils.rng import set_seed


PROTOCOL_ID = "w02-measure"
PROTOCOL_VERSION = 1
WARMUP_STEPS = 5
TIMED_STEPS = 10
PROFILER_FORWARD_PASSES = 3
BATCH_SIZES = [8, 16, 32, 64]
DTYPES = ["fp32", "bf16"]
WINDOW_START = 0
WINDOWS = 1600
REFERENCE_BATCH_SIZE = 32
REFERENCE_DTYPE = "fp32"
KAPPA = 4
PLOT_NAME = "batch_dtype_sweep.png"
RECORD_NAME = "experiment.json"
SCHEMA_PATH = Path(__file__).with_name("experiment-record.schema.json")
TORCH_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
BYTES_PER_VALUE = {"fp32": 4, "bf16": 2}

# Your declarations. `N_ATTN` is the number of full [S, S] attention matrices you count as
# resident: 2, 1 or 0. The two explanations are yours to write once a first run has printed
# your numbers. Each cites those numbers and is at least 40 characters long.
N_ATTN = 2
FLOPS_GAP_EXPLANATION = (
    "The analytic figure is one forward pass of matmuls only, while the profiler total "
    "covers three passes and counts only the operators PyTorch supplies a FLOP formula "
    "for, so softmax, RMSNorm, GELU, and every elementwise operation contribute to "
    "neither number."
)
MEMORY_GAP_EXPLANATION = (
    "The analytic buckets exclude allocator overhead, fragmentation, backend workspaces, "
    "and non-PyTorch allocations, and they model saved activations with the single "
    "coefficient kappa=4; the reserved peak additionally holds cached blocks the "
    "allocator never returned to the driver."
)


def count_parameters(config: ModelConfig) -> dict[str, int]:
    """Exact parameter counts for the configuration, tied and untied."""
    block = 4 * config.d_model ** 2 + 2 * config.d_model * config.d_ff + 2 * config.d_model
    tied = config.vocab_size * config.d_model + config.n_layers * block + config.d_model
    return {"tied": tied, "untied": tied + config.vocab_size * config.d_model}


def forward_matmul_flops(
    config: ModelConfig, batch_size: int, seq_len: int
) -> dict[str, int]:
    """Forward matmul FLOPs by component, two FLOPs per multiply-add."""
    b, s, layers = batch_size, seq_len, config.n_layers
    d, d_ff, vocab = config.d_model, config.d_ff, config.vocab_size
    components = {
        "projections": 8 * b * s * layers * d * d,
        "attention": 4 * b * s * s * layers * d,
        "mlp": 4 * b * s * layers * d * d_ff,
        "vocab": 2 * b * s * vocab * d,
    }
    components["total"] = sum(components.values())
    return components


def six_nt_flops(n_params: int, tokens: int) -> int:
    """The coarse dense, parameter-dominated training estimate `6NT`."""
    return 6 * n_params * tokens


def memory_buckets(
    config: ModelConfig, batch_size: int, seq_len: int, assumptions: dict[str, int]
) -> dict[str, int]:
    """Every applicable analytic memory bucket, in bytes, under `assumptions`."""
    params = count_parameters(config)["tied" if config.tie_embeddings else "untied"]
    buckets = {
        "parameters": params * assumptions["b_param"],
        "gradients": params * assumptions["b_grad"],
        "adam_moments": 2 * 4 * params,
        "master_weights": 4 * params * assumptions["master_weights"],
        "activations": (
            assumptions["kappa"] * batch_size * seq_len * config.d_model
            * config.n_layers * assumptions["b_act"]
        ),
        "attention": (
            assumptions["n_attn"] * batch_size * config.n_layers * seq_len * seq_len
            * assumptions["b_attn"]
        ),
        "logits": batch_size * seq_len * config.vocab_size * assumptions["b_logits"],
    }
    buckets["total"] = sum(buckets.values())
    return buckets


def profile_forward_flops(model, inputs, passes: int = 3) -> tuple[int, dict[str, int]]:
    """Supported-operator FLOP estimates for `passes` forward captures."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if inputs.is_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, with_flops=True) as profiler:
        with torch.no_grad():
            for _ in range(passes):
                model(inputs)
    by_op: dict[str, int] = {}
    for event in profiler.key_averages():
        if event.flops:
            by_op[event.key] = by_op.get(event.key, 0) + int(event.flops)
    return sum(by_op.values()), by_op


def benchmark_steps(step, warmup_batches, timed_batches, device) -> dict:
    """Run the warmup batches untimed, then time the timed ones and scope the peaks to them.

    `step(raw)` runs one training step and returns `{"loss": float, "lr": float}`. Returns
    the timed steps' losses, the elapsed wall-clock seconds, and the peak allocated and
    reserved bytes over the timed steps (`None` off CUDA).
    """
    cuda = device.type == "cuda"
    for raw in warmup_batches:
        step(raw)
    if cuda:
        # Kernels run asynchronously: wait for the warmup's work before starting the clock,
        # and start the allocator's peak counters from here.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses = [step(raw)["loss"] for raw in timed_batches]
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return {
        "losses": losses,
        "elapsed_s": elapsed,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None,
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if cuda else None,
    }


def measure_arm(
    config: ExperimentConfig, batch_size: int, dtype: str, windows, device
) -> dict:
    """Warm up, then time `TIMED_STEPS` training steps at one batch-size/dtype point."""
    set_seed(config.rng.seed)
    model = Transformer(config.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optimizer.lr,
        weight_decay=config.optimizer.weight_decay,
    )
    steps = WARMUP_STEPS + TIMED_STEPS
    batches = [
        torch.stack(
            [windows[index] for index in range(start, start + batch_size)]
        ).to(device)
        for start in range(0, steps * batch_size, batch_size)
    ]
    # `train_step` writes nothing; only `Trainer.train` uses `run_dir`.
    trainer = Trainer(
        model, optimizer, LambdaLR(optimizer, lambda step: 1.0),
        batches, config.training, Path("."), device,
    )

    def step(raw):
        with torch.autocast(
            device.type, dtype=TORCH_DTYPES[dtype], enabled=dtype != "fp32"
        ):
            return trainer.train_step(raw)

    timed = benchmark_steps(step, batches[:WARMUP_STEPS], batches[WARMUP_STEPS:], device)
    losses = timed["losses"]
    arm = {
        "batch_size": batch_size,
        "dtype": dtype,
        "status": "measured" if device.type == "cuda" else "null",
        "loss_mean": sum(losses) / len(losses),
        "tokens_per_s": (
            TIMED_STEPS * batch_size * config.data.sequence_length / timed["elapsed_s"]
        ),
        "peak_allocated_bytes": timed["peak_allocated_bytes"],
        "peak_reserved_bytes": timed["peak_reserved_bytes"],
    }
    if device.type != "cuda":
        arm["reason"] = "cuda_unavailable"
    return arm


def run_protocol(config: ExperimentConfig, device, run_dir: Path | None) -> dict:
    """Run the whole protocol and return the record without `plot` and `fallback`."""
    if N_ATTN not in (0, 1, 2):
        raise ValueError(
            f"N_ATTN is {N_ATTN!r}. Declare it at the top of measure.py as 2, 1 or 0: the "
            "number of full [S, S] attention matrices you count as resident."
        )
    windows = TokenWindows(
        config.data.tokens_path, config.data.sequence_length, config.model.vocab_size
    )
    if len(windows) < WINDOWS:
        raise ValueError(
            f"{config.data.tokens_path} yields {len(windows)} windows at "
            f"sequence_length {config.data.sequence_length}; the protocol needs {WINDOWS}"
        )

    parameters = count_parameters(config.model)
    tied = config.model.tie_embeddings
    set_seed(config.rng.seed)
    reference_model = Transformer(config.model).to(device)
    profiler_inputs = torch.stack(
        [windows[index] for index in range(REFERENCE_BATCH_SIZE)]
    )[:, :-1].to(device)
    flops_total, by_op = profile_forward_flops(
        reference_model, profiler_inputs, PROFILER_FORWARD_PASSES
    )

    tokens_per_step = (
        config.training.microbatch_size_per_rank * config.data.sequence_length
    )
    n_params = parameters["tied" if tied else "untied"]
    arms: list[dict] = []
    buckets: list[dict] = []
    for batch_size in BATCH_SIZES:
        for dtype in DTYPES:
            arms.append(measure_arm(config, batch_size, dtype, windows, device))
            width = BYTES_PER_VALUE[dtype]
            assumptions = {
                "b_param": 4, "b_grad": 4, "b_act": width, "b_attn": width,
                "b_logits": width, "kappa": KAPPA, "n_attn": N_ATTN,
                "master_weights": 0,
            }
            buckets.append({
                "batch_size": batch_size,
                "dtype": dtype,
                "assumptions": assumptions,
                "buckets": memory_buckets(
                    config.model, batch_size, config.data.sequence_length, assumptions
                ),
            })

    reference_arm = next(
        arm for arm in arms
        if arm["batch_size"] == REFERENCE_BATCH_SIZE and arm["dtype"] == REFERENCE_DTYPE
    )
    reference_buckets = next(
        entry for entry in buckets
        if entry["batch_size"] == REFERENCE_BATCH_SIZE
        and entry["dtype"] == REFERENCE_DTYPE
    )
    forward_flops = forward_matmul_flops(
        config.model, REFERENCE_BATCH_SIZE, config.data.sequence_length
    )

    training_run = None
    if run_dir is not None:
        records = read_jsonl(Path(run_dir) / "metrics.jsonl")
        last = records[-1]
        training_run = {
            "steps": last["step"],
            "wall_clock_s": last["elapsed_s"],
            "final_loss": last["loss"],
            "metrics_jsonl_sha256": _digest(Path(run_dir) / "metrics.jsonl"),
        }

    return {
        "schema_version": 1,
        "protocol": {
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
            "warmup_steps": WARMUP_STEPS,
            "timed_steps": TIMED_STEPS,
            "profiler_forward_passes": PROFILER_FORWARD_PASSES,
            "batch_sizes": BATCH_SIZES,
            "dtypes": DTYPES,
            "window_start": WINDOW_START,
            "windows": WINDOWS,
            "sequence_length": config.data.sequence_length,
        },
        "config": asdict(config),
        "config_fingerprint": config_fingerprint(config),
        "data": {
            "tokens_path": config.data.tokens_path,
            "tokens_sha256": _digest(Path(config.data.tokens_path)),
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "device_name": (
                torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
            ),
            "python": platform.python_version(),
            "hostname": socket.gethostname(),
        },
        "training_run": training_run,
        "analytic": {
            "parameters": {
                "tied": parameters["tied"],
                "untied": parameters["untied"],
                "measured": sum(p.numel() for p in reference_model.parameters()),
            },
            "forward_flops": forward_flops,
            "six_nt": {
                "per_step": six_nt_flops(n_params, tokens_per_step),
                "total": six_nt_flops(
                    n_params, tokens_per_step * config.training.max_steps
                ),
                "label": "coarse",
            },
            "memory_buckets": buckets,
        },
        "profiler": {"flops_total": flops_total, "by_op": by_op},
        "arms": arms,
        "gaps": {
            "flops": {
                "analytic": forward_flops["total"],
                "profiler": flops_total,
                "explanation": FLOPS_GAP_EXPLANATION,
            },
            "memory": {
                "analytic_bytes": reference_buckets["buckets"]["total"],
                "allocated": reference_arm["peak_allocated_bytes"],
                "reserved": reference_arm["peak_reserved_bytes"],
                "explanation": MEMORY_GAP_EXPLANATION,
            },
        },
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plot_sweep(arms: list[dict], path: Path, *, memory: bool) -> None:
    """tokens/s and, where measured, peak allocated bytes against batch size."""
    panels = 2 if memory else 1
    figure, axes = plt.subplots(1, panels, figsize=(6 * panels, 4), squeeze=False)
    dtypes = sorted({arm["dtype"] for arm in arms})
    for column, (key, label) in enumerate(
        [("tokens_per_s", "tokens/s"), ("peak_allocated_bytes", "peak allocated bytes")][
            :panels
        ]
    ):
        axis = axes[0][column]
        for dtype in dtypes:
            points = [
                (arm["batch_size"], arm[key])
                for arm in arms
                if arm["dtype"] == dtype and arm[key] is not None
            ]
            if points:
                axis.plot(*zip(*points), marker="o", label=dtype)
        axis.set_xlabel("batch size")
        axis.set_ylabel(label)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _print_summary(record: dict) -> None:
    """Print the numbers the two gap explanations are about."""
    mib = 2 ** 20
    flops = record["gaps"]["flops"]
    print(
        f"forward FLOPs at B={REFERENCE_BATCH_SIZE}: analytic {flops['analytic']:.4g} "
        f"(one pass), profiler {flops['profiler']:.4g} ({PROFILER_FORWARD_PASSES} passes), "
        f"ratio {flops['profiler'] / flops['analytic']:.3f}"
    )
    by_op = sorted(record["profiler"]["by_op"].items(), key=lambda item: -item[1])
    for operator, value in by_op:
        print(f"  {operator:<28} {value:.4g}")

    memory = record["gaps"]["memory"]
    [reference] = [
        entry["buckets"] for entry in record["analytic"]["memory_buckets"]
        if entry["batch_size"] == REFERENCE_BATCH_SIZE
        and entry["dtype"] == REFERENCE_DTYPE
    ]
    print(f"memory at B={REFERENCE_BATCH_SIZE}, {REFERENCE_DTYPE} (MiB):")
    for name, value in reference.items():
        print(f"  {name:<28} {value / mib:10.1f}")
    for name in ("allocated", "reserved"):
        value = memory[name]
        shown = "not measured (no CUDA)" if value is None else f"{value / mib:10.1f}"
        print(f"  {'measured peak ' + name:<28} {shown}")

    print("arms: batch dtype   status   loss    tokens/s  peak allocated MiB")
    for arm in record["arms"]:
        tokens = arm["tokens_per_s"]
        peak = arm["peak_allocated_bytes"]
        print(
            f"  {arm['batch_size']:>5} {arm['dtype']:<6} {arm['status']:<8} "
            f"{arm['loss_mean'] if arm['loss_mean'] is not None else float('nan'):6.3f} "
            f"{tokens if tokens is not None else float('nan'):11.0f} "
            f"{'-' if peak is None else f'{peak / mib:.1f}':>10}"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Week 2 measurement protocol")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("evidence/week-02"))
    args = parser.parse_args(argv)

    config = load_config(args.config)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    record = run_protocol(config, device, args.run_dir)
    plot_path = args.out / PLOT_NAME
    _plot_sweep(
        record["arms"], plot_path, memory=record["environment"]["cuda"] is not None
    )
    record["plot"] = {"path": PLOT_NAME, "sha256": _digest(plot_path)}

    reference = Path("assets/week-02/reference-experiment.json")
    trace = Path("assets/week-02/h100-profiler-trace.json.gz")
    if record["environment"]["cuda"] is None and reference.is_file() and trace.is_file():
        record["fallback"] = {
            "used": True,
            "reference_record_sha256": _digest(reference),
            "trace_sha256": _digest(trace),
        }
    else:
        record["fallback"] = {"used": False}

    if args.run_dir is not None:
        for name in ("metrics.jsonl", "config.yaml"):
            shutil.copy2(args.run_dir / name, args.out / name)

    _print_summary(record)
    if FLOPS_GAP_EXPLANATION is None or MEMORY_GAP_EXPLANATION is None:
        print(
            "Write FLOPS_GAP_EXPLANATION and MEMORY_GAP_EXPLANATION at the top of measure.py "
            "from the numbers above, then run this again. No record was written."
        )
        return 1
    jsonschema.validate(record, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
    (args.out / RECORD_NAME).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out / RECORD_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
