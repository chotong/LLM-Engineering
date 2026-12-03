r"""Week 6's measurements: the collectives, the parity of the strategies, the state each rank keeps.

Two commands run it. On your laptop, on CPU:

    python exercises/week-06/compare.py

If a cluster node with N GPUs is available, the driver runs there under NCCL, one worker per GPU:

    scripts/run.sh job --gres=gpu:N --time=00:30:00 -- torchrun --nnodes 1 --nproc-per-node N \
        --master-addr 127.0.0.1 --master-port $((29500 + RANDOM % 1000)) \
        exercises/week-06/compare.py --worker --runs-dir runs/week-06-gpu

The CPU run starts its ranks itself under torchrun with gloo, once for 2 ranks and once for 4
(`--worlds`). Each world:

- times all-reduce, reduce-scatter and all-gather from 4 KiB to 64 MiB, and checks that an
  all-reduce equals a reduce-scatter followed by an all-gather on the same input
- trains `configs/week-06-debug.yaml` for 30 steps under each parity arm: DDP with one bucket,
  DDP with small buckets, ZeRO-1 and FSDP2, against one process that trains the same global
  batch alone
- builds the model under each strategy, takes one step and counts the bytes each rank holds:
  its parameters, their gradients and its optimizer state

A GPU run times the collectives up to 1 GiB (not on one GPU), and probes the memory of
`configs/week-06.yaml` under each strategy: the memory allocated after setup, after the first
backward and after the first step, the peak, and the step time. It writes one summary,
`gpu-world-N.json`. If summaries of GPU runs on 1, 2 and 4 GPUs are in
`assets/week-06/staff-runs/`, the record and the plots put them beside your CPU runs. Without
them, the record holds your CPU runs alone.

Each world writes its summary into `--runs-dir`. The record is written only once the three
conclusions below are filled in. Until then a run measures and stops. `--collect` measures
nothing: it rebuilds the record and the plots from the summaries a run left in `--runs-dir`.

Yours to write: `bus_bandwidth`, `predicted_state_bytes` and the three conclusions below. The
rest is course code: run it, read it, leave it as it is.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")  # write PNGs on a headless compute node
import torch.distributed as dist

from llm_engineering.utils.checkpoint import load_checkpoint
from llm_engineering.utils.config import load_config, save_config
from llm_engineering.utils.logging import read_jsonl
from llm_engineering.utils.plotting import plot_collectives, plot_memory, plot_parity


def _load(name: str, path: Path):
    """The module at `path`, registered as `name`. A bare `import harness` could find Week 5's."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


harness = _load("w06_harness", Path(__file__).with_name("harness.py"))

SCHEMA_PATH = Path(__file__).with_name("experiment-record.schema.json")
RECORD_NAME = "experiment.json"
PLOT_NAMES = {"collectives": "collectives.png", "parity": "parity.png", "memory": "memory.png"}
STAFF_RUNS = Path("assets/week-06/staff-runs")
WORLDS = (2, 4)                                         # CPU ranks of the pair's runs
STAFF_WORLDS = (1, 2, 4)                                # GPUs of the staff runs
CPU_SIZES = tuple(4 ** k * 1024 for k in range(1, 9))   # 4 KiB to 64 MiB
GPU_SIZES = tuple(4 ** k * 1024 for k in range(1, 11))  # 4 KiB to 1 GiB
TIMING_WARMUP, TIMING_REPEATS = 3, 10
PARITY_STEPS = 30
SMALL_BUCKET = 256 * 1024          # bytes: the debug model's gradients fill several buckets
GPU_BUCKET = 25 * 1024 * 1024      # bytes: PyTorch DDP's default bucket size
PROBE_STEPS = 10
STRATEGIES = ("ddp", "zero1", "fsdp2")
PARITY_ARMS = {"ddp-one-bucket": ("ddp", None), "ddp-small-buckets": ("ddp", SMALL_BUCKET),
               "zero1": ("zero1", None), "fsdp2": ("fsdp2", None)}

# The record is written only once these three are filled in, each with your answer to its
# question in the README, drawn from your own numbers and plots.
PLACEHOLDERS = ("COLLECTIVES", "MEMORY", "COMMUNICATION_BUDGET")
# Where each of your gloo curves leaves its latency floor, and how reduce-scatter plus
# all-gather compares with one all-reduce of the same tensor at small and at large sizes.
COLLECTIVES = (
    "At 4 gloo ranks every curve is flat up to 64 KiB: all-reduce ~0.55-0.58 ms, reduce-scatter "
    "~0.55-0.63 ms, all-gather ~0.32-0.37 ms, so latency sets the time. All three start to rise "
    "between 64 KiB and 256 KiB (0.71 / 0.77 / 0.47 ms at 256 KiB) and grow roughly linearly from "
    "1 MiB on (at 2 ranks the same knee, floors ~0.29 / 0.27 / 0.20 ms). The identity holds "
    "exactly (max diff 0.0 at every size). Reduce-scatter + all-gather is slower than one "
    "all-reduce at every size. For small tensors it is ~1.6x slower (4 KiB, 4 ranks: 0.87 vs "
    "0.55 ms) because it pays two latency floors instead of one. For large tensors the ring "
    "model says the pair moves the same 2S(N-1)/N bytes, so it should cost about the same, but "
    "on gloo it is ~2x slower (64 MiB, 4 ranks: 116 vs 59 ms; bus bandwidth 0.87 vs 1.71 GB/s): "
    "gloo's CPU reduce-scatter is not a bandwidth-optimal ring (alone it takes 74 ms, longer than "
    "the whole all-reduce), and the two calls synchronize and copy separately. The equal-bytes "
    "argument is a volume model; the time depends on the library's implementation."
)
# Which parts each strategy shards, and whether the bytes each rank holds match
# predicted_state_bytes. Then whether a 7B model's per-GPU training state fits on four 80 GB
# GPUs under each strategy.
MEMORY = (
    "DDP shards nothing: every rank holds full parameters, gradients and optimizer state "
    "(4 ranks, rank 0: 2.43 + 2.43 + 4.85 MB, the same as one process). ZeRO-1 shards only the "
    "optimizer state (2.43 + 2.43 + 1.21 MB at 4 ranks, 2.43 at 2 ranks): the fp32 parameters "
    "are the master weights that forward reads on every rank, and the full gradients stay too. "
    "FSDP2 shards all three (0.61 + 0.61 + 1.21 MB at 4 ranks). The held bytes match "
    "predicted_state_bytes to the printed precision at both 2 and 4 ranks; the only possible "
    "difference is the padding to a multiple of N, a few elements out of ~0.6M parameters. "
    "7B on four 80 GB GPUs with this trainer's 4 + 4 + 8 B per parameter: DDP holds "
    "16 B x 7e9 = 112 GB per GPU, which does not fit. ZeRO-1 holds (4 + 4 + 8/4) B x 7e9 = "
    "70 GB, which fits but leaves only ~10 GB for activations and buffers. FSDP2 holds "
    "16/4 B x 7e9 = 28 GB, which fits with ample room."
)
# One DDP gradient all-reduce of the 0.58B model on four H100s as one bucket, from the ring
# formula, against one step's compute time at a given MFU of 40%: is DDP communication-bound?
COMMUNICATION_BUDGET = (
    "Communication: P = 0.58e9, s = 4 B x P = 2.32 GB (fp32 gradients), N = 4, beta = 450 GB/s, "
    "alpha = 0.55 ms (the flat part of my 4-rank gloo all-reduce curve). "
    "t = alpha + 2s(N-1)/(N beta) = 0.55 ms + 3.48 GB / 450 GB/s = 0.55 + 7.73 ms = ~8.3 ms. "
    "The gloo alpha is only a stand-in: it is CPU processes talking over TCP loopback with "
    "Python and kernel overhead per call, while NCCL over NVLink starts a collective in "
    "microseconds, so the real alpha is far smaller and t is ~7.7 ms, set by bandwidth. "
    "Compute: T = 4 x 1024 = 4096 tokens per GPU, 6 x 0.58e9 x 4096 = 1.43e13 FLOP, at "
    "0.4 x 989.5 TFLOP/s = 396 TFLOP/s that is ~36 ms. The all-reduce is ~23% of the compute "
    "time, so DDP is not communication-bound for this model on four H100s: even exposed it adds "
    "under a quarter, and with buckets most of it hides behind the ~24 ms backward pass. It "
    "would become communication-bound over a ~9x slower inter-node link (~70 ms at 50 GB/s) "
    "or with a much smaller per-GPU batch."
)


def bus_bandwidth(collective: str, nbytes: int, seconds: float, world: int) -> float:
    """Bus bandwidth in bytes per second: the bytes each rank's link carried, per second.

    `nbytes` is the whole tensor: the all-reduce's input, the reduce-scatter's input, the
    all-gather's output. The algorithmic rate `nbytes / seconds` is scaled by the bytes a ring
    moves per rank as a share of `nbytes`: 2(N-1)/N for all-reduce, (N-1)/N for reduce-scatter
    and for all-gather.
    """
    n = world
    if collective == "all_reduce":
        bytes_per_rank = 2 * nbytes * (n - 1) / n     # 2S(N−1)/N
    else:
        bytes_per_rank = nbytes * (n - 1) / n         # S(N−1)/N
    return bytes_per_rank / seconds


def predicted_state_bytes(strategy: str, n_params: int, world: int) -> dict:
    """Per-rank bytes of parameters, gradients and optimizer state under the course trainer.

    The trainer keeps fp32 parameters, fp32 gradients and AdamW's two fp32 moments: 4, 4 and 8
    bytes per parameter. One device and DDP keep all three whole on every rank. ZeRO-1 divides
    the optimizer state over the `world` ranks. FSDP2 divides all three. Padding is ignored, so
    a share may be fractional.
    """
    parameters = 4 * n_params                         # 4 B · P
    gradients = 4 * n_params                          # 4 B · P
    optimizer = 8 * n_params                          # (4 B + 4 B) · P  for m, v
    if strategy == "zero1":
        optimizer = optimizer / world                 # 8P / N
    if strategy == "fsdp2":
        parameters = parameters / world              # 4P / N
        gradients = gradients / world                # 4P / N
        optimizer = optimizer / world                # 8P / N
    return {"parameters": parameters, "gradients": gradients, "optimizer": optimizer}


def _unfilled() -> list[str]:
    """The conclusions still to write: None, or a string with nothing but whitespace."""
    return [name for name in PLACEHOLDERS if not (globals()[name] or "").strip()]


def _sizes(sizes, max_bytes):
    return [size for size in sizes if max_bytes is None or size <= max_bytes]


def _losses(run_dir: Path) -> dict:
    records = [record for record in read_jsonl(run_dir / "metrics.jsonl") if not record["skipped"]]
    return {"step": [record["step"] for record in records], "loss": [record["loss"] for record in records]}


def _max_abs_difference(run_dir: Path, reference_dir: Path) -> float:
    """The largest absolute difference between two runs' final weights."""
    weights = load_checkpoint(run_dir / "checkpoint.pt")["model"]
    reference = load_checkpoint(reference_dir / "checkpoint.pt")["model"]
    return max((weights[name] - reference[name]).abs().max().item() for name in reference)


def _cpu_measurements(args, train, device, world: int) -> dict:
    """The sweep, the parity arms and the state probe on CPU ranks under gloo."""
    rank = dist.get_rank()
    base = load_config(args.config)
    base.training.max_steps = args.parity_steps
    world_dir = args.runs_dir / f"cpu-world-{world}"
    summary = {"collectives": harness.collectives_sweep(_sizes(CPU_SIZES, args.max_bytes), device,
                                                        TIMING_WARMUP, TIMING_REPEATS)}
    parity = {"reference": _losses(world_dir / "reference")} if rank == 0 else None
    for name, (strategy, bucket_size) in PARITY_ARMS.items():
        config = deepcopy(base)
        config.run_name = f"cpu-world-{world}-{name}"
        config.distributed.strategy, config.distributed.bucket_size = strategy, bucket_size
        train.run_training(config, world_dir / name, device)
        dist.barrier()
        if rank == 0:
            parity[name] = {**_losses(world_dir / name),
                            "max_abs_param_diff": _max_abs_difference(world_dir / name, world_dir / "reference")}
    summary["parity"] = parity
    summary["probe"] = []
    for strategy in STRATEGIES:
        config = deepcopy(base)
        config.distributed.strategy = strategy
        summary["probe"] += _gathered({**harness.state_probe(config, device, 1), "rank": rank}, world)
    return summary


def _gpu_measurements(args, device, world: int) -> dict:
    """The sweep (on more than one GPU), the memory probe and the topology under NCCL."""
    rank = dist.get_rank()
    rows = []
    if world > 1:
        rows = harness.collectives_sweep(_sizes(GPU_SIZES, args.max_bytes), device, TIMING_WARMUP, TIMING_REPEATS)
    probes = []
    for strategy in ("none",) if world == 1 else STRATEGIES:
        config = load_config(args.gpu_config)
        config.distributed.strategy = strategy
        config.distributed.bucket_size = GPU_BUCKET if strategy == "ddp" else None
        probes += _gathered({**harness.state_probe(config, device, PROBE_STEPS), "rank": rank}, world)
    topology = None
    if rank == 0:
        try:
            topology = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True,
                                      check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pass
    return {"collectives": rows, "probe": probes, "topology": topology}


def _gathered(result: dict, world: int) -> list[dict]:
    """Every rank's `result`, in rank order."""
    results = [None] * world
    dist.all_gather_object(results, result)
    return results


def worker(args) -> None:
    """One rank under torchrun: measure, and on rank 0 write `<runs>/{cpu|gpu}-world-N.json`."""
    train = harness.course_train()
    device = train.init_from_torchrun()
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if device.type == "cuda":
            kind, summary = "gpu", _gpu_measurements(args, device, world)
        else:
            reference = args.runs_dir / f"cpu-world-{world}" / "reference" / "metrics.jsonl"
            if not reference.is_file():
                raise SystemExit(f"{reference} does not exist. --worker alone is the GPU run, and no GPU is "
                                 f"visible: on CPU, run python exercises/week-06/compare.py, which trains "
                                 f"the one-process reference first")
            kind, summary = "cpu", _cpu_measurements(args, train, device, world)
        if rank == 0:
            args.runs_dir.mkdir(parents=True, exist_ok=True)
            summary = {"environment": harness.environment(device), "world": world, **summary}
            path = args.runs_dir / f"{kind}-world-{world}.json"
            path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    finally:
        dist.destroy_process_group()


def measure(args) -> None:
    """For each world: the one-process reference here, then the ranks under torchrun."""
    train = harness.course_train()
    config = load_config(args.config)
    config.training.max_steps = args.parity_steps
    for world in args.worlds:
        # The trainer appends to metrics.jsonl, so a rerun starts from an empty directory.
        shutil.rmtree(args.runs_dir / f"cpu-world-{world}", ignore_errors=True)
        reference = deepcopy(config)
        reference.run_name = f"cpu-world-{world}-reference"
        reference.training.microbatch_size_per_rank *= world     # the global batch of N ranks
        train.run_training(reference, args.runs_dir / f"cpu-world-{world}" / "reference", "cpu")
        argv = ["--worker", "--config", str(args.config), "--runs-dir", str(args.runs_dir),
                "--parity-steps", str(args.parity_steps)]
        if args.max_bytes is not None:
            argv += ["--max-bytes", str(args.max_bytes)]
        harness.launch(world, argv)


def _read(directory: Path, kind: str, worlds, missing: str) -> dict:
    """The `{kind}-world-N.json` summaries in `directory`, with the two formulas applied."""
    summaries = {}
    for world in worlds:
        path = directory / f"{kind}-world-{world}.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist: {missing}")
        summaries[path.stem] = _with_formulas(json.loads(path.read_text(encoding="utf-8")))
    return summaries


def _with_formulas(summary: dict) -> dict:
    """A run's summary with each sweep row's bus bandwidth and each probe's prediction."""
    world = summary["world"]
    for row in summary["collectives"]:
        row["bus_bandwidth"] = {name: bus_bandwidth(name, row["bytes"], row[f"{name}_s"], world)
                                for name in ("all_reduce", "reduce_scatter", "all_gather")}
        # The two halves' summed time, priced as one all-reduce of the same tensor.
        row["halves_bus_bandwidth"] = bus_bandwidth("all_reduce", row["bytes"],
                                                    row["reduce_scatter_s"] + row["all_gather_s"], world)
    for probe in summary["probe"]:
        probe["predicted"] = predicted_state_bytes(probe["strategy"], probe["parameters"], world)
    return summary


def _print_summary(runs: dict) -> None:
    """Each run's numbers at a glance. The record and the plots hold the rest."""
    for name, run in runs.items():
        print(name)
        if run["collectives"]:
            top = run["collectives"][-1]
            print(f"  at {top['bytes'] / 2**20:g} MiB, bus bandwidth: all-reduce "
                  f"{top['bus_bandwidth']['all_reduce'] / 1e9:.2f} GB/s, reduce-scatter + all-gather "
                  f"{top['halves_bus_bandwidth'] / 1e9:.2f} GB/s")
        for arm, result in run.get("parity", {}).items():
            if arm != "reference":
                print(f"  {arm:18} max |param diff| from the reference {result['max_abs_param_diff']:.1e}")
        for probe in run["probe"]:
            if probe["rank"] == 0:
                held, predicted = (" + ".join(f"{part[key] / 1e6:.2f}" for key in ("parameters", "gradients", "optimizer"))
                                   for part in (probe["held"], probe["predicted"]))
                print(f"  {probe['strategy']:6} rank 0 holds {held} MB, predicted {predicted} MB "
                      f"(parameters + gradients + optimizer state)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Week 6 measurements")
    parser.add_argument("--config", type=Path, default=Path("configs/week-06-debug.yaml"),
                        help="the CPU runs' model")
    parser.add_argument("--gpu-config", type=Path, default=Path("configs/week-06.yaml"),
                        help="the GPU memory probe's model")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/week-06"))
    parser.add_argument("--out", type=Path, default=Path("evidence/week-06"))
    parser.add_argument("--staff-dir", type=Path, default=STAFF_RUNS,
                        help="the staff GPU summaries, if they ship")
    parser.add_argument("--worlds", type=int, nargs="+", default=list(WORLDS), help="CPU ranks per run")
    parser.add_argument("--parity-steps", type=int, default=PARITY_STEPS)
    parser.add_argument("--max-bytes", type=int, default=None, help="the largest message timed")
    parser.add_argument("--worker", action="store_true", help="one rank under torchrun")
    parser.add_argument("--collect", action="store_true",
                        help="measure nothing, only rebuild the record from --runs-dir")
    args = parser.parse_args(argv)

    if args.worker:
        worker(args)
        return 0
    if args.collect and _unfilled():
        raise ValueError(f"fill in {', '.join(_unfilled())} in compare.py before collecting the record")
    if not args.collect:
        measure(args)
    own = _read(args.runs_dir, "cpu", args.worlds, "run the same command without --collect first. "
                "It measures and writes one summary per world into --runs-dir.")
    _print_summary(own)
    if _unfilled():
        print(f"Measured. Fill in {', '.join(_unfilled())} in compare.py, then run again with --collect.")
        return 0
    staff = {}
    if any(args.staff_dir.glob("gpu-world-*.json")):   # the staff GPU runs, where they ship
        staff = _read(args.staff_dir, "gpu", STAFF_WORLDS, f"{args.staff_dir} holds some staff GPU summaries "
                      f"but not this one: restore the directory as it shipped.")
    record = {
        "schema_version": 1,
        "protocol": {
            "id": "w06-measure",
            "version": 1,
            "worlds": list(args.worlds),
            "staff_worlds": [summary["world"] for summary in staff.values()],
            "parity_steps": args.parity_steps,
            "timing_warmup": TIMING_WARMUP,
            "timing_repeats": TIMING_REPEATS,
            "parity_arms": {name: {"strategy": strategy, "bucket_size": bucket}
                            for name, (strategy, bucket) in PARITY_ARMS.items()},
            "gpu_bucket": GPU_BUCKET,
            "probe_steps": PROBE_STEPS,
        },
        "own": own,
        "staff": staff,
        "staff_digests": {f"{name}.json": harness.digest(args.staff_dir / f"{name}.json") for name in staff},
        "conclusions": {name.lower(): globals()[name] for name in PLACEHOLDERS},
        "plots": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    figures = {"collectives": plot_collectives(own, staff), "parity": plot_parity(own),
               "memory": plot_memory(own, staff)}
    for name, figure in figures.items():
        figure.savefig(args.out / PLOT_NAMES[name])
        record["plots"][name] = harness.digest(args.out / PLOT_NAMES[name])
    config = load_config(args.config)
    config.training.max_steps = args.parity_steps      # the config as the parity arms trained it
    save_config(config, args.out / "config.yaml")
    harness.write_record(record, args.out / RECORD_NAME, SCHEMA_PATH)
    _print_summary(staff)
    print(f"wrote {args.out / RECORD_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
