#!/usr/bin/env python3
"""Week 4 window-tradeoff protocol `w04-window-tradeoff` version 1.

`compare.py` shows the window restricting which keys a query reads, and nothing else: a
masked dense kernel still multiplies the whole square, and nothing is evicted. This run
shows the other side of the trade, in three sections.

- **Kernels.** Attention alone, three ways, at two points: SDPA with the band as a boolean
  mask, and FlexAttention with a causal and with a windowed block mask built from your
  `window_mask_mod`. A block mask lets a compiled kernel skip whole tiles no query reads,
  and that is where the window's work saving comes from.
- **Cached positions.** How many positions a stack keeps per sequence if every local layer
  evicts what its window no longer reads. This is arithmetic: nothing evicts this week, and
  serving eviction is Week 11's.
- **The trio.** Three models trained at one budget that differ only in reach — dense,
  all-local and interleaved local/global — read from the course asset as held-out loss by
  position bucket.

Run it after `compare.py`, on the same device, with the same `--out`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import socket
import time

import jsonschema
import matplotlib
matplotlib.use("Agg")  # write PNGs on a headless compute node
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.autograd import DeviceType
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.profiler import ProfilerActivity, profile

from llm_engineering.model.attention import causal_mask, window_mask_mod

RECORD_NAME = "window-tradeoff.json"
PLOT_NAME = "window-tradeoff.png"
SCHEMA_PATH = Path(__file__).with_name("window-tradeoff-experiment-record.schema.json")
TRIO_NAME = "window-trio.json"
TRIO_ASSET_ID = "course-asset:w04-window-trio/v1"
PROTOCOL_ID = "w04-window-tradeoff"
PROTOCOL_VERSION = 1
# The course model's attention shape — four heads of 128 at d_model 512 — at compare.py's batch.
BATCH_SIZE, N_HEADS, HEAD_DIM = 8, 4, 128
# (sequence length, window): compare.py's own point, and one long enough that skipped tiles
# dominate the kernel's time.
POINTS = ((1024, 256), (8192, 1024))
KERNELS = ("sdpa-band", "flex-causal", "flex-window")
WARMUP_CALLS, TIMED_CALLS = 10, 50
TIMING = (
    "device kernel time from torch.profiler; synchronized wall time beside it; "
    "compilation excluded from both"
)
# The stack the cache arithmetic counts: the course model's eight layers at the long point.
CACHE = {"n_layers": 8, "sequence_length": 8192, "window": 1024}
STACKS = {
    "dense": ["full_attention"] * 8,
    "all-local": ["sliding_attention"] * 8,
    "interleaved": (["sliding_attention"] * 3 + ["full_attention"]) * 2,
}
GROUPS = {
    "semantic results": ["held-out loss by position, trained trio"],
    "resource measurements": ["attention kernel time (s)", "cached positions under eviction"],
}
# Compiled once. Called eagerly, FlexAttention materializes the whole score matrix and
# skips nothing; only the compiled kernel reads the block mask's skipped tiles.
flex = torch.compile(flex_attention, dynamic=False)


def semantic_pair_fraction(seq_len: int, window: int) -> float:
    """The query/key pairs the band keeps, over the `S**2` square a dense kernel multiplies."""
    return (window * (window + 1) // 2 + (seq_len - window) * window) / seq_len**2


def cached_positions(layer_types: list[str], seq_len: int, window: int) -> int:
    """Positions one sequence keeps across the stack when each local layer evicts to its
    window and each full layer keeps its whole prefix. Arithmetic: nothing evicts here."""
    return sum(
        window if kind == "sliding_attention" else seq_len
        for kind in layer_types
    )


def _unmeasured(seq_len: int, window: int, kernel: str) -> dict:
    return {
        "sequence_length": seq_len, "window": window, "kernel": kernel,
        "semantic_pair_fraction": semantic_pair_fraction(seq_len, window),
        "computed_block_fraction": None, "selected_backend": None, "failure": None,
        "device_time_s": None, "wall_time_s": None, "peak_allocated_bytes": None,
        "compile_s": None,
    }


def _measure(seq_len: int, window: int, kernel: str, call, blocks) -> dict:
    """Time one kernel on the device, compilation first and outside both timings.

    SDPA is pinned to cuDNN, one of the backends that serve a boolean mask on the H100; a refusal
    is recorded, never retried into another backend. The first flex call compiles, and its
    time is `compile_s`. Then `WARMUP_CALLS` untimed calls, `TIMED_CALLS` wall-timed calls
    between two synchronizations, and `TIMED_CALLS` more under the profiler, whose summed
    CUDA kernel time is the device time. The two differ when Python cannot issue calls as
    fast as the device finishes them: then the wall time is the host's number, not the
    kernel's.
    """
    point = _unmeasured(seq_len, window, kernel)
    try:
        with torch.no_grad(), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            started = time.perf_counter()
            call()
            torch.cuda.synchronize()
            if blocks is not None:
                point["compile_s"] = time.perf_counter() - started
            for _ in range(WARMUP_CALLS):
                call()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            for _ in range(TIMED_CALLS):
                call()
            torch.cuda.synchronize()
            point["wall_time_s"] = (time.perf_counter() - started) / TIMED_CALLS
            point["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            with profile(activities=[ProfilerActivity.CUDA]) as trace:
                for _ in range(TIMED_CALLS):
                    call()
                torch.cuda.synchronize()
    except RuntimeError as error:
        return {**_unmeasured(seq_len, window, kernel), "failure": str(error),
                "reason": "backend_refused"}
    # Only the kernels' own rows: an op row, or a GPU annotation such as the compiled
    # region's, repeats the time of the kernels inside it.
    kernel_us = sum(
        event.self_device_time_total for event in trace.key_averages()
        if event.device_type == DeviceType.CUDA and not event.is_user_annotation
    )
    point["device_time_s"] = kernel_us * 1e-6 / TIMED_CALLS
    point["selected_backend"] = "CUDNN_ATTENTION" if blocks is None else "flex_attention"
    # A dense kernel computes every tile of the square; a block mask only the tiles it keeps.
    point["computed_block_fraction"] = 1.0 if blocks is None else 1.0 - blocks.sparsity() / 100
    return point


def measure_kernels(device: torch.device) -> list[dict]:
    """Three kernels at each of the two points, or six unmeasured points off a GPU."""
    if device.type != "cuda":
        return [{**_unmeasured(s, w, k), "reason": "cuda_unavailable"}
                for s, w in POINTS for k in KERNELS]
    points = []
    for seq_len, window in POINTS:
        generator = torch.Generator(device=device).manual_seed(0)
        q, k, v = (
            torch.randn(BATCH_SIZE, N_HEADS, seq_len, HEAD_DIM, device=device,
                        dtype=torch.bfloat16, generator=generator)
            for _ in range(3)
        )
        band = causal_mask(torch.ones(1, seq_len, dtype=torch.bool, device=device), window=window)
        causal_blocks = create_block_mask(
            lambda b, h, q_idx, kv_idx: kv_idx <= q_idx, None, None, seq_len, seq_len,
            device=device,
        )
        window_blocks = create_block_mask(
            window_mask_mod(window), None, None, seq_len, seq_len, device=device
        )
        calls = {
            "sdpa-band": (lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=band), None),
            "flex-causal": (lambda: flex(q, k, v, block_mask=causal_blocks), causal_blocks),
            "flex-window": (lambda: flex(q, k, v, block_mask=window_blocks), window_blocks),
        }
        for kernel, (call, blocks) in calls.items():
            points.append(_measure(seq_len, window, kernel, call, blocks))
    return points


def read_trio(asset_dir: Path) -> dict:
    """The trained trio from the course asset, or the section's shape with `asset_missing`."""
    path = asset_dir / TRIO_NAME
    if not path.exists():
        return {"asset_id": None, "asset_sha256": None, "window": None, "buckets": None,
                "arms": None, "reason": "asset_missing"}
    asset = json.loads(path.read_text(encoding="utf-8"))
    return {
        "asset_id": asset["asset_id"],
        "asset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "window": asset["window"],
        "buckets": asset["buckets"],
        "arms": [
            {key: arm[key] for key in ("name", "layer_types", "heldout_perplexity", "bucket_loss")}
            for arm in asset["arms"]
        ],
    }


def run_protocol(device: torch.device, asset_dir: Path) -> dict:
    """The record without `plot`: protocol, environment, and the three sections."""
    return {
        "schema_version": 1,
        "protocol": {
            "id": PROTOCOL_ID, "version": PROTOCOL_VERSION, "dtype": "bf16",
            "batch_size": BATCH_SIZE, "n_heads": N_HEADS, "head_dim": HEAD_DIM,
            "points": [list(point) for point in POINTS], "kernels": list(KERNELS),
            "warmup": WARMUP_CALLS, "repeats": TIMED_CALLS, "timing": TIMING, "cache": CACHE,
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "python": platform.python_version(),
            "hostname": socket.gethostname(),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
        "kernels": measure_kernels(device),
        "cached_positions": {
            name: {"layer_types": types,
                   "positions": cached_positions(types, CACHE["sequence_length"], CACHE["window"])}
            for name, types in STACKS.items()
        },
        "trio": read_trio(asset_dir),
    }


def _nan(value):
    return float("nan") if value is None else value


def _caption(axis, text: str) -> None:
    axis.text(0.5, 0.5, text, ha="center", va="center", style="italic",
              transform=axis.transAxes)


def plot_tradeoff(record: dict, path: Path) -> None:
    """Draw the two groups — what reach costs in quality, what the window saves — apart."""
    figure = plt.figure(figsize=(16, 9), layout="constrained")
    semantic, resource = figure.subfigures(2, 1)
    semantic.suptitle("semantic results")
    resource.suptitle("resource measurements")
    trio_axis = semantic.subplots(1, 1)
    kernel_axis, cache_axis = resource.subplots(1, 2)

    trio = record["trio"]
    if trio["arms"] is None:
        _caption(trio_axis, f"not measured ({trio['reason']})")
    else:
        labels = [f"[{a}, {b})" for a, b in trio["buckets"]]
        width = 0.8 / len(trio["arms"])
        for index, arm in enumerate(trio["arms"]):
            trio_axis.bar([i + index * width for i in range(len(labels))],
                          arm["bucket_loss"], width, label=arm["name"])
        trio_axis.set_xticks([i + width for i in range(len(labels))], labels)
        trio_axis.set_xlabel(f"position bucket (window {trio['window']})")
        trio_axis.set_ylabel("mean held-out loss")
        trio_axis.legend()
    trio_axis.set_title(GROUPS["semantic results"][0])

    kernels = record["kernels"]
    if all(point["device_time_s"] is None for point in kernels):
        _caption(kernel_axis, f"not measured ({kernels[0].get('reason')})")
    else:
        width = 0.8 / len(KERNELS)
        for index, kernel in enumerate(KERNELS):
            rows = [p for p in kernels if p["kernel"] == kernel]
            xs = [i + index * width for i in range(len(POINTS))]
            kernel_axis.bar(xs, [_nan(p["device_time_s"]) for p in rows], width, label=kernel)
            # Wall time as a marker: where it sits above the bar, the host was the limit.
            kernel_axis.scatter(xs, [_nan(p["wall_time_s"]) for p in rows], marker="x",
                                color="black")
        kernel_axis.set_xticks([i + width for i in range(len(POINTS))],
                               [f"S={s}, w={w}" for s, w in POINTS])
        kernel_axis.set_yscale("log")
        kernel_axis.set_ylabel("device kernel time (bars), wall time (x)")
        kernel_axis.legend()
    kernel_axis.set_title(GROUPS["resource measurements"][0])

    names = list(STACKS)
    cache_axis.bar(names, [record["cached_positions"][n]["positions"] for n in names])
    cache_axis.set_ylabel(f"positions at S={CACHE['sequence_length']}, w={CACHE['window']}")
    cache_axis.set_xlabel("arithmetic: realized only by an eviction policy (Week 11)")
    cache_axis.set_title(GROUPS["resource measurements"][1])
    figure.savefig(path)
    plt.close(figure)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Week 4 window-tradeoff protocol")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("evidence/week-04"))
    parser.add_argument("--asset-dir", type=Path, default=Path("assets/week-04"))
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    record = run_protocol(torch.device(args.device), args.asset_dir)
    # Validate before drawing, with a placeholder digest until the plot it names exists.
    record["plot"] = {"path": PLOT_NAME, "sha256": "0" * 64, "groups": GROUPS}
    jsonschema.validate(record, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
    plot_path = args.out / PLOT_NAME
    plot_tradeoff(record, plot_path)
    record["plot"]["sha256"] = hashlib.sha256(plot_path.read_bytes()).hexdigest()
    (args.out / RECORD_NAME).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out / RECORD_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
