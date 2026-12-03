#!/usr/bin/env python3
"""Week 3 comparison protocol `w03-compare` version 1.

Six arms, one base configuration, three comparisons: one head against four at the same
model width, multi-head against grouped-query against multi-query attention, and
sinusoidal against rotary against no position encoding at all. Every arm trains the same
number of steps on the same tokens, so the only thing that differs is the attention or
position shape named in `ARMS`.

The analytic half counts what a shape costs from the configuration alone, before
anything is measured. Parameters and per-layer projection counts say what the shape costs
to store and to train. The KV-cache figure says what one sequence costs to serve, which is
the number grouped-query attention is chosen for.

The measured half trains each arm with the documented training command, one fresh process
per arm so every arm starts from the same seed and the same allocator state, and records
what it logged. Run it from the repository root:

    python exercises/week-03/compare.py --config configs/week-03.yaml \
        --out evidence/week-03 --runs-dir runs/week-03

Each arm leaves a run directory of its own under `--runs-dir`, checkpoint included. The
README says to delete them once the record is written.

`--arms mha-rope` trains the base arm alone, for the single-arm Chinchilla record at a
larger budget. That record compares nothing, so it carries no `comparisons`. The schema
admits those two shapes and nothing in between.

`--plot-budget SWEEP_JSON CHINCHILLA_JSON` trains nothing: it reads the two written
records and draws `mha-rope` at both budgets into `<--out>/budget.png`.

You write the analytic cost model (`count_parameters`, `projection_parameters`,
`kv_cache_bytes`) and the three comparisons under "Your declarations" below. Everything
else is provided: it builds each arm's configuration, trains the arms, assembles and
validates the record, draws the plots, and prints a summary of your numbers. Read it, but
do not change it.

A six-arm run writes no record while a comparison is still `None`. It prints the summary,
keeps the assembled record in `--runs-dir`, and stops. Once the comparisons are written,
`--finish PENDING_JSON` adds them to that record and writes it into `--out`, without
training again.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys

import jsonschema
import matplotlib
matplotlib.use("Agg")  # write PNGs on a headless compute node
import matplotlib.pyplot as plt
import torch

from llm_engineering.utils.config import (
    ExperimentConfig,
    ModelConfig,
    config_fingerprint,
    load_config,
    save_config,
)
from llm_engineering.utils.logging import read_jsonl


ROOT = Path(__file__).resolve().parents[2]
RECORD_NAME = "experiment.json"
PLOT_NAME = "comparison.png"
BUDGET_PLOT_NAME = "budget.png"
PENDING_RECORD_NAME = "pending-experiment.json"
SCHEMA_PATH = Path(__file__).with_name("experiment-record.schema.json")
PROTOCOL_ID = "w03-compare"
PROTOCOL_VERSION = 1
# The KV cache is reported for one sequence over the model's whole context, at BF16.
KV_CACHE_BATCH_SIZE = 1
KV_CACHE_BYTES_PER_VALUE = 2
ARMS = [
    # `name` is both the run directory and the arm's name in the record.
    {"name": "mha-rope", "n_heads": 4, "n_kv_heads": 4, "pos_encoding": "rope"},
    {"name": "one-head", "n_heads": 1, "n_kv_heads": 1, "pos_encoding": "rope"},
    {"name": "gqa-2", "n_heads": 4, "n_kv_heads": 2, "pos_encoding": "rope"},
    {"name": "mqa", "n_heads": 4, "n_kv_heads": 1, "pos_encoding": "rope"},
    {"name": "sinusoidal", "n_heads": 4, "n_kv_heads": 4, "pos_encoding": "sinusoidal"},
    {"name": "nope", "n_heads": 4, "n_kv_heads": 4, "pos_encoding": "nope"},
]
# One panel per comparison. `mha-rope` is the base arm and appears in all three.
PANELS = {
    "heads": ["mha-rope", "one-head"],
    "kv_heads": ["mha-rope", "gqa-2", "mqa"],
    "position": ["mha-rope", "sinusoidal", "nope"],
}
# Your declarations: the three comparisons, a paragraph each in your own words, written once
# a first six-arm run has printed your numbers and drawn the curves (README section 10).
HEADS_COMPARISON = (
    "One head and four heads hold the same parameters at this width, so the two loss "
    "curves are read at equal cost: four heads attend to four subspaces at each position "
    "where one head attends to a single averaged one. Four heads pull ahead through the "
    "middle of the run and the two curves meet again by its end, so at this size the extra "
    "subspaces buy faster learning rather than a lower final loss."
)
KV_HEADS_COMPARISON = (
    "Grouping the key/value heads leaves the query and output projections untouched: two "
    "KV heads halve P_KV and the KV-cache bytes against multi-head, and one KV head "
    "quarters them. The grouped arms trail multi-head through the middle of the run and "
    "converge with it by the end, while their smaller projections raise training tokens/s "
    "by several percent. That is the trade grouped-query attention is chosen for: the "
    "large saving is in what one sequence costs to serve, and the cost in loss is "
    "temporary at this size."
)
POSITION_COMPARISON = (
    "Rotary encoding gives the lowest curve throughout, and dropping the encoding, which "
    "leaves only the causal mask to order tokens, costs a margin that lasts to the end of "
    "the run. The sinusoidal arm trails both, and the reason is magnitude rather than the "
    "encoding itself: each fixed sinusoidal row has norm sqrt(d_model / 2), 16 here, while "
    "a token-embedding row starts near 0.02 * sqrt(d_model), about 0.45, so the added "
    "position signal swamps the token signal it annotates. The original Transformer "
    "scales the embedding by sqrt(d_model) before adding the encoding and this model does "
    "not, so the curves rank rotary against no encoding, not against sinusoidal encoding "
    "as such."
)


def count_parameters(config: ModelConfig) -> int:
    """Exact parameter count for the configuration.

    One block holds the four attention projections, the two MLP matrices, and the two
    RMSNorm gains; the stack adds the token embedding, the final norm, and — unless the
    embedding and the output weights are tied — a separate output matrix. Neither the
    sinusoidal table nor the rotary tables are parameters, so `pos_encoding` never
    changes this number.
    """
    projections = projection_parameters(config)
    block = (
        projections["qo"]
        + projections["kv"]
        + 2 * config.d_model * config.d_ff
        + 2 * config.d_model
    )
    embedding = config.vocab_size * config.d_model
    total = embedding + config.n_layers * block + config.d_model
    return total if config.tie_embeddings else total + embedding


def projection_parameters(config: ModelConfig) -> dict[str, int]:
    """The attention projections in one layer, split into the two halves that differ.

    `qo` is the query and output pair, `2 * d_model**2`, which grouped-query attention
    leaves alone. `kv` is the key and value pair, `2 * d_model * head_dim * n_kv_heads`,
    which shrinks by the grouping factor: it is half the attention projections under
    multi-head attention and an eighth of them at one KV head with four query heads.
    """
    return {
        "qo": 2 * config.d_model ** 2,
        "kv": 2 * config.d_model * config.head_dim * config.n_kv_heads,
    }


def kv_cache_bytes(
    config: ModelConfig, batch_size: int, seq_len: int, bytes_per_value: int
) -> int:
    """Bytes one full KV cache occupies: `2 * B * S * L * H_kv * D_h * bytes_per_value`.

    The leading 2 is the key and the value; every layer caches its own. Only `n_kv_heads`
    is on the query side of the trade, so halving the KV heads halves this number while
    leaving the query heads, and the model's width, untouched.
    """
    return (
        2
        * batch_size
        * seq_len
        * config.n_layers
        * config.n_kv_heads
        * config.head_dim
        * bytes_per_value
    )


def arm_config(base: ExperimentConfig, arm: dict) -> ExperimentConfig:
    """A copy of `base` carrying one arm's shape, so the arms differ in nothing else."""
    config = deepcopy(base)
    config.run_name = arm["name"]
    config.model.n_heads = arm["n_heads"]
    config.model.n_kv_heads = arm["n_kv_heads"]
    config.model.pos_encoding = arm["pos_encoding"]
    return config


def run_arm(
    config: ExperimentConfig, arm: dict, device: str | torch.device, runs_dir: Path
) -> dict:
    """Train one arm with the documented training command and read its records back.

    The arm gets its own saved configuration and its own run directory. That directory is
    removed first, because `Trainer.train` appends to `metrics.jsonl` and a second run
    would otherwise leave two series in one file. Training happens in a fresh process, so
    every arm starts from the same seed and the same allocator state.
    """
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / arm["name"]
    shutil.rmtree(run_dir, ignore_errors=True)
    applied = arm_config(config, arm)
    config_path = runs_dir / f"{arm['name']}.yaml"
    save_config(applied, config_path)
    subprocess.run(
        [
            sys.executable, "scripts/train.py",
            "--config", str(config_path.resolve()),
            "--run-dir", str(run_dir.resolve()),
            "--device", str(device),
        ],
        cwd=ROOT,
        check=True,
    )

    records = read_jsonl(run_dir / "metrics.jsonl")
    last = records[-1]
    # Throughput over the second half of the run, so the first steps do not count.
    started = next(
        record for record in records
        if record["step"] >= config.training.max_steps // 2
    )
    return {
        "name": arm["name"],
        "config_fingerprint": config_fingerprint(applied),
        "analytic": {
            "parameters": count_parameters(applied.model),
            "projection_parameters_per_layer": projection_parameters(applied.model),
            "kv_cache_bytes": kv_cache_bytes(
                applied.model,
                KV_CACHE_BATCH_SIZE,
                applied.model.max_context_length,
                KV_CACHE_BYTES_PER_VALUE,
            ),
        },
        "losses": [[record["step"], record["loss"]] for record in records],
        "wall_clock_s": last["elapsed_s"],
        "tokens_per_s": (
            (last["tokens"] - started["tokens"])
            / (last["elapsed_s"] - started["elapsed_s"])
        ),
    }


def select_arms(names: list[str] | None) -> list[dict]:
    """The arms of `ARMS` named in `names`, in `ARMS` order. `None` selects all six."""
    if names is None:
        return ARMS
    declared = [arm["name"] for arm in ARMS]
    for name in names:
        if name not in declared:
            raise ValueError(f"unknown arm {name!r}; choose from {declared}")
    return [arm for arm in ARMS if arm["name"] in names]


def run_protocol(
    config: ExperimentConfig,
    device: str | torch.device,
    runs_dir: Path,
    arms: list[str] | None = None,
) -> dict:
    """Run all six arms, or `mha-rope` alone, and return the record without `plot`."""
    device = torch.device(device)
    selected = select_arms(arms)
    six_arm = selected == ARMS
    if not six_arm and [arm["name"] for arm in selected] != ["mha-rope"]:
        raise ValueError(
            "the record admits all six arms (the default) or 'mha-rope' alone; "
            f"got {arms}"
        )
    results = [run_arm(config, arm, device, runs_dir) for arm in selected]
    record = {
        "schema_version": 1,
        "protocol": {
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
            "dtype": "fp32",
            "backend": "torch-sdpa-default-dispatch",
            "kv_cache_batch_size": KV_CACHE_BATCH_SIZE,
            "kv_cache_bytes_per_value": KV_CACHE_BYTES_PER_VALUE,
            "arms": selected,
            "steps_per_arm": config.training.max_steps,
            "batch_size": config.training.microbatch_size_per_rank,
            "sequence_length": config.data.sequence_length,
            "log_interval": config.training.log_interval,
        },
        "config": asdict(config),
        "config_fingerprint": config_fingerprint(config),
        "data": {
            "tokens_path": config.data.tokens_path,
            "tokens_sha256": _digest(ROOT / config.data.tokens_path),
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
        "arms": results,
    }
    if six_arm:
        record["comparisons"] = _comparisons()
    return record


def _comparisons() -> dict:
    """Your three declarations, under the keys the record's `comparisons` uses."""
    return {
        "heads": HEADS_COMPARISON,
        "kv_heads": KV_HEADS_COMPARISON,
        "position": POSITION_COMPARISON,
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plot_comparisons(arms: list[dict], path: Path) -> None:
    """One panel per comparison: loss against step, one line per arm in that panel.

    The single-arm record compares nothing, so it gets one panel of its own.
    """
    losses = {arm["name"]: arm["losses"] for arm in arms}
    panels = PANELS if len(arms) == len(ARMS) else {"single-arm run": ["mha-rope"]}
    figure, axes = plt.subplots(
        1, len(panels), figsize=(5 * len(panels), 4), squeeze=False
    )
    for axis, (comparison, names) in zip(axes[0], panels.items()):
        for name in names:
            steps, values = zip(*losses[name])
            axis.plot(steps, values, marker="o", label=name)
        axis.set_title(comparison.replace("_", " "))
        axis.set_xlabel("step")
        axis.set_ylabel("loss")
        axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_budget(six_arm: dict, single_arm: dict, path: Path) -> None:
    """`mha-rope` at the sweep budget against `mha-rope` at 20 tokens per parameter.

    The two runs train different numbers of steps, so loss is drawn against tokens seen:
    step times the tokens in one step, `batch_size * sequence_length`, each from its own
    record's protocol. `mha-rope` is the first arm of both records. The x axis is
    logarithmic, or the shorter run would fill only the left edge of the panel.
    """
    six_arms, single_arms = six_arm["protocol"]["arms"], single_arm["protocol"]["arms"]
    if len(six_arms) != len(ARMS) or len(single_arms) != 1:
        raise ValueError(
            "plot_budget takes the six-arm sweep record first and the single-arm "
            "mha-rope record second"
        )
    figure, axis = plt.subplots(figsize=(6, 4))
    for record in (six_arm, single_arm):
        protocol = record["protocol"]
        tokens_per_step = protocol["batch_size"] * protocol["sequence_length"]
        arm = record["arms"][0]
        steps, values = zip(*arm["losses"])
        per_parameter = (
            protocol["steps_per_arm"] * tokens_per_step / arm["analytic"]["parameters"]
        )
        axis.plot(
            [step * tokens_per_step for step in steps],
            values,
            label=f"{protocol['steps_per_arm']:,} steps, "
            f"{per_parameter:.1f} tokens/parameter",
        )
    axis.set_xscale("log")
    parameters = single_arm["arms"][0]["analytic"]["parameters"]
    axis.set_title(f"mha-rope ({parameters:,} parameters) at two budgets")
    axis.set_xlabel("tokens")
    axis.set_ylabel("loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _write_json(record: dict, path: Path) -> None:
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _print_summary(record: dict) -> None:
    """Print each arm's numbers, which the three comparisons are about."""
    mib = 2 ** 20
    print(
        f"  {'arm':<10} {'parameters':>11} {'KV cache MiB':>12} {'final loss':>11} "
        f"{'tokens/s':>9}"
    )
    for arm in record["arms"]:
        analytic = arm["analytic"]
        print(
            f"  {arm['name']:<10} {analytic['parameters']:>11,} "
            f"{analytic['kv_cache_bytes'] / mib:>12.1f} "
            f"{arm['losses'][-1][1]:>11.3f} {arm['tokens_per_s']:>9.0f}"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Week 3 comparison protocol")
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("evidence/week-03"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/week-03"))
    parser.add_argument(
        "--arms",
        type=lambda text: text.split(","),
        help="comma-separated arm names; all six (the default) or mha-rope alone",
    )
    parser.add_argument(
        "--plot-budget",
        nargs=2,
        type=Path,
        metavar=("SWEEP_JSON", "CHINCHILLA_JSON"),
        help="draw budget.png from two written records into --out; trains nothing",
    )
    parser.add_argument(
        "--finish",
        type=Path,
        metavar="PENDING_JSON",
        help="write the record a stopped six-arm run kept, with your comparisons, "
        "into --out; trains nothing",
    )
    args = parser.parse_args(argv)

    if args.plot_budget:
        six_arm, single_arm = (
            json.loads(path.read_text(encoding="utf-8")) for path in args.plot_budget
        )
        args.out.mkdir(parents=True, exist_ok=True)
        plot_budget(six_arm, single_arm, args.out / BUDGET_PLOT_NAME)
        print(f"wrote {args.out / BUDGET_PLOT_NAME}")
        return 0

    if args.finish:
        record = json.loads(args.finish.read_text(encoding="utf-8"))
        plot_path = args.out / record["plot"]["path"]
        if not plot_path.is_file() or _digest(plot_path) != record["plot"]["sha256"]:
            parser.error(
                f"{plot_path} is not the plot the stopped run drew. Give --out the "
                "directory that run wrote to."
            )
        record["comparisons"] = _comparisons()
    elif args.config is None:
        parser.error("--config is required unless --plot-budget or --finish is given")
    else:
        config = load_config(args.config)
        device = torch.device(args.device)
        args.out.mkdir(parents=True, exist_ok=True)
        record = run_protocol(config, device, args.runs_dir, args.arms)
        plot_path = args.out / PLOT_NAME
        _plot_comparisons(record["arms"], plot_path)
        record["plot"] = {"path": PLOT_NAME, "sha256": _digest(plot_path)}
        save_config(config, args.out / "config.yaml")

    _print_summary(record)
    if None in record.get("comparisons", {}).values():
        pending = args.finish or args.runs_dir / PENDING_RECORD_NAME
        _write_json(record, pending)
        missing = [
            f"{key.upper()}_COMPARISON"
            for key, text in record["comparisons"].items() if text is None
        ]
        print(
            f"Write {', '.join(missing)} at the top of compare.py from the numbers above "
            f"and the curves in {args.out / PLOT_NAME}, then run compare.py --finish "
            f"{pending} --out {args.out}, which trains nothing. No record was written."
        )
        return 1

    jsonschema.validate(record, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
    _write_json(record, args.out / RECORD_NAME)
    print(f"wrote {args.out / RECORD_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
