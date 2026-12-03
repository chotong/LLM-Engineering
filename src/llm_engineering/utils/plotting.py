"""Plotting utilities for training metrics.

Provides `plot_loss_curve` for one loss curve, `plot_run_dashboard` for one run's training
signals, `plot_arm_comparison` for several runs' loss and learning rate, and `plot_stability`
for the high-learning-rate runs with each signal's first threshold crossing marked. Week 6
adds `plot_collectives`, `plot_parity` and `plot_memory` for the distributed runs. Uses
matplotlib for static plots. Grows weekly as new visualizations are needed
(attention maps, scaling plots, etc.).
"""

import math

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator


def plot_loss_curve(
    steps: list[int],
    losses: list[float],
    title: str = "Loss Curve",
) -> Figure:
    """Plot a loss curve.

    Args:
        steps: x-axis values.
        losses: loss values.
        title: Plot title.

    Returns:
        A matplotlib Figure.
    """
    fig, ax = plt.subplots()

    ax.plot(steps, losses)

    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    plt.close(fig)
    return fig


def _series(values: list) -> list[float]:
    """Matplotlib draws a gap at nan; the record writes a diverged value as None."""
    return [math.nan if value is None else value for value in values]


def plot_run_dashboard(arm: dict) -> Figure:
    """One run's five signals on one step axis.

    Loss, pre-clip gradient norm, learning rate, throughput and the largest attention logit,
    top to bottom. The gradient norm and the attention logit are the signals that move before
    the loss does, so they sit beside it rather than on a page of their own.
    """
    curves = arm["curves"]
    steps = curves["step"]
    rates = [math.nan] + [
        (t1 - t0) / (e1 - e0) if e1 > e0 else math.nan
        for t0, t1, e0, e1 in zip(curves["tokens"], curves["tokens"][1:],
                                  curves["elapsed_s"], curves["elapsed_s"][1:])
    ]
    panels = (
        ("loss", curves["loss"]),
        ("pre-clip grad norm", curves["grad_norm"]),
        ("learning rate", curves["lr"]),
        ("tokens/s", rates),
        ("max attention logit", curves["max_attn_logit"]),
    )
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(7, 11))
    for axis, (label, values) in zip(axes, panels):
        axis.plot(steps, _series(values))
        axis.set_ylabel(label)
    axes[1].set_yscale("log")
    axes[-1].set_xlabel("step")
    fig.suptitle(arm["name"])
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_arm_comparison(arms: list[dict]) -> Figure:
    """Loss and learning rate for several arms against tokens seen, one line per arm.

    Tokens, not steps, because a decay leg's steps continue from its parent's: on a token axis
    each branch leaves the stable curve where it resumed.
    """
    fig, (loss_axis, lr_axis) = plt.subplots(2, 1, sharex=True, figsize=(7, 7))
    for arm in arms:
        tokens = arm["curves"]["tokens"]
        loss_axis.plot(tokens, _series(arm["curves"]["loss"]), label=arm["name"])
        lr_axis.plot(tokens, _series(arm["curves"]["lr"]), label=arm["name"])
    loss_axis.set_ylabel("loss")
    lr_axis.set_ylabel("learning rate")
    for axis in (loss_axis, lr_axis):
        axis.set_xlabel("tokens")
    loss_axis.legend()
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_stability(arms: list[dict]) -> Figure:
    """The hot-LR arms' loss, gradient norm and attention logit, with each first crossing marked.

    A dashed line marks the step at which a signal first crossed its threshold, in its arm's
    colour: where the lead signals cross before the loss stalls or spikes, they predicted it.
    """
    signals = (("loss", "loss", "spike_score"), ("pre-clip grad norm", "grad_norm", "grad_norm"),
               ("max attention logit", "max_attn_logit", "max_attn_logit"))
    fig, axes = plt.subplots(len(signals), 1, sharex=True, figsize=(7, 8))
    for arm in arms:
        crossing = arm["first_crossing"] or {}
        for axis, (label, key, crossing_key) in zip(axes, signals):
            (line,) = axis.plot(arm["curves"]["step"], _series(arm["curves"][key]), label=arm["name"])
            step = crossing.get(crossing_key)
            if step is not None:
                axis.axvline(step, color=line.get_color(), linestyle="--")
            axis.set_ylabel(label)
    for axis in axes[1:]:
        axis.set_yscale("log")
    axes[0].legend()
    axes[-1].set_xlabel("step")
    fig.tight_layout()
    plt.close(fig)
    return fig


# Week 6: one categorical palette for the three figures, in a fixed order that stays
# distinguishable under colour-vision deficiency. Neutral grey marks references.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
NEUTRAL = "#52514e"
GB = 1e9
NVLINK_GBPS = 450       # the lecture's per-GPU NVLink bandwidth on an H100 SXM5, one direction


def _by_world(runs: dict) -> list[dict]:
    """A record's runs (`own` or `staff`, keyed by run name), smallest world first."""
    return sorted(runs.values(), key=lambda summary: summary["world"])


def _binary_size(value: float, _position=None) -> str:
    for unit, scale in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if value >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value:g} B"


def plot_collectives(own: dict, staff: dict) -> Figure:
    """Time per call and bus bandwidth against message size, own gloo runs beside staff NCCL.

    One colour per backend and world size. A solid line is the all-reduce. A dashed line is a
    reduce-scatter followed by an all-gather: their summed time, and that time's bus bandwidth
    priced as an all-reduce. Where dashed meets solid, the two halves cost what the all-reduce
    costs. Small messages sit on a latency floor, large ones on a bandwidth plateau.
    """
    runs = [("gloo", summary) for summary in _by_world(own)] + [("NCCL", summary) for summary in _by_world(staff)]
    fig, (time_axis, rate_axis) = plt.subplots(1, 2, figsize=(12, 6.5))
    for colour, (backend, summary) in zip(PALETTE, [run for run in runs if run[1]["collectives"]]):
        rows, name = summary["collectives"], f"{backend}, {summary['world']} ranks"
        sizes = [row["bytes"] for row in rows]
        curves = (("all-reduce", "-", [row["all_reduce_s"] for row in rows],
                   [row["bus_bandwidth"]["all_reduce"] / GB for row in rows]),
                  ("reduce-scatter + all-gather", "--", [row["reduce_scatter_s"] + row["all_gather_s"] for row in rows],
                   [row["halves_bus_bandwidth"] / GB for row in rows]))
        for label, style, seconds, rates in curves:
            time_axis.plot(sizes, seconds, style, color=colour, marker="o", markersize=4, label=f"{name}: {label}")
            rate_axis.plot(sizes, rates, style, color=colour, marker="o", markersize=4)
    rate_axis.axhline(NVLINK_GBPS, color=NEUTRAL, linestyle=":")
    rate_axis.text(0.02, NVLINK_GBPS * 1.15, f"NVLink, {NVLINK_GBPS} GB/s (lecture)", color=NEUTRAL,
                   transform=rate_axis.get_yaxis_transform())
    for axis, title, label in ((time_axis, "time per call", "seconds (slowest rank's median)"),
                               (rate_axis, "bus bandwidth", "bus bandwidth (GB/s)")):
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.xaxis.set_major_locator(LogLocator(base=16))
        axis.xaxis.set_major_formatter(FuncFormatter(_binary_size))
        axis.set(title=title, xlabel="message size", ylabel=label)
        axis.grid(True, which="major", alpha=0.3)
    handles, labels = time_axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05 + 0.04 * math.ceil(len(labels) / 2), 1, 1))    # room for the legend's rows
    plt.close(fig)
    return fig


def plot_parity(own: dict) -> Figure:
    """Each parity arm against the one-process reference, one column per world size.

    The top row is the loss per step: every arm should lie on the grey reference. The bottom
    row is how far each arm's loss is from the reference's at each step, on a log axis, so the
    rounding a changed summation order leaves becomes visible. A step with no difference at all
    leaves a gap. The legend gives each arm's largest absolute parameter difference from the
    reference's weights after the last step.
    """
    runs = _by_world(own)
    fig, axes = plt.subplots(2, len(runs), sharex=True, squeeze=False, figsize=(6 * len(runs), 7))
    for (loss_axis, gap_axis), summary in zip(axes.T, runs):
        arms = dict(summary["parity"])
        reference = arms.pop("reference")
        loss_axis.plot(reference["step"], reference["loss"], color=NEUTRAL, linewidth=5, alpha=0.4,
                       label="reference, one process")
        for colour, style, (name, arm) in zip(PALETTE, ("-", "--", "-.", ":"), arms.items()):
            gaps = [abs(loss - ref) for loss, ref in zip(arm["loss"], reference["loss"])]
            loss_axis.plot(arm["step"], arm["loss"], style, color=colour,
                           label=f"{name}, max |param diff| {arm['max_abs_param_diff']:.1e}")
            gap_axis.plot(arm["step"], gaps, style, color=colour, marker="o", markersize=3)
        loss_axis.set_title(f"{summary['world']} ranks")
        loss_axis.legend(fontsize="small")
        gap_axis.set_yscale("log", nonpositive="mask")
        gap_axis.set_xlabel("step")
    axes[0, 0].set_ylabel("loss")
    axes[1, 0].set_ylabel("|loss - reference loss|")
    fig.tight_layout()
    plt.close(fig)
    return fig


# The three parts of a rank's state, measured (blue) beside predicted (orange), darkest at the
# bottom of each stack. The staff GPUs' allocation levels take a third hue.
HELD = {"parameters": ("parameters", "#184f95"), "gradients": ("gradients", "#2a78d6"),
        "optimizer": ("optimizer state", "#6da7ec")}
PREDICTED = {"parameters": ("parameters", "#a8431b"), "gradients": ("gradients", "#eb6834"),
             "optimizer": ("optimizer state", "#f5a887")}
ALLOCATED = {"after_setup": ("after setup", "#3b2f8f"), "after_backward": ("after backward", "#6250d6"),
             "after_step": ("after the step", "#9a8de6"), "peak": ("peak", "#cdc6f3")}
MB = 1e6


def _stack(axis, x: float, parts: dict, colours: dict, scale: float) -> None:
    """One bar at `x` stacking `parts` (bytes, keyed like `colours`) bottom to top, in `scale` units."""
    bottom = 0.0
    for key, (_, colour) in colours.items():
        axis.bar(x, parts[key] / scale, 0.4, bottom=bottom, color=colour, edgecolor="white")
        bottom += parts[key] / scale


def plot_memory(own: dict, staff: dict) -> Figure:
    """What each rank holds for each strategy, measured beside predicted.

    The top row has one panel per CPU world, in MB. Each strategy has two bars from rank 0:
    the blue bar stacks what the rank measurably holds after the first step, its parameters,
    their gradients and its optimizer state; the orange bar stacks the prediction's three
    parts. A part taller in orange than in blue is predicted but not found where the probe
    looks.

    When staff GPU runs are given, a second row has one panel per GPU count, in GB. Each
    strategy's purple bar is the memory allocated after setup, after the first backward,
    after the first step, and the peak, from the rank with the highest peak, each drawn up from
    zero, so a band's top is that phase's level. Where a level stands above the orange stack,
    the GPU holds something the prediction does not count.
    """
    rows = [[(run, "cpu") for run in _by_world(own)]]
    if staff:
        rows.append([(run, "gpu") for run in _by_world(staff)])
    fig = plt.figure(figsize=(12, 5.5 * len(rows)), layout="constrained")
    for row, cells in zip(fig.subfigures(len(rows), 1, squeeze=False)[:, 0], rows):
        names = [list(dict.fromkeys(probe["strategy"] for probe in run["probe"])) for run, _ in cells]
        axes = row.subplots(1, len(cells), sharey=True, squeeze=False,
                            gridspec_kw={"width_ratios": [len(n) + 0.5 for n in names]})[0]
        for axis, (summary, kind), strategies in zip(axes, cells, names):
            for x, strategy in enumerate(strategies):
                probes = [p for p in summary["probe"] if p["strategy"] == strategy]
                if kind == "cpu":
                    probe = next(p for p in probes if p["rank"] == 0)
                    _stack(axis, x - 0.21, probe["held"], HELD, MB)
                    _stack(axis, x + 0.21, probe["predicted"], PREDICTED, MB)
                    continue
                probe = max(probes, key=lambda p: p["memory"]["peak"])
                for key in sorted(ALLOCATED, key=probe["memory"].get, reverse=True):    # tallest behind
                    axis.bar(x - 0.21, probe["memory"][key] / GB, 0.4, color=ALLOCATED[key][1], edgecolor="white")
                _stack(axis, x + 0.21, probe["predicted"], PREDICTED, GB)
            axis.set_xticks(range(len(strategies)), strategies)
            world = summary["world"]
            axis.set_title(f"{world} CPU ranks, rank 0" if kind == "cpu" else f"{world} GPU" + ("s" if world > 1 else ""))
            axis.grid(True, axis="y", alpha=0.3)
        axes[0].set_ylabel("MB held by rank 0" if cells[0][1] == "cpu" else "memory per GPU (GB)")
    # One column per kind of bar: the legend fills its columns top to bottom.
    columns = [("measured", HELD), ("predicted", PREDICTED)]
    if staff:
        columns.insert(0, ("GPU allocated", ALLOCATED))
    legend = [Patch(color=colour, label=f"{kind}, {label}") for kind, parts in columns for label, colour in parts.values()]
    fig.legend(handles=legend, loc="outside lower center", ncol=len(columns), frameon=False)
    plt.close(fig)
    return fig
