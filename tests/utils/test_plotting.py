"""Tests for plotting utilities."""

import math

import pytest

from llm_engineering.utils.plotting import (
    plot_arm_comparison,
    plot_collectives,
    plot_loss_curve,
    plot_memory,
    plot_parity,
    plot_run_dashboard,
    plot_stability,
)


class TestPlotLossCurve:
    def test_creates_figure(self):
        fig = plot_loss_curve(
            steps=[0, 1, 2, 3],
            losses=[2.5, 2.0, 1.5, 1.2],
        )
        assert fig is not None
        assert len(fig.axes) == 1

    def test_save_to_file(self, tmp_path):
        fig = plot_loss_curve(
            steps=[0, 1, 2],
            losses=[3.0, 2.0, 1.0],
        )
        path = tmp_path / "loss.png"
        fig.savefig(path)
        assert path.exists()
        assert path.stat().st_size > 0

    def test_with_title(self):
        fig = plot_loss_curve(
            steps=[0, 1],
            losses=[2.0, 1.0],
            title="Test Loss",
        )
        assert fig.axes[0].get_title() == "Test Loss"


def _arm(name, steps=(10, 20, 30), crossing=None):
    n = len(steps)
    return {
        "name": name,
        "first_crossing": crossing,
        "curves": {
            "step": list(steps), "tokens": [s * 100 for s in steps], "elapsed_s": [s * 0.1 for s in steps],
            "loss": [3.0, 2.5, None][:n], "lr": [1e-3, 2e-3, 3e-3][:n], "grad_norm": [0.5, 0.7, 9.0][:n],
            "spike_score": [None, 0.3, 7.0][:n], "max_attn_logit": [5.0, 6.0, 40.0][:n],
        },
    }


def test_the_dashboard_draws_the_five_signals_on_one_step_axis():
    figure = plot_run_dashboard(_arm("baseline"))
    labels = [axis.get_ylabel() for axis in figure.axes]
    assert labels == ["loss", "pre-clip grad norm", "learning rate", "tokens/s", "max attention logit"]
    assert figure.axes[1].get_yscale() == "log"


def test_the_comparison_draws_one_loss_line_per_arm_against_tokens():
    figure = plot_arm_comparison([_arm("baseline"), _arm("cosine"), _arm("muon")])
    loss_axis, lr_axis = figure.axes
    assert [line.get_label() for line in loss_axis.lines] == ["baseline", "cosine", "muon"]
    assert loss_axis.get_xlabel() == lr_axis.get_xlabel() == "tokens"


def test_the_stability_plot_marks_each_crossing_it_is_given():
    crossing = {"grad_norm": 30, "max_attn_logit": 20, "spike_score": None}
    figure = plot_stability([_arm("hot-noqk", crossing=crossing), _arm("hot-qk", crossing={"grad_norm": None, "max_attn_logit": None, "spike_score": None})])
    marks = [line for axis in figure.axes for line in axis.lines if line.get_linestyle() == "--"]
    assert sorted(line.get_xdata()[0] for line in marks) == [20, 30]


def test_each_crossing_is_marked_on_its_own_signal_s_panel():
    figure = plot_stability([_arm("hot-noqk", crossing={"grad_norm": 30, "max_attn_logit": 20, "spike_score": 10})])
    marks = [[line.get_xdata()[0] for line in axis.lines if line.get_linestyle() == "--"] for axis in figure.axes]
    assert marks == [[10], [30], [20]]


def test_the_dashboard_panels_hold_their_signals_and_the_rate_between_logged_steps():
    data = [list(axis.lines[0].get_ydata()) for axis in plot_run_dashboard(_arm("baseline")).axes]
    assert data[1] == [0.5, 0.7, 9.0] and data[2] == [1e-3, 2e-3, 3e-3] and data[4] == [5.0, 6.0, 40.0]
    assert math.isnan(data[3][0]) and data[3][1:] == pytest.approx([1000.0, 1000.0])


def _sweep(seconds):
    return [{"bytes": size, "all_reduce_s": seconds, "reduce_scatter_s": seconds / 2, "all_gather_s": seconds,
             "identity_max_abs_diff": 0.0, "halves_bus_bandwidth": 2e9,
             "bus_bandwidth": {"all_reduce": 3e9, "reduce_scatter": 1e9, "all_gather": 1e9}}
            for size in (4096, 65536)]


def _probe(strategy, rank, peak):
    memory = {"after_setup": 1e9, "after_backward": 2e9, "after_step": 3e9, "peak": peak}
    return {"strategy": strategy, "rank": rank, "parameters": 10, "memory": memory, "step_s": 0.1,
            "held": {"parameters": 1e6 * (rank + 1), "gradients": 1e6, "optimizer": 2e6},
            "predicted": {"parameters": 1e9, "gradients": 1e9, "optimizer": 2e9}}


def _gpu(world):
    strategies = ("none",) if world == 1 else ("ddp", "zero1", "fsdp2")
    return {"world": world, "collectives": [] if world == 1 else _sweep(1e-4),
            "probe": [_probe(s, rank, 4e9 + rank * 1e8) for s in strategies for rank in range(world)]}


def _cpu(world):
    arms = {"reference": {"step": [1, 2, 3], "loss": [9.0, 8.5, 8.0]}}
    for name, gap in (("ddp-one-bucket", 0.0), ("ddp-small-buckets", 1e-7), ("zero1", 1e-6), ("fsdp2", 2e-6)):
        arms[name] = {"step": [1, 2, 3], "loss": [9.0, 8.5 + gap, 8.0 + gap], "max_abs_param_diff": gap}
    probes = [{**_probe(s, rank, None), "memory": None, "step_s": None,
               "predicted": {"parameters": 1e6, "gradients": 1e6, "optimizer": 1e6}}
              for s in ("ddp", "zero1", "fsdp2") for rank in range(world)]
    return {"world": world, "collectives": _sweep(1e-3), "parity": arms, "probe": probes}


def test_the_collectives_plot_draws_both_backends_on_log_log_axes():
    figure = plot_collectives({"cpu-world-4": _cpu(4), "cpu-world-2": _cpu(2)},
                              {f"gpu-world-{n}": _gpu(n) for n in (1, 2, 4)})
    time_axis, rate_axis = figure.axes
    assert time_axis.get_title() and rate_axis.get_title()
    assert {axis.get_xscale() for axis in figure.axes} == {axis.get_yscale() for axis in figure.axes} == {"log"}
    timed = [line for line in time_axis.lines if line.get_label().startswith(("gloo", "NCCL"))]
    assert len(timed) == 8                                      # two backends x two worlds x two curves
    halves = [line for line in timed if line.get_linestyle() == "--"]
    assert len(halves) == 4 and list(halves[0].get_ydata()) == pytest.approx([1.5e-3, 1.5e-3])
    assert list(rate_axis.lines[1].get_ydata()) == [2.0, 2.0]   # halves, in GB/s


def test_the_parity_plot_has_one_column_per_world_and_each_arm_s_parameter_difference_in_its_legend():
    figure = plot_parity({"cpu-world-2": _cpu(2), "cpu-world-4": _cpu(4)})
    assert len(figure.axes) == 4 and [axis.get_title() for axis in figure.axes[:2]] == ["2 ranks", "4 ranks"]
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert len(labels) == 5 and "2.0e-06" in labels[-1]
    gaps = figure.axes[2].lines[-1].get_ydata()                 # fsdp2's distance from the reference
    assert list(gaps) == pytest.approx([0.0, 2e-6, 2e-6])


def test_the_memory_plot_stacks_rank_0_s_held_bytes_beside_the_prediction_per_cpu_world():
    figure = plot_memory({"cpu-world-4": _cpu(4), "cpu-world-2": _cpu(2)}, {})
    assert [axis.get_title() for axis in figure.axes] == ["2 CPU ranks, rank 0", "4 CPU ranks, rank 0"]
    two = figure.axes[0]
    assert [tick.get_text() for tick in two.get_xticklabels()] == ["ddp", "zero1", "fsdp2"]
    assert len(two.patches) == 3 * (3 + 3)                      # three held parts, three predicted parts
    tops = [bar.get_y() + bar.get_height() for bar in two.patches[:6]]
    assert tops == pytest.approx([1, 2, 4, 1, 2, 3])            # MB: rank 0's held stack, then the prediction


def test_the_memory_plot_adds_each_strategy_s_gpu_phases_beside_its_predicted_stack():
    figure = plot_memory({"cpu-world-2": _cpu(2)}, {f"gpu-world-{n}": _gpu(n) for n in (4, 1, 2)})
    assert [axis.get_title() for axis in figure.axes[1:]] == ["1 GPU", "2 GPUs", "4 GPUs"]
    four = figure.axes[3]
    assert [tick.get_text() for tick in four.get_xticklabels()] == ["ddp", "zero1", "fsdp2"]
    assert len(four.patches) == 3 * (4 + 3)                     # four measured levels, three predicted parts
    tops = sorted(bar.get_y() + bar.get_height() for bar in four.patches[:7])
    assert tops == pytest.approx([1, 1, 2, 2, 3, 4, 4.3])      # GB: rank 3's peak is the largest
