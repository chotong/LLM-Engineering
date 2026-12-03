"""Tests for the Week 4 comparison protocol: the analytic half, the record and the plot."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from llm_engineering.model.attention import causal_mask
from llm_engineering.utils.config import ModelConfig, load_config


ROOT = Path(__file__).resolve().parents[2]
# Forward projection FLOPs at batch 8 and 1,024 positions for `ModelConfig()`'s shape
# (D=512, H=4, L=8): multi-head, two KV heads, and latent attention at d_c=256, d_r=64.
MHA_PROJECTION_FLOPS = 137_438_953_472
GQA2_PROJECTION_FLOPS = 103_079_215_104
MLA_PROJECTION_FLOPS = 141_733_920_768


def _load_compare():
    """Import the pair-owned script by path; it is not an installed module."""
    path = ROOT / "exercises" / "week-04" / "compare.py"
    spec = importlib.util.spec_from_file_location("w04_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load_compare()
stored_cache_elements = compare.stored_cache_elements
forward_matmul_flops = compare.forward_matmul_flops
traffic_bytes_per_token = compare.traffic_bytes_per_token
roofline = compare.roofline
arm_config = compare.arm_config
ARMS = compare.ARMS


def test_stored_cache_elements_for_each_attention_kind():
    base = ModelConfig()                                    # mha, 4 heads, head_dim 128
    assert stored_cache_elements(base) == 1024
    assert stored_cache_elements(ModelConfig(n_kv_heads=2)) == 512
    mla = ModelConfig(attention="mla", d_c=256, d_r=64)
    assert stored_cache_elements(mla) == 320


def test_the_stored_element_count_at_the_deepseek_dimensions():
    """Both counts come from `stored_cache_elements`, and the saving is read off the two:
    `(mha - mla) / mha` compares everything each kind stores, the shared rotary key included.
    """
    mha = stored_cache_elements(ModelConfig(d_model=16384, n_heads=128))
    mla = stored_cache_elements(
        ModelConfig(d_model=16384, n_heads=128, attention="mla", d_c=512, d_r=64))
    assert (mha, mla) == (32_768, 576)
    assert round(100 * (mha - mla) / mha, 4) == 98.2422


def test_the_semantic_attention_flops_count_in_window_pairs():
    config, batch, seq_len = ModelConfig(), 8, 1024
    dense = forward_matmul_flops(config, batch, seq_len)
    windowed = forward_matmul_flops(config, batch, seq_len, window=256)
    assert windowed["semantic_attention_flops"] == 30_081_548_288
    # The window factor and the causal factor are separate quantities.
    assert windowed["semantic_attention_flops"] / dense["semantic_attention_flops"] == pytest.approx(
        0.437317, abs=1e-6
    )
    # Without a window only the causal factor is left: 1,025 / 2,048 at 1,024 positions.
    assert dense["semantic_attention_flops"] / dense["realized_attention_flops"] == pytest.approx(
        0.500488, abs=1e-6
    )


def test_the_window_never_moves_the_realized_term_or_the_total():
    """The mask is applied to a dense score matrix, so the executed work is unchanged.

    That is the second half of the week's claim: the FLOP gap is semantic, and the
    stored cache does not shrink either without eviction.
    """
    config, batch, seq_len = ModelConfig(), 8, 1024
    dense = forward_matmul_flops(config, batch, seq_len)
    windowed = forward_matmul_flops(config, batch, seq_len, window=256)
    assert windowed["realized_attention_flops"] == dense["realized_attention_flops"]
    assert windowed["total"] == dense["total"]
    # The dense convention totals the realized term, never the in-window count.
    assert dense["total"] == sum(
        dense[name] for name in ("projections", "realized_attention_flops", "mlp", "vocab")
    )


def test_the_flop_convention_follows_the_attention_kind():
    mha = forward_matmul_flops(ModelConfig(), 8, 1024)
    gqa2 = forward_matmul_flops(ModelConfig(n_kv_heads=2), 8, 1024)
    mla = forward_matmul_flops(ModelConfig(attention="mla", d_c=256, d_r=64), 8, 1024)
    assert mha["projections"] == MHA_PROJECTION_FLOPS
    assert mla["projections"] == MLA_PROJECTION_FLOPS
    # Two KV heads shrink the key and value projections and leave the query and output alone.
    assert gqa2["projections"] == GQA2_PROJECTION_FLOPS
    # The score term carries the shared rotary key's extra columns; the value term
    # does not.
    assert mla["realized_attention_flops"] > mha["realized_attention_flops"]
    # `ModelConfig()` and its latent twin at d_c=256, d_r=64, at batch 8 and 1,024 positions.
    assert mha["total"] == 549_755_813_888
    assert mla["total"] == 588_410_519_552


def test_traffic_bytes_per_token_reads_every_weight_once_and_the_stored_cache():
    """`weights-once-plus-stored-cache`, at BF16: two bytes a value throughout, and the
    stored cache counted in every layer."""
    config, seq_len = ModelConfig(), 1024
    assert traffic_bytes_per_token(config, seq_len) == pytest.approx(65_536.0)
    assert traffic_bytes_per_token(ModelConfig(n_kv_heads=2), seq_len) == pytest.approx(53_248.0)
    # The latent cache saves more per token than MLA's larger projections cost.
    mla = ModelConfig(attention="mla", d_c=256, d_r=64)
    assert traffic_bytes_per_token(mla, seq_len) < traffic_bytes_per_token(config, seq_len)


def test_the_roofline_rederives_the_specifications_worked_example():
    result = roofline(flops_per_token=80e9, traffic_bytes=1.0,
                      tokens_per_s=8000, peak_flops=989.5e12, peak_bandwidth=3.35e12)
    assert result["achieved_flops_per_s"] == pytest.approx(640e12)
    assert result["mfu"] == pytest.approx(0.6468, abs=1e-4)
    # The ridge is the device's, not the point's: it moves with the peaks and with
    # nothing else, so it is checked against a change in each of them.
    assert result["ridge_flops_per_byte"] == pytest.approx(295.3731, abs=1e-4)
    halved = roofline(flops_per_token=80e9, traffic_bytes=1.0, tokens_per_s=8000,
                      peak_flops=989.5e12, peak_bandwidth=3.35e12 / 2)
    assert halved["ridge_flops_per_byte"] == pytest.approx(2 * result["ridge_flops_per_byte"])
    assert halved["mfu"] == result["mfu"]        # bandwidth reaches the ridge, not the MFU


def test_a_point_is_classified_by_its_intensity_against_the_ridge():
    """The pair is the verdict, which is why both numbers are recorded.

    The worked example sits far above the H100's ridge, so it is compute-bound; the same
    device with the same peak FLOPs but a thousandth of the bandwidth would not be.
    """
    compute_bound = roofline(flops_per_token=80e9, traffic_bytes=1.0, tokens_per_s=8000,
                             peak_flops=989.5e12, peak_bandwidth=3.35e12)
    assert (compute_bound["arithmetic_intensity_flops_per_byte"]
            > compute_bound["ridge_flops_per_byte"])
    bandwidth_bound = roofline(flops_per_token=80.0, traffic_bytes=1.0, tokens_per_s=8000,
                               peak_flops=989.5e12, peak_bandwidth=3.35e12)
    assert (bandwidth_bound["arithmetic_intensity_flops_per_byte"]
            < bandwidth_bound["ridge_flops_per_byte"])


def test_a_refused_point_with_peaks_carries_the_ridge_but_no_rates():
    """The ridge needs only the peaks. The achieved rates and the MFU need a measurement."""
    peak = {"flops_per_s": 989.5e12, "bandwidth_bytes_per_s": 3.35e12, "source": "test"}
    section = compare._roofline_section(80e9, 1.0, None, peak)
    assert section["ridge_flops_per_byte"] == pytest.approx(295.3731, abs=1e-4)
    assert section["arithmetic_intensity_flops_per_byte"] == pytest.approx(80e9)
    assert (section["achieved_flops_per_s"], section["achieved_bandwidth_bytes_per_s"],
            section["mfu"]) == (None, None, None)


class _RecordingModel(torch.nn.Module):
    """Stands in for the model: records how each forward was called, or refuses them all.

    It also keeps a clock: `clock()` reads one second for every forward run so far, and
    each forward records how often the clock had been read before it.
    """

    def __init__(self, refuse: bool = False):
        super().__init__()
        self.refuse = refuse
        self.calls = []
        self.seconds = 0.0
        self.clock_reads = 0
        self.reads_before_forward = []

    def clock(self):
        self.clock_reads += 1
        return self.seconds

    def forward(self, inputs, attn_mask=None):
        self.calls.append(
            (torch.is_grad_enabled(), torch.is_autocast_enabled("cpu"),
             torch.get_autocast_dtype("cpu"))
        )
        self.reads_before_forward.append(self.clock_reads)
        self.seconds += 1.0
        if self.refuse:
            raise RuntimeError("No available kernel. Aborting execution.")
        return inputs


def test_measure_arm_runs_under_the_protocols_settings_and_records_a_refusal_once(
    monkeypatch,
):
    """What the measured numbers depend on: WARMUP_FORWARDS untimed and TIMED_FORWARDS timed
    forwards, no autograd graph, bf16 autocast, latency per timed forward -- and a refusing
    backend recorded once, never retried into another one."""
    inputs = torch.zeros(2, 8, dtype=torch.long)
    mask = torch.ones(2, 1, 8, 8, dtype=torch.bool)
    cpu = torch.device("cpu")

    model = _RecordingModel()
    monkeypatch.setattr(compare.time, "perf_counter", model.clock)
    point = compare.measure_arm(model, inputs, mask, ARMS[0], "MATH", cpu)
    assert len(model.calls) == compare.WARMUP_FORWARDS + compare.TIMED_FORWARDS
    assert set(model.calls) == {(False, True, torch.bfloat16)}
    # The warm-up runs before the clock is first read and every timed forward after it.
    warmup = model.reads_before_forward[:compare.WARMUP_FORWARDS]
    timed = model.reads_before_forward[compare.WARMUP_FORWARDS:]
    assert not any(warmup) and all(timed)
    # The clock advances one second per forward, so one second per timed forward.
    assert point["latency_s"] == pytest.approx(1.0)
    assert (point["arm"], point["requested_backend"], point["selected_backend"]) == (
        "mha-dense", "MATH", "MATH")
    assert point["failure"] is None
    assert point["tokens_per_s"] == pytest.approx(2 * 8 / point["latency_s"])
    # A CPU run has no allocator peak to report, and says why.
    assert point["peak_allocated_bytes"] is None
    assert point["reason"] == "cuda_unavailable"

    refusing = _RecordingModel(refuse=True)
    refused = compare.measure_arm(refusing, inputs, mask, ARMS[0], "FLASH_ATTENTION", cpu)
    assert len(refusing.calls) == 1
    assert refused["requested_backend"] == "FLASH_ATTENTION"
    assert refused["selected_backend"] is None
    assert refused["reason"] == "backend_refused"
    assert "No available kernel" in refused["failure"]
    assert (refused["latency_s"], refused["tokens_per_s"],
            refused["peak_allocated_bytes"]) == (None, None, None)


def test_arm_config_applies_exactly_the_six_overrides_and_the_run_name():
    """`arm_config(base: ExperimentConfig, arm: dict) -> ExperimentConfig`, as Week 3's."""
    base = load_config(ROOT / "configs" / "week-04.yaml")
    applied = arm_config(base, ARMS[4])                    # mla-dense
    assert applied.run_name == "mla-dense"
    assert (applied.model.attention, applied.model.d_c, applied.model.d_r) == (
        "mla", 512, 64)
    assert applied.model.n_heads == 16 and applied.model.sliding_window is None
    assert applied.data == base.data and applied.training == base.training

    restored = asdict(applied)
    restored["run_name"] = base.run_name
    for key in ("attention", "n_heads", "n_kv_heads", "d_c", "d_r", "sliding_window"):
        restored["model"][key] = getattr(base.model, key)
    assert restored == asdict(base)                        # nothing else moved


def test_every_arm_is_named_and_shaped_as_the_protocol_declares():
    base = load_config(ROOT / "configs" / "week-04.yaml")
    assert [arm["name"] for arm in ARMS] == [
        "mha-dense", "mha-window", "gqa4-dense", "gqa4-window",
        "mla-dense", "mla-window",
    ]
    for arm in ARMS:
        applied = arm_config(base, arm)
        assert applied.run_name == arm["name"]
        assert applied.model.attention == arm["attention"]
        assert applied.model.n_heads == arm["n_heads"]
        assert applied.model.n_kv_heads == arm["n_kv_heads"]
        assert (applied.model.d_c, applied.model.d_r) == (arm["d_c"], arm["d_r"])
        assert applied.model.sliding_window == arm["window"]


def test_the_protocol_builds_one_model_per_kind_and_not_one_per_arm(tmp_path, monkeypatch):
    """24 points over *three* model constructions, which is what the budget rests on.

    Each kind's windowed point reuses that kind's dense model. The dense point is forwarded
    with no mask, so the backend applies causality itself; the windowed point is forwarded
    with the band, because SDPA has no window argument. Every model the protocol builds
    therefore comes from a dense arm and `ModelConfig.sliding_window` is `None` on all of
    them: the configured window is the convenience a training run gets, not the
    measurement path. One model per arm would build six, double the construction cost the
    budget is sized against, and put the configured window back on the measured forward.

    The claim is structural, so `measure_arm` is replaced by a stand-in that records the
    mask it is handed and forwards nothing. That is also what lets the sequence run past
    `WINDOW`, where the band and the plain causal mask differ.
    """
    small = deepcopy(load_config(ROOT / "configs" / "week-04-debug.yaml"))
    small.data.sequence_length = small.model.max_context_length = 2 * compare.WINDOW
    small.training.microbatch_size_per_rank = 1

    built, handed = [], []
    real = compare.Transformer

    def recording(model_config):
        built.append(model_config)
        return real(model_config)

    def refusing(model, inputs, mask, arm, backend, device):
        handed.append((arm, mask))
        return {"arm": arm["name"], "requested_backend": backend, "selected_backend": None,
                "failure": "not run", "reason": "backend_refused", "latency_s": None,
                "tokens_per_s": None, "peak_allocated_bytes": None}

    monkeypatch.setattr(compare, "Transformer", recording)
    monkeypatch.setattr(compare, "measure_arm", refusing)
    record = compare.run_protocol(
        small, "cpu", tmp_path / "missing",
        {"flops_per_s": None, "bandwidth_bytes_per_s": None, "source": None},
    )

    assert len(record["points"]) == 24
    assert len(built) == 3
    dense_arms = [arm for arm in ARMS if arm["window"] is None]
    assert [(c.attention, c.n_kv_heads, c.d_c, c.d_r) for c in built] == [
        (arm["attention"], arm["n_kv_heads"], arm["d_c"], arm["d_r"])
        for arm in dense_arms
    ]
    assert all(c.sliding_window is None for c in built)

    valid = torch.ones(1, small.data.sequence_length, dtype=torch.bool)
    for arm, mask in handed:
        if arm["window"] is None:
            assert mask is None
        else:
            assert torch.equal(mask, causal_mask(valid, window=arm["window"]))
            assert not torch.equal(mask, causal_mask(valid))
    # Past `WINDOW` the band drops pairs, so each windowed point counts fewer attention FLOPs
    # than its dense twin.
    semantic = {p["arm"]: p["analytic"]["semantic_attention_flops"] for p in record["points"]}
    for arm in ARMS:
        if arm["window"] is not None:
            twin = next(a for a in ARMS if a["window"] is None and a["attention"] == arm["attention"]
                        and a["n_kv_heads"] == arm["n_kv_heads"])
            assert semantic[arm["name"]] < semantic[twin["name"]]


def test_the_sink_controls_hold_the_window_or_the_cache_size_fixed(tmp_path, monkeypatch):
    """Two controls read the with-sinks perplexity against something other than full context.

    The random control keeps the trace's window and retains as many positions as there are
    sinks, none of them a sink and each at least one window before the last query. The
    equal-cache control narrows the window by as many positions as there are sinks and
    retains the sinks, so the cache holds at most as many positions as under the window alone. The sweep repeats the comparison at each of its windows.
    `sink_eval.evaluate` and the model are stand-ins: what is read is which call each
    recorded number came from.
    """
    asset = tmp_path / "asset"
    asset.mkdir()
    torch.save({}, asset / "sink-model.pt")
    # Four of the ten positions a retained column can matter for are sinks: a draw that
    # ignored the sinks would almost surely retain one.
    np.save(asset / "sink-slice.npy", np.arange(17, dtype=np.int64))
    window, sinks = 6, [0, 1, 2, 3]
    (asset / "sink-trace.json").write_text(json.dumps({
        "asset_id": "course-asset:w04-sink-trace/v1",
        "window": window,
        "sink_positions": sinks,
        "checkpoint": "sink-model.pt",
        "checkpoint_sha256": hashlib.sha256((asset / "sink-model.pt").read_bytes()).hexdigest(),
        "slice": "sink-slice.npy",
        "slice_sha256": hashlib.sha256((asset / "sink-slice.npy").read_bytes()).hexdigest(),
        "config": {"model": {}},
    }), encoding="utf-8")

    answers = {}

    def evaluate(model, slice_ids, window, sink_positions):
        # One distinct answer per distinct call, so each recorded number names its call.
        n = float(len(answers))
        return answers.setdefault((window, tuple(sink_positions)), {
            "window_only": 100 + n, "with_sinks": 200 + n, "full_context": 300 + n})

    monkeypatch.setattr(compare.sink_eval, "evaluate", evaluate)
    monkeypatch.setattr(compare, "Transformer", lambda config: torch.nn.Module())
    sink, _ = compare._sink_evaluation(asset, torch.device("cpu"))

    assert sink["perplexity_with_sinks"] == answers[(window, tuple(sinks))]["with_sinks"]
    drawn = sink["random_positions"]
    assert len(drawn) == len(sinks) and not set(drawn) & set(sinks)
    # Sixteen scored positions and a window of six: a position from 10 on is inside the
    # window of every query that could read it, so retaining it would change nothing.
    assert all(0 <= position < 16 - window for position in drawn)
    assert sink["perplexity_random_positions"] == answers[(window, tuple(drawn))]["with_sinks"]
    assert sink["equal_cache_window"] == window - len(sinks)
    assert sink["perplexity_equal_cache"] == answers[
        (window - len(sinks), tuple(sinks))]["with_sinks"]
    assert [row["window"] for row in sink["sweep"]] == compare.SINK_SWEEP_WINDOWS
    for row in sink["sweep"]:
        answer = answers[(row["window"], tuple(sinks))]
        assert (row["perplexity_window_only"], row["perplexity_with_sinks"]) == (
            answer["window_only"], answer["with_sinks"])


def test_absorbed_and_unabsorbed_latent_decode_compute_the_same_attention():
    """The two latent decode steps share one cache, one query and one pair of
    up-projections. Absorbed attends over the latent itself; unabsorbed rebuilds every head's
    keys and values first. Both must give the same output, at the concatenated width's scale.
    """
    model = ModelConfig(d_model=64, n_heads=4, attention="mla", d_c=32, d_r=8)
    cpu = torch.device("cpu")
    absorbed = compare._decode_step(model, "mla-absorbed", 24, cpu)()
    unabsorbed = compare._decode_step(model, "mla-unabsorbed", 24, cpu)().squeeze(2)
    # Both run in bf16 and round at different points, so the bound is on the whole output:
    # about 1% here, against about 10% for a scale of the head width alone.
    error = (absorbed.float() - unabsorbed.float()).norm() / unabsorbed.float().norm()
    assert error < 0.03


def test_a_cpu_protocol_run_writes_a_schema_valid_record_and_the_plot(tmp_path, capsys):
    """One end-to-end CPU run: the record validates, the plot lands, the sink is absent,
    the device measurements say why they are empty, and the summary names every arm."""
    import jsonschema

    out = tmp_path / "evidence"
    assert compare.main([
        "--config", str(ROOT / "configs" / "week-04-debug.yaml"),
        "--device", "cpu",
        "--out", str(out),
        "--asset-dir", str(tmp_path / "missing"),
    ]) == 0

    written = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(
        json.loads(compare.SCHEMA_PATH.read_text(encoding="utf-8"))
    ).validate(written)

    assert len(written["points"]) == 24
    assert written["sink"]["reason"] == "asset_missing"
    assert written["sink"]["perplexity_with_sinks"] is None
    assert written["sink"]["perplexity_full_context"] is None
    assert written["protocol"]["version"] == 3
    assert written["protocol"]["dtype"] == "bf16"
    assert written["ceiling"]["reason"] == written["compiled"]["reason"] == "cuda_unavailable"
    assert written["ceiling"]["fraction_of_peak"] is None and written["compiled"]["mfu"] is None
    # The decode bytes are analytic, so a CPU run records them beside the missing times.
    decode = written["decode"]["points"]
    assert len(decode) == 12
    assert {(point["form"], point["cache_length"]) for point in decode} == {
        (form["name"], length)
        for form in compare.DECODE_FORMS for length in compare.DECODE_CACHE_LENGTHS
    }
    base = load_config(ROOT / "configs" / "week-04-debug.yaml")
    arms = {arm["name"]: arm for arm in ARMS}
    for point in decode:
        elements = stored_cache_elements(arm_config(base, arms[point["arm"]]).model)
        assert point["reason"] == "cuda_unavailable" and point["latency_s"] is None
        assert point["stored_cache_elements"] == elements
        assert point["cache_bytes"] == point["batch_size"] * point["cache_length"] * elements * 2
    # Separate matrix multiplications read the latent twice in both latent forms.
    d_c = arm_config(base, arms["mla-dense"]).model.d_c
    for point in decode:
        extra = d_c if point["form"].startswith("mla") else 0
        assert point["read_bytes"] == point["cache_bytes"] + (
            point["batch_size"] * point["cache_length"] * extra * 2)
    assert written["plot"]["path"] == "comparison.png"
    assert written["plot"]["sha256"] == hashlib.sha256(
        (out / "comparison.png").read_bytes()
    ).hexdigest()
    assert sorted(path.name for path in out.iterdir()) == [
        "comparison.png", "config.yaml", "experiment.json"
    ]

    # `config.yaml` round-trips: the saved configuration is the one the record reports.
    assert asdict(load_config(out / "config.yaml")) == written["config"]

    printed = capsys.readouterr().out
    assert all(arm["name"] in printed for arm in ARMS)
    assert "sink perplexity: not evaluated (asset_missing)" in printed


def test_the_plots_two_groups_exist_and_are_separate(tmp_path):
    """The record's separation: the semantic panels never share a group with cost.

    The record here is a measured one, so every panel draws its numbers; the CPU run above
    draws the panels that have none.
    """
    record = {
        "protocol": {"sink_window": 128},
        "points": [
            {"arm": arm["name"], "requested_backend": backend, "latency_s": 1.0,
             "peak_allocated_bytes": 1024, "roofline": {"mfu": 0.25},
             "analytic": {"stored_cache_elements": 8, "cache_bytes": 16,
                          "semantic_attention_flops": 3, "realized_attention_flops": 7}}
            for arm in ARMS for backend in compare.BACKENDS
        ],
        "ceiling": {"fraction_of_peak": 0.8},
        "compiled": {"arm": "mha-dense", "mfu": 0.3},
        "decode": {"points": [
            {"form": form["name"], "cache_length": length, "latency_s": 1e-4}
            for form in compare.DECODE_FORMS for length in compare.DECODE_CACHE_LENGTHS
        ]},
        "sink": {"perplexity_window_only": 25.0, "perplexity_with_sinks": 19.0,
                 "perplexity_full_context": 13.0, "perplexity_random_positions": 24.0,
                 "equal_cache_window": 124, "perplexity_equal_cache": 20.0,
                 "sweep": [{"window": window, "perplexity_window_only": 25.0,
                            "perplexity_with_sinks": 19.0}
                           for window in compare.SINK_SWEEP_WINDOWS]},
    }
    groups = compare._plot_comparisons(record, tmp_path / "comparison.png")

    assert list(groups) == list(compare.PANELS)
    semantic, resource = (groups[panel] for panel in compare.PANELS)
    assert semantic and resource
    assert not set(semantic) & set(resource)
    assert (tmp_path / "comparison.png").stat().st_size > 0


def test_the_record_is_validated_before_it_is_written(tmp_path, monkeypatch):
    """An invalid record is never emitted: `main` raises and leaves no `experiment.json`.

    `run_protocol` is replaced by a record with no points, so this needs no model.
    """
    import jsonschema

    out = tmp_path / "evidence"
    monkeypatch.setattr(compare, "run_protocol", lambda *args: {"points": []})
    with pytest.raises(jsonschema.ValidationError):
        compare.main([
            "--config", str(ROOT / "configs" / "week-04-debug.yaml"),
            "--device", "cpu",
            "--out", str(out),
            "--asset-dir", str(tmp_path / "missing"),
        ])
    assert not (out / "experiment.json").exists()
    assert not (out / "comparison.png").exists()


def test_the_peaks_are_required_with_cuda_and_never_defaulted(tmp_path):
    """MFU is only meaningful against the peak of the device the run actually used."""
    with pytest.raises(SystemExit):
        compare.main([
            "--config", str(ROOT / "configs" / "week-04-debug.yaml"),
            "--device", "cuda",
            "--out", str(tmp_path / "evidence"),
        ])
    assert not (tmp_path / "evidence").exists()
