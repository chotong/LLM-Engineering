"""Tests for the analytic half of the Week 3 comparison protocol."""

from __future__ import annotations

from dataclasses import asdict
import importlib.util
from pathlib import Path

from llm_engineering.model.transformer import Transformer
from llm_engineering.utils.config import ExperimentConfig, ModelConfig


ROOT = Path(__file__).resolve().parents[2]
MIB = 1024 ** 2
# `configs/base.yaml`: D=512, H=4, L=8, d_ff=1536, V=8192, tied embeddings.
BASE = ModelConfig()
GQA_2 = ModelConfig(n_kv_heads=2)
MQA = ModelConfig(n_kv_heads=1)


def _load_compare():
    """Import the pair-owned script by path; it is not an installed module."""
    path = ROOT / "exercises" / "week-03" / "compare.py"
    spec = importlib.util.spec_from_file_location("w03_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load_compare()


def test_count_parameters_reproduces_the_base_model_at_each_kv_width():
    assert compare.count_parameters(BASE) == 25_174_528
    assert compare.count_parameters(GQA_2) == 23_077_376
    assert compare.count_parameters(MQA) == 22_028_800


def test_count_parameters_equals_the_built_model():
    """The formula is only worth having if it agrees with `numel`, tied or not."""
    untied = ModelConfig(tie_embeddings=False)
    for config in (BASE, GQA_2, MQA, untied):
        built = sum(p.numel() for p in Transformer(config).parameters())
        assert compare.count_parameters(config) == built
    assert compare.count_parameters(untied) == 25_174_528 + 8192 * 512


def test_one_head_and_four_heads_cost_the_same_at_the_same_width():
    """Splitting D into heads adds no parameters: q/k/v/o stay 4D^2 when H_kv == H."""
    one_head = ModelConfig(n_heads=1)
    assert compare.count_parameters(one_head) == compare.count_parameters(BASE)
    assert compare.count_parameters(one_head) == 25_174_528


def test_count_parameters_at_the_sixteen_layer_depth_point():
    """The depth recipe at L=16: D=1024, H=D/128=8, d_ff=3D=3072."""
    deep = ModelConfig(d_model=1024, n_heads=8, n_layers=16, d_ff=3072)
    assert compare.count_parameters(deep) == 176_194_560


def test_projection_parameters_hold_the_query_half_fixed_while_the_kv_half_shrinks():
    assert compare.projection_parameters(BASE) == {"qo": 524_288, "kv": 524_288}
    assert compare.projection_parameters(GQA_2) == {"qo": 524_288, "kv": 262_144}
    assert compare.projection_parameters(MQA) == {"qo": 524_288, "kv": 131_072}


def test_kv_cache_bytes_are_sixteen_eight_and_four_mib_at_bf16():
    for config, mib in ((BASE, 16), (GQA_2, 8), (MQA, 4)):
        assert compare.kv_cache_bytes(config, 1, 1024, 2) == mib * MIB
        assert compare.kv_cache_bytes(config, 32, 1024, 2) == 32 * mib * MIB


def test_arm_config_applies_exactly_the_three_overrides_and_the_run_name():
    base = ExperimentConfig(run_name="week-03-compare")
    arm = {"name": "gqa-2", "n_heads": 4, "n_kv_heads": 2, "pos_encoding": "rope"}
    applied = compare.arm_config(base, arm)

    assert applied.run_name == "gqa-2"
    assert (applied.model.n_heads, applied.model.n_kv_heads) == (4, 2)
    assert base.run_name == "week-03-compare"  # the base config is left untouched
    assert base.model.n_kv_heads == 4

    restored = asdict(applied)
    restored["run_name"] = base.run_name
    for key in ("n_heads", "n_kv_heads", "pos_encoding"):
        restored["model"][key] = getattr(base.model, key)
    assert restored == asdict(base)


def test_every_arm_is_named_and_shaped_as_the_protocol_declares():
    base = ExperimentConfig(run_name="week-03-compare")
    assert [arm["name"] for arm in compare.ARMS] == [
        "mha-rope", "one-head", "gqa-2", "mqa", "sinusoidal", "nope"
    ]
    for arm in compare.ARMS:
        applied = compare.arm_config(base, arm)
        assert applied.run_name == arm["name"]
        assert applied.model.n_heads == arm["n_heads"]
        assert applied.model.n_kv_heads == arm["n_kv_heads"]
        assert applied.model.pos_encoding == arm["pos_encoding"]


SYNTHETIC_MODEL = ModelConfig(
    d_model=32, n_heads=4, n_layers=2, vocab_size=64, d_ff=96, max_context_length=32
)
SYNTHETIC_WINDOWS = 200
CONTEXT_SEQUENCE_LENGTH = 16
CONTEXT_STEPS = 4
CONTEXT_LOG_INTERVAL = 2


def _synthetic_config(tmp_path) -> ExperimentConfig:
    """A model small enough that six CPU arms finish in seconds, on its own shard."""
    import numpy as np

    from llm_engineering.utils.config import DataConfig, ScheduleConfig, TrainingConfig

    shard = tmp_path / "tokens.npy"
    span = SYNTHETIC_MODEL.max_context_length + 1
    ids = np.arange(SYNTHETIC_WINDOWS * span, dtype=np.uint16) % SYNTHETIC_MODEL.vocab_size
    np.save(shard, ids)
    return ExperimentConfig(
        run_name="synthetic",
        model=SYNTHETIC_MODEL,
        # absolute, because every arm trains in a subprocess with the repository root
        # as its working directory
        data=DataConfig(
            tokens_path=str(shard.resolve()),
            sequence_length=SYNTHETIC_MODEL.max_context_length,
        ),
        training=TrainingConfig(
            microbatch_size_per_rank=8, max_steps=2, log_interval=1
        ),
        # `warmup_steps` must not exceed `max_steps`, which `load_config` rejects when
        # the arm's saved configuration is read back inside the subprocess.
        schedule=ScheduleConfig(warmup_steps=0),
    )


COMPARISON_NAMES = ("HEADS_COMPARISON", "KV_HEADS_COMPARISON", "POSITION_COMPARISON")


def _fill_in_the_comparisons(monkeypatch):
    """Your three comparisons are written after a first run; until then the tests fill them
    in, so they check the code and not your prose."""
    for name in COMPARISON_NAMES:
        if getattr(compare, name) is None:
            monkeypatch.setattr(compare, name, f"Not written yet: {name}")


def test_a_cpu_run_of_the_six_arms_writes_a_schema_valid_record_and_the_plot(
    tmp_path, monkeypatch
):
    import hashlib
    import json

    import jsonschema

    from llm_engineering.utils.config import save_config

    _fill_in_the_comparisons(monkeypatch)
    config = _synthetic_config(tmp_path)
    config_path = tmp_path / "synthetic.yaml"
    save_config(config, config_path)
    out = tmp_path / "evidence"

    assert compare.main([
        "--config", str(config_path),
        "--device", "cpu",
        "--out", str(out),
        "--runs-dir", str(tmp_path / "runs"),
    ]) == 0

    record = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    schema = json.loads(compare.SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(record)

    assert record["protocol"]["steps_per_arm"] == 2
    assert record["protocol"]["batch_size"] == 8
    assert record["protocol"]["sequence_length"] == 32
    assert record["environment"]["cuda"] is None
    assert record["environment"]["device_name"] == "cpu"
    assert [arm["name"] for arm in record["arms"]] == [a["name"] for a in compare.ARMS]

    for arm, declared in zip(record["arms"], compare.ARMS):
        assert [step for step, _ in arm["losses"]] == [1, 2]
        assert arm["wall_clock_s"] > 0
        assert arm["tokens_per_s"] > 0
        shaped = compare.arm_config(config, declared)
        assert arm["analytic"]["parameters"] == compare.count_parameters(shaped.model)
        assert arm["analytic"]["kv_cache_bytes"] == compare.kv_cache_bytes(
            shaped.model, 1, SYNTHETIC_MODEL.max_context_length, 2
        )

    # the recorded digest is of the plot that was written, so the two travel together
    assert record["plot"] == {
        "path": "comparison.png",
        "sha256": hashlib.sha256((out / "comparison.png").read_bytes()).hexdigest(),
    }

    # exactly the three evidence files, and no copy of any arm's `metrics.jsonl`
    assert sorted(path.name for path in out.iterdir()) == [
        "comparison.png", "config.yaml", "experiment.json"
    ]


def _context_config(tmp_path) -> ExperimentConfig:
    """The same small model, trained on windows half the length of its context.

    `configs/week-03.yaml` and `configs/debug.yaml` both set `data.sequence_length` equal
    to `model.max_context_length`, and `configs/debug.yaml` logs every step, so under
    either of them a protocol that read the wrong field would still record the right
    number. Here the context, the training window and the logging interval are three
    different values.
    """
    import numpy as np

    from llm_engineering.utils.config import DataConfig, ScheduleConfig, TrainingConfig

    shard = tmp_path / "context-tokens.npy"
    span = CONTEXT_SEQUENCE_LENGTH + 1
    ids = np.arange(SYNTHETIC_WINDOWS * span, dtype=np.uint16) % SYNTHETIC_MODEL.vocab_size
    np.save(shard, ids)
    return ExperimentConfig(
        run_name="context",
        model=SYNTHETIC_MODEL,
        data=DataConfig(
            tokens_path=str(shard.resolve()),
            sequence_length=CONTEXT_SEQUENCE_LENGTH,
        ),
        training=TrainingConfig(
            microbatch_size_per_rank=4,
            max_steps=CONTEXT_STEPS,
            log_interval=CONTEXT_LOG_INTERVAL,
        ),
        schedule=ScheduleConfig(warmup_steps=0),
    )


def test_the_cache_is_measured_over_the_model_context_not_the_training_window(tmp_path):
    """Two different lengths, two different jobs.

    `kv_cache_bytes` answers what one sequence costs to serve, so it is measured over
    `model.max_context_length`, the context the model is built for. The protocol block's
    `sequence_length` is the training window, `data.sequence_length`, and its
    `log_interval` is how often the loop logged. This is the only run in the suite where
    the three numbers differ, so it is the only one that can tell them apart.
    """
    import torch

    config = _context_config(tmp_path)
    record = compare.run_protocol(config, torch.device("cpu"), tmp_path / "runs")

    assert record["protocol"]["sequence_length"] == CONTEXT_SEQUENCE_LENGTH
    assert record["protocol"]["steps_per_arm"] == CONTEXT_STEPS
    assert record["protocol"]["log_interval"] == CONTEXT_LOG_INTERVAL
    for entry, arm in zip(record["arms"], compare.ARMS):
        head_dim = SYNTHETIC_MODEL.d_model // arm["n_heads"]
        per_position = 2 * 1 * SYNTHETIC_MODEL.n_layers * arm["n_kv_heads"] * head_dim * 2
        cached = entry["analytic"]["kv_cache_bytes"]
        assert cached == per_position * SYNTHETIC_MODEL.max_context_length
        assert cached != per_position * CONTEXT_SEQUENCE_LENGTH


def test_running_an_arm_twice_leaves_one_series_and_not_two(tmp_path):
    """`Trainer.train` appends to `metrics.jsonl`, so an arm clears its run directory.

    Without that a second run of the protocol reads both series back as one arm.
    """
    import torch

    config = _synthetic_config(tmp_path)
    runs = tmp_path / "runs"
    first = compare.run_arm(config, compare.ARMS[0], torch.device("cpu"), runs)
    second = compare.run_arm(config, compare.ARMS[0], torch.device("cpu"), runs)

    assert [step for step, _ in first["losses"]] == [1, 2]
    assert [step for step, _ in second["losses"]] == [1, 2]
    logged = (runs / "mha-rope" / "metrics.jsonl").read_text(encoding="utf-8")
    assert len(logged.splitlines()) == 2


def test_arms_selects_a_subset_in_the_declared_order(tmp_path):
    import torch

    config = _synthetic_config(tmp_path)
    record = compare.run_protocol(
        config, torch.device("cpu"), tmp_path / "runs", arms=["mha-rope"]
    )
    assert [a["name"] for a in record["arms"]] == ["mha-rope"]
    # the selection follows `ARMS`, not the order the caller named them in
    selected = compare.select_arms(["mqa", "mha-rope"])
    assert [a["name"] for a in selected] == ["mha-rope", "mqa"]


def test_a_subset_the_schema_does_not_admit_is_rejected_before_training(tmp_path):
    """Only all six or `mha-rope` alone make a valid record; three arms would train for
    real and then fail validation."""
    import pytest
    import torch

    config = _synthetic_config(tmp_path)
    # One arm is admitted only when it is `mha-rope`, so a lone `mqa` is a subset too.
    for arms in (["mha-rope", "gqa-2", "mqa"], ["mqa"]):
        with pytest.raises(ValueError, match="mha-rope"):
            compare.run_protocol(config, torch.device("cpu"), tmp_path / "runs", arms=arms)
        assert not (tmp_path / "runs").exists()


def test_the_single_arm_record_carries_no_comparisons(tmp_path):
    import torch

    config = _synthetic_config(tmp_path)
    record = compare.run_protocol(
        config, torch.device("cpu"), tmp_path / "runs", arms=["mha-rope"]
    )
    assert "comparisons" not in record


def test_an_unknown_arm_name_is_rejected_rather_than_silently_skipped(tmp_path):
    """A typo that silently produced an empty record would write a file with no arms."""
    import pytest
    import torch

    config = _synthetic_config(tmp_path)
    with pytest.raises(ValueError, match="unknown arm 'typo'"):
        compare.run_protocol(
            config, torch.device("cpu"), tmp_path / "runs", arms=["mha-rope", "typo"]
        )
    # rejected before anything trains
    assert not (tmp_path / "runs").exists()


def test_the_protocol_block_reports_only_the_arms_that_ran(tmp_path):
    """`protocol.arms` is what a reader uses to know what the record covers; leaving the
    full six there while running one makes the record claim work it did not do."""
    import torch

    config = _synthetic_config(tmp_path)
    record = compare.run_protocol(
        config, torch.device("cpu"), tmp_path / "runs", arms=["mha-rope"]
    )
    assert record["protocol"]["arms"] == [compare.ARMS[0]]


def test_the_single_arm_plot_is_one_panel_and_the_six_arm_plot_three(tmp_path):
    """A one-arm record has no `gqa-2` to look up, and three one-line panels would read
    as three comparisons. Each panel is five inches wide, so the width counts them."""
    import matplotlib.image

    losses = [[1, 4.0], [2, 3.5]]
    one = tmp_path / "one.png"
    six = tmp_path / "six.png"
    compare._plot_comparisons([{"name": "mha-rope", "losses": losses}], one)
    compare._plot_comparisons(
        [{"name": arm["name"], "losses": losses} for arm in compare.ARMS], six
    )
    one_width = matplotlib.image.imread(one).shape[1]
    assert matplotlib.image.imread(six).shape[1] == 3 * one_width


SHA = "0" * 64


def _record(names, comparisons=True) -> dict:
    """A record of the schema's shape for the named arms, without training anything."""
    declared = {arm["name"]: arm for arm in compare.ARMS}
    record = {
        "schema_version": 1,
        "protocol": {
            "id": "w03-compare", "version": 1, "dtype": "fp32",
            "backend": "torch-sdpa-default-dispatch",
            "kv_cache_batch_size": 1, "kv_cache_bytes_per_value": 2,
            "arms": [declared[name] for name in names],
            "steps_per_arm": 2, "batch_size": 8, "sequence_length": 32,
            "log_interval": 1,
        },
        "config": {},
        "config_fingerprint": SHA,
        "data": {"tokens_path": "tokens.npy", "tokens_sha256": SHA},
        "environment": {
            "torch": "2", "cuda": None, "device_name": "cpu", "python": "3",
            "hostname": "host",
        },
        "arms": [
            {
                "name": name,
                "config_fingerprint": SHA,
                "analytic": {
                    "parameters": 1,
                    "projection_parameters_per_layer": {"qo": 1, "kv": 1},
                    "kv_cache_bytes": 1,
                },
                "losses": [[1, 4.0]],
                "wall_clock_s": 1.0,
                "tokens_per_s": 1.0,
            }
            for name in names
        ],
        "plot": {"path": "comparison.png", "sha256": SHA},
    }
    if comparisons:
        record["comparisons"] = {"heads": "h", "kv_heads": "k", "position": "p"}
    return record


def _is_valid(record) -> bool:
    import json

    import jsonschema

    schema = json.loads(compare.SCHEMA_PATH.read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema).is_valid(record)


SIX = [arm["name"] for arm in compare.ARMS]


def test_the_schema_admits_the_six_arm_record_and_the_single_arm_record():
    assert _is_valid(_record(SIX))
    assert _is_valid(_record(["mha-rope"], comparisons=False))


def _broken(names, comparisons, change):
    """A valid record with one field moved, so each case is rejected by one constraint."""
    import copy

    record = copy.deepcopy(_record(names, comparisons))
    change(record)
    return record


def test_the_schema_rejects_every_shape_between_the_two():
    assert not _is_valid(_record(SIX, comparisons=False))
    assert not _is_valid(_record(["mha-rope"], comparisons=True))
    assert not _is_valid(_record(["mha-rope", "gqa-2", "mqa"], comparisons=True))
    assert not _is_valid(_record(["mha-rope", "gqa-2", "mqa"], comparisons=False))
    assert not _is_valid(_record(["mqa"], comparisons=False))
    # `protocol.arms` and `arms` are pinned separately and a valid record keeps them equal;
    # each change below breaks exactly one away from the other.
    six = [
        # protocol declares an arm shape the protocol does not have
        lambda r: r["protocol"]["arms"][1].update(n_kv_heads=3),
        # the run arms are out of the declared order
        lambda r: r["arms"].reverse(),
        # a seventh run arm beyond the six declared
        lambda r: r["arms"].append(dict(r["arms"][0])),
    ]
    single = [
        lambda r: r["protocol"]["arms"][0].update(n_kv_heads=1),
        lambda r: r["arms"].__setitem__(0, dict(r["arms"][0], name="mqa")),
        lambda r: r["arms"].append(dict(r["arms"][0])),
    ]
    for change in six:
        assert not _is_valid(_broken(SIX, True, change))
    for change in single:
        assert not _is_valid(_broken(["mha-rope"], False, change))


def test_a_cpu_run_of_the_single_arm_writes_a_schema_valid_record(tmp_path):
    import json

    from llm_engineering.utils.config import save_config

    config = _synthetic_config(tmp_path)
    config_path = tmp_path / "synthetic.yaml"
    save_config(config, config_path)
    out = tmp_path / "evidence"

    assert compare.main([
        "--config", str(config_path),
        "--device", "cpu",
        "--out", str(out),
        "--runs-dir", str(tmp_path / "runs"),
        "--arms", "mha-rope",
    ]) == 0

    record = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    assert _is_valid(record)
    assert "comparisons" not in record
    assert [arm["name"] for arm in record["arms"]] == ["mha-rope"]
    assert record["protocol"]["arms"] == [compare.ARMS[0]]
    assert sorted(path.name for path in out.iterdir()) == [
        "comparison.png", "config.yaml", "experiment.json"
    ]


def test_the_six_arm_record_waits_for_the_comparisons_and_the_single_arm_one_does_not(
    tmp_path, monkeypatch, capsys
):
    """No six-arm record while a comparison is `None`; `--finish` writes it, training nothing.

    `run_protocol` is replaced by records of the schema's shape, so this needs no model.
    """
    import copy
    import json

    import pytest

    from llm_engineering.utils.config import save_config

    config_path = tmp_path / "synthetic.yaml"
    save_config(_synthetic_config(tmp_path), config_path)
    out, runs = tmp_path / "evidence", tmp_path / "runs"
    runs.mkdir()
    six = _record(SIX)
    six["comparisons"] = {"heads": None, "kv_heads": None, "position": None}
    del six["plot"]
    for name in COMPARISON_NAMES:
        monkeypatch.setattr(compare, name, None)
    monkeypatch.setattr(compare, "run_protocol", lambda *args: copy.deepcopy(six))
    arguments = ["--config", str(config_path), "--out", str(out), "--runs-dir", str(runs)]

    assert compare.main(arguments) == 1
    printed = capsys.readouterr().out
    assert all(name in printed for name in COMPARISON_NAMES)
    assert all(arm in printed for arm in SIX)
    assert sorted(path.name for path in out.iterdir()) == ["comparison.png", "config.yaml"]
    pending = runs / compare.PENDING_RECORD_NAME
    finish = ["--finish", str(pending), "--out", str(out)]
    assert compare.main(finish) == 1  # still nothing to write
    assert not (out / "experiment.json").exists()

    for name in COMPARISON_NAMES:
        monkeypatch.setattr(compare, name, f"Written: {name}")
    # `--finish` writes only next to the plot the stopped run drew.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(SystemExit) as stopped:
        compare.main(["--finish", str(pending), "--out", str(elsewhere)])
    assert stopped.value.code == 2
    assert not (elsewhere / "experiment.json").exists()
    assert compare.main(finish) == 0
    record = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    assert _is_valid(record)
    assert record["comparisons"] == {
        "heads": "Written: HEADS_COMPARISON",
        "kv_heads": "Written: KV_HEADS_COMPARISON",
        "position": "Written: POSITION_COMPARISON",
    }

    # The single-arm record compares nothing, so `None` comparisons never hold it back.
    for name in COMPARISON_NAMES:
        monkeypatch.setattr(compare, name, None)
    single = _record(["mha-rope"], comparisons=False)
    del single["plot"]
    monkeypatch.setattr(compare, "run_protocol", lambda *args: copy.deepcopy(single))
    single_out = tmp_path / "chinchilla"
    assert compare.main(
        ["--config", str(config_path), "--out", str(single_out), "--runs-dir", str(runs),
         "--arms", "mha-rope"]
    ) == 0
    assert _is_valid(json.loads((single_out / "experiment.json").read_text("utf-8")))


def _budget_records():
    """The sweep's six-arm record and the Chinchilla single-arm record, at different
    step counts and different tokens per step, so steps and tokens cannot coincide."""
    sweep = _record(SIX)
    sweep["protocol"].update(steps_per_arm=4, batch_size=8, sequence_length=32)
    sweep["arms"][0]["losses"] = [[2, 4.0], [4, 3.5]]
    sweep["arms"][0]["analytic"]["parameters"] = 64
    chinchilla = _record(["mha-rope"], comparisons=False)
    chinchilla["protocol"].update(steps_per_arm=30, batch_size=4, sequence_length=16)
    chinchilla["arms"][0]["losses"] = [[10, 3.8], [20, 3.2], [30, 3.0]]
    chinchilla["arms"][0]["analytic"]["parameters"] = 64
    return sweep, chinchilla


def _drawn_budget_lines(monkeypatch, tmp_path, sweep, chinchilla):
    """Draw the budget panel and return its lines, keeping the figure open to read them."""
    figures = []
    monkeypatch.setattr(compare.plt, "close", figures.append)
    compare.plot_budget(sweep, chinchilla, tmp_path / "budget.png")
    assert (tmp_path / "budget.png").stat().st_size > 0
    (figure,) = figures
    (axis,) = figure.axes
    assert axis.get_xscale() == "log"
    assert axis.get_xlabel() == "tokens"
    assert axis.get_title() == "mha-rope (64 parameters) at two budgets"
    return axis.get_lines()


def test_the_budget_panel_draws_loss_against_tokens_not_steps(monkeypatch, tmp_path):
    """The two runs train different step counts, so only tokens put them on one axis."""
    sweep, chinchilla = _budget_records()
    lines = _drawn_budget_lines(monkeypatch, tmp_path, sweep, chinchilla)

    assert [list(line.get_xdata()) for line in lines] == [
        [2 * 8 * 32, 4 * 8 * 32],
        [10 * 4 * 16, 20 * 4 * 16, 30 * 4 * 16],
    ]
    assert [list(line.get_ydata()) for line in lines] == [[4.0, 3.5], [3.8, 3.2, 3.0]]


def test_the_budget_panel_has_one_line_per_record_labelled_by_its_budget(
    monkeypatch, tmp_path
):
    sweep, chinchilla = _budget_records()
    lines = _drawn_budget_lines(monkeypatch, tmp_path, sweep, chinchilla)

    assert len(lines) == 2
    # 4 * 8 * 32 / 64 = 16 and 30 * 4 * 16 / 64 = 30 tokens per parameter
    assert [line.get_label() for line in lines] == [
        "4 steps, 16.0 tokens/parameter",
        "30 steps, 30.0 tokens/parameter",
    ]


def test_the_budget_panel_rejects_its_records_in_the_wrong_order(tmp_path):
    import pytest

    sweep, chinchilla = _budget_records()
    for first, second in ((chinchilla, sweep), (sweep, sweep), (chinchilla, chinchilla)):
        with pytest.raises(ValueError, match="six-arm"):
            compare.plot_budget(first, second, tmp_path / "budget.png")
        assert not (tmp_path / "budget.png").exists()


def test_plot_budget_mode_writes_the_panel_and_trains_nothing(tmp_path):
    import json

    sweep, chinchilla = _budget_records()
    sweep_path = tmp_path / "sweep.json"
    chinchilla_path = tmp_path / "chinchilla.json"
    sweep_path.write_text(json.dumps(sweep), encoding="utf-8")
    chinchilla_path.write_text(json.dumps(chinchilla), encoding="utf-8")
    out = tmp_path / "evidence"

    assert compare.main([
        "--plot-budget", str(sweep_path), str(chinchilla_path),
        "--out", str(out),
        "--runs-dir", str(tmp_path / "runs"),
    ]) == 0

    assert sorted(path.name for path in out.iterdir()) == ["budget.png"]
    assert not (tmp_path / "runs").exists()


def test_training_still_requires_a_config():
    import pytest

    with pytest.raises(SystemExit):
        compare.main(["--out", "unused"])
