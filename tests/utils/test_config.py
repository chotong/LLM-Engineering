"""Tests for the course configuration boundary."""

from __future__ import annotations

from dataclasses import asdict, fields
import re

import pytest
import yaml

from llm_engineering.utils.config import (
    ExperimentConfig,
    ModelConfig,
    config_fingerprint,
    load_config,
    save_config,
)


CONFIG_NAMES = (
    "base.yaml",
    "debug.yaml",
    "week-02.yaml",
    "week-03.yaml",
    "week-03-chinchilla.yaml",
    "week-04.yaml",
    "week-04-debug.yaml",
    "week-05.yaml",
    "week-05-hot.yaml",
    "week-05-debug.yaml",
    "week-05-hot-debug.yaml",
    "week-06.yaml",
    "week-06-debug.yaml",
)


@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_every_shipped_config_round_trips_through_save_and_load(name, configs_dir, tmp_path):
    original = load_config(configs_dir / name)
    copied = tmp_path / name
    save_config(original, copied)
    assert load_config(copied) == original
    assert config_fingerprint(load_config(copied)) == config_fingerprint(original)


def test_model_defaults_resolve_d_ff_and_n_kv_heads():
    model = ModelConfig()
    assert model.d_ff == 3 * model.d_model
    assert model.n_kv_heads == model.n_heads


def test_model_defaults_are_the_week_three_multi_head_rope_base():
    model = ModelConfig()
    assert model.n_heads == 4
    assert model.n_layers == 8
    assert model.pos_encoding == "rope"
    assert (
        model.architecture_recipe_revision
        == "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"
    )


def test_head_dim_is_derived_and_stays_out_of_the_fingerprint():
    model = ModelConfig(d_model=512, n_heads=4)
    assert model.head_dim == 128
    assert ModelConfig(d_model=256, n_heads=8).head_dim == 32
    assert ModelConfig(d_model=512, n_heads=4, n_kv_heads=2).head_dim == 128
    assert "head_dim" not in {entry.name for entry in fields(ModelConfig)}
    assert "head_dim" not in asdict(model)


def test_grouped_kv_heads_and_an_odd_head_dim_without_rope_are_accepted(tmp_path):
    path = tmp_path / "valid.yaml"
    path.write_text("model:\n  n_heads: 4\n  n_kv_heads: 2\n", encoding="utf-8")
    assert load_config(path).model.n_kv_heads == 2
    path.write_text(
        "model:\n  d_model: 12\n  n_heads: 4\n  pos_encoding: sinusoidal\n",
        encoding="utf-8",
    )
    assert load_config(path).model.head_dim == 3


def test_an_unknown_top_level_key_names_the_key_and_the_allowed_keys(tmp_path):
    path = tmp_path / "unknown.yaml"
    path.write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(ValueError) as failure:
        load_config(path)
    message = str(failure.value)
    assert "schema_version" in message
    assert "run_name" in message


def test_an_unknown_section_key_is_rejected(tmp_path):
    path = tmp_path / "unknown-section-key.yaml"
    path.write_text("model:\n  dropout: 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dropout"):
        load_config(path)


@pytest.mark.parametrize(
    ("payload", "expected"),
    (
        ("model:\n  d_model: 0\n", "model.d_model must be at least 1; got 0"),
        ("model:\n  d_model: 12\n  n_heads: 5\n", "must be divisible by"),
        (
            "model:\n  max_context_length: 16\ndata:\n  sequence_length: 32\n",
            "data.sequence_length (32) must not exceed model.max_context_length (16)",
        ),
        (
            "training:\n  max_steps: 4\nschedule:\n  warmup_steps: 8\n",
            "schedule.warmup_steps (8) must not exceed training.max_steps (4)",
        ),
        (
            "model:\n  n_heads: 4\n  n_kv_heads: 3\n",
            "model.n_heads (4) must be divisible by model.n_kv_heads (3)",
        ),
        ("model:\n  n_kv_heads: 0\n", "model.n_kv_heads must be at least 1; got 0"),
        (
            "model:\n  d_model: 12\n  n_heads: 4\n  pos_encoding: rope\n",
            "model.pos_encoding 'rope' needs an even head dimension; "
            "model.d_model // model.n_heads is 3",
        ),
    ),
)
def test_each_boundary_invariant_names_the_expected_value(payload, expected, tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(expected)):
        load_config(path)


def test_the_fingerprint_is_stable_across_loads_and_moves_with_any_field(configs_dir):
    first = load_config(configs_dir / "week-02.yaml")
    second = load_config(configs_dir / "week-02.yaml")
    assert config_fingerprint(first) == config_fingerprint(second)
    second.optimizer.lr = 1e-4
    assert config_fingerprint(first) != config_fingerprint(second)


def test_the_week_four_fields_default_to_the_week_three_behaviour():
    model = ModelConfig()
    assert model.attention == "mha"
    assert model.d_c is None and model.d_r is None
    assert model.sliding_window is None
    assert model.layer_types is None


@pytest.mark.parametrize(
    "body,message",
    [
        ("model:\n  sliding_window: 0\n", "model.sliding_window must be null or at least 1; got 0"),
        ("model:\n  attention: mla\n  d_r: 64\n", "model.attention 'mla' needs model.d_c at least 1; got None"),
        ("model:\n  attention: mla\n  d_c: 256\n  d_r: 63\n", "model.attention 'mla' needs an even model.d_r of at least 2; got 63"),
        ("model:\n  d_c: 256\n", "model.attention 'mha' does not use model.d_c or model.d_r"),
        ("model:\n  attention: mla\n  d_c: 256\n  d_r: 64\n  pos_encoding: nope\n", "model.attention 'mla' needs model.pos_encoding 'rope'; got nope"),
        ("model:\n  n_layers: 2\n  sliding_window: 4\n  layer_types: [sliding_attention]\n", "model.layer_types has 1 entries; model.n_layers is 2"),
        ("model:\n  n_layers: 2\n  sliding_window: 4\n  layer_types: [sliding_attention, global]\n", "model.layer_types allows 'sliding_attention' and 'full_attention'; got ['global']"),
        ("model:\n  n_layers: 2\n  layer_types: [sliding_attention, full_attention]\n", "model.layer_types has a 'sliding_attention' layer, so model.sliding_window must be set"),
        ("model:\n  n_layers: 2\n  sliding_window: 4\n  layer_types: [full_attention, full_attention]\n", "model.sliding_window is set, but model.layer_types has no 'sliding_attention' layer to use it"),
    ],
)
def test_each_week_four_boundary_invariant_names_the_expected_value(body, message, tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(message)):
        load_config(path)


def test_an_mla_config_resolves_and_keeps_its_widths(tmp_path):
    path = tmp_path / "mla.yaml"
    path.write_text("model:\n  attention: mla\n  d_c: 256\n  d_r: 64\n", encoding="utf-8")
    model = load_config(path).model
    assert model.attention == "mla"
    assert model.d_c == 256
    assert model.d_r == 64


def test_a_layer_types_config_resolves_and_round_trips(tmp_path):
    path = tmp_path / "interleaved.yaml"
    path.write_text(
        "model:\n  n_layers: 4\n  sliding_window: 64\n"
        "  layer_types: [sliding_attention, sliding_attention, sliding_attention, full_attention]\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.model.layer_types == ["sliding_attention"] * 3 + ["full_attention"]
    save_config(config, tmp_path / "saved.yaml")
    assert load_config(tmp_path / "saved.yaml") == config


def test_the_week_five_fields_default_to_the_week_two_to_four_loop():
    """Every Week 5 field defaults to what Weeks 2-4 ran: fp32, unscaled, unclipped, cosine AdamW."""
    config = ExperimentConfig()
    optimizer, schedule, training = config.optimizer, config.schedule, config.training
    assert optimizer.name == "adamw"
    assert optimizer.betas == [0.9, 0.999]
    assert optimizer.eps == 1e-8
    assert (optimizer.momentum, optimizer.ns_steps, optimizer.update_rms_scale) == (None, None, None)
    assert schedule.schedule == "cosine"
    assert (schedule.decay_start_frac, schedule.min_lr_frac) == (None, None)
    assert training.precision == "fp32"
    assert training.loss_scale == "none"
    assert training.grad_clip is None
    assert training.z_loss_weight == 0.0
    assert training.checkpoint_interval is None
    assert (training.spike_window, training.spike_sigma) == (128, 6.0)
    assert config.model.qk_norm is False


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("optimizer:\n  name: sgd\n", "optimizer.name must be one of ['adamw', 'muon']; got 'sgd'"),
        ("schedule:\n  schedule: linear\n", "schedule.schedule must be one of ['cosine', 'wsd']; got 'linear'"),
        ("training:\n  precision: bf61\n", "training.precision must be one of ['fp32', 'bf16', 'fp16']; got 'bf61'"),
        ("training:\n  precision: fp16\n  loss_scale: auto\n", "training.loss_scale must be one of ['none', 'static', 'dynamic']; got 'auto'"),
        ("optimizer:\n  name: muon\n  momentum: 0.95\n", "optimizer.name 'muon' needs optimizer.ns_steps, optimizer.update_rms_scale"),
        ("optimizer:\n  momentum: 0.95\n", "optimizer.name 'adamw' does not use optimizer.momentum; remove it or set optimizer.name to 'muon'"),
        ("optimizer:\n  betas: [0.9]\n", "optimizer.betas needs two values; got [0.9]"),
        ("schedule:\n  schedule: wsd\n  decay_start_frac: 0.9\n", "schedule.schedule 'wsd' needs schedule.decay_start_frac and schedule.min_lr_frac"),
        ("schedule:\n  schedule: wsd\n  decay_start_frac: 0.0\n  min_lr_frac: 0.0\n", "schedule.decay_start_frac must be in (0, 1]; got 0.0"),
        ("schedule:\n  schedule: wsd\n  decay_start_frac: 1.0\n  min_lr_frac: 1.5\n", "schedule.min_lr_frac must be in [0, 1]; got 1.5"),
        ("schedule:\n  min_lr_frac: 0.0\n", "schedule.schedule 'cosine' does not use schedule.min_lr_frac; remove it or set schedule.schedule to 'wsd'"),
        ("training:\n  loss_scale: dynamic\n", "training.loss_scale 'dynamic' needs training.precision 'fp16'; got 'fp32'"),
        ("training:\n  grad_clip: 0.0\n", "training.grad_clip must be null or positive; got 0.0"),
        ("training:\n  checkpoint_interval: 0\n", "training.checkpoint_interval must be null or at least 1; got 0"),
        ("training:\n  spike_window: 1\n", "training.spike_window must be at least 2; got 1"),
        ("training:\n  precision: bf16\n  loss_scale: static\n", "training.loss_scale 'static' needs training.precision 'fp16'; got 'bf16'"),
        ("schedule:\n  decay_start_frac: 0.9\n  min_lr_frac: 0.0\n", "schedule.schedule 'cosine' does not use schedule.decay_start_frac, schedule.min_lr_frac; remove them or set schedule.schedule to 'wsd'"),
        ("optimizer:\n  betas: 0.95\n", "optimizer.betas needs two values; got 0.95"),
    ],
)
def test_each_week_five_boundary_invariant_names_the_expected_value(yaml_text, message, tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(message)):
        load_config(path)


def test_a_muon_wsd_fp16_config_loads(tmp_path):
    path = tmp_path / "week5.yaml"
    path.write_text(
        "optimizer:\n  name: muon\n  momentum: 0.95\n  ns_steps: 5\n  update_rms_scale: 0.2\n"
        "schedule:\n  schedule: wsd\n  decay_start_frac: 1.0\n  min_lr_frac: 0.0\n"
        "training:\n  precision: fp16\n  loss_scale: dynamic\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert (config.optimizer.name, config.schedule.schedule, config.training.loss_scale) == (
        "muon", "wsd", "dynamic"
    )


def test_fp16_without_a_loss_scale_is_allowed_because_it_is_the_failure_to_study(tmp_path):
    path = tmp_path / "fp16.yaml"
    path.write_text("training:\n  precision: fp16\n", encoding="utf-8")
    assert load_config(path).training.loss_scale == "none"


def _differing_keys(first, second):
    a, b = asdict(first), asdict(second)
    keys = {"run_name"} if a["run_name"] != b["run_name"] else set()
    for section in ("model", "data", "training", "optimizer", "schedule", "rng"):
        keys |= {name for name in a[section] if a[section][name] != b[section][name]}
    return keys


HOT_KEYS = {"run_name", "lr", "max_steps", "log_interval", "warmup_steps", "checkpoint_interval"}


def test_the_hot_config_is_the_week_five_config_but_for_the_hot_arm_s_six_keys(configs_dir):
    """load_config has no inheritance: a key the hot file forgot would silently fall back to the
    Weeks 2-4 default (fp32, unclipped) and still load."""
    assert _differing_keys(load_config(configs_dir / "week-05.yaml"),
                           load_config(configs_dir / "week-05-hot.yaml")) == HOT_KEYS


def test_the_debug_hot_config_differs_from_its_base_only_in_the_hot_keys(configs_dir):
    differing = _differing_keys(load_config(configs_dir / "week-05-debug.yaml"),
                                load_config(configs_dir / "week-05-hot-debug.yaml"))
    assert {"lr", "max_steps", "checkpoint_interval"} <= differing <= HOT_KEYS


# Week 6: the distributed section. These fingerprints were measured on origin/main at cd07a6ad,
# before the section existed. A config that does not distribute must keep its identity, or
# every stored record stops matching its config. Only the configs a release ships are pinned
# here; the two that ship in none are pinned in
# `tests/scripts/test_unshipped_config_fingerprints.py`.
FINGERPRINTS_BEFORE_WEEK_6 = {
    "base.yaml": "03b312058c4ec54e162ab63f049e4ab49e86f13b198ad9535385df6895afa42a",
    "debug.yaml": "63478e58218d75de44c844d3d05d101582e30079118b02bf0c54b0154833b959",
    "week-02.yaml": "14d2ec3b4d8580ef77bd925abf23e7423f87649e34b91433e66c27a518973f69",
    "week-03-chinchilla.yaml": "c1a07fc0e2ae6bf521ed3987b8deaef1be4f7facdfd1b4bbd6f69d192a7bf702",
    "week-03.yaml": "d24597023e7578e75a4c4103fbd51c8e1f2ae353a4292abb3c13af203704c053",
    "week-04-debug.yaml": "c9c936b87ef1f7ff6c7a95a1e442ff464d923c41a8e719b64991724aac60d31f",
    "week-04.yaml": "6a3d2a987e411b5e6a816b481de8a394c50180766a7af29f3db697d0bc279b84",
    "week-05-debug.yaml": "7cebc0534425626f8e52891dc36dbea6b15f33d68dbc69d39b446a588a0a6ae2",
    "week-05-hot-debug.yaml": "d4c8d08580210096fcb8e347ef284620de705da74bf087acd78d8a022d014586",
    "week-05-hot.yaml": "fa56a064896620f14d62ec9d358a03bb26bee5dfa58e9d45dc50b37d0591e13b",
    "week-05.yaml": "d8c52a9a46ebaf66e30a4adeb8ee96da76544a29aba77d4d3a37101e555a8223",
}


@pytest.mark.parametrize("name", sorted(FINGERPRINTS_BEFORE_WEEK_6))
def test_a_config_that_does_not_distribute_keeps_its_fingerprint(name, configs_dir):
    assert config_fingerprint(load_config(configs_dir / name)) == FINGERPRINTS_BEFORE_WEEK_6[name]


def test_a_config_that_does_not_distribute_writes_no_distributed_section(tmp_path, configs_dir):
    save_config(load_config(configs_dir / "week-05.yaml"), tmp_path / "config.yaml")
    assert "distributed" not in yaml.safe_load((tmp_path / "config.yaml").read_text())


def test_a_distributed_config_round_trips_and_has_its_own_fingerprint(tmp_path, configs_dir):
    raw = yaml.safe_load((configs_dir / "week-06-debug.yaml").read_text())
    raw["distributed"] = {"strategy": "ddp", "bucket_size": 65536}
    path = tmp_path / "ddp.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_config(path)
    save_config(config, tmp_path / "again.yaml")
    assert load_config(tmp_path / "again.yaml") == config
    assert config_fingerprint(config) != config_fingerprint(load_config(configs_dir / "week-06-debug.yaml"))


MUON = {"name": "muon", "momentum": 0.95, "ns_steps": 5, "update_rms_scale": 0.2}


@pytest.mark.parametrize("sections, message", [
    ({"distributed": {"strategy": "zero1"}, "optimizer": MUON}, "muon"),
    ({"distributed": {"strategy": "fsdp2"}, "optimizer": MUON}, "muon"),
    ({"distributed": {"strategy": "zero1", "bucket_size": 1024}}, "bucket_size"),
    ({"distributed": {"bucket_size": 1024}}, "bucket_size"),
    ({"distributed": {"strategy": "ddp", "bucket_size": 0}}, "bucket_size"),
    ({"distributed": {"strategy": "ddp"}, "training": {"checkpoint_interval": 10}}, "checkpoint_interval"),
    ({"distributed": {"strategy": "tp"}}, "distributed.strategy"),
    ({"distributed": {"backend": "mpi"}}, "distributed.backend"),
])
def test_load_config_refuses_an_inconsistent_distributed_section(tmp_path, sections, message):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(sections))
    with pytest.raises(ValueError, match=message):
        load_config(path)


@pytest.mark.parametrize("sections", [
    {"distributed": {"strategy": "ddp"}, "optimizer": MUON},
    {"distributed": {"strategy": "zero1", "backend": "gloo"}},
    {"distributed": {"strategy": "fsdp2", "backend": "nccl"}},
    {"distributed": {"strategy": "none", "backend": "gloo"}},
])
def test_load_config_accepts_a_consistent_distributed_section(tmp_path, sections):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(sections))
    assert load_config(path).distributed.strategy == sections["distributed"]["strategy"]
