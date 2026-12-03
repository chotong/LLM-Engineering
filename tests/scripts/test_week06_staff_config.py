"""The Week 6 staff memory-model config: its size and the state it predicts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

from llm_engineering.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "exercises/week-06" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_staff_config_has_the_designed_size_and_predicted_state():
    config = load_config(ROOT / "configs/week-06.yaml")
    harness = _load("w06_harness", "harness.py")
    compare = _load("w06_compare", "compare.py")
    n_params = harness.parameter_count(config.model)
    assert n_params == pytest.approx(578.8e6, rel=0.005)
    for strategy, gigabytes in (("ddp", 9.26), ("zero1", 5.79), ("fsdp2", 2.32)):
        total = sum(compare.predicted_state_bytes(strategy, n_params, 4).values())
        assert total / 1e9 == pytest.approx(gigabytes, abs=0.02), strategy
