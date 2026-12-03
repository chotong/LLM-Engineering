"""Tests for the atomic checkpoint write and its read-back."""

from __future__ import annotations

import pickle
from fractions import Fraction

import pytest
import torch

from llm_engineering.utils.checkpoint import load_checkpoint, save_checkpoint


def test_save_checkpoint_writes_a_loadable_file_and_leaves_no_temporary(tmp_path):
    path = tmp_path / "checkpoint.pt"
    save_checkpoint({"step": 3, "weight": torch.ones(2)}, path)

    state = torch.load(path, weights_only=True)
    assert state["step"] == 3
    assert torch.equal(state["weight"], torch.ones(2))
    assert list(tmp_path.iterdir()) == [path]


def test_save_checkpoint_replaces_an_existing_file(tmp_path):
    path = tmp_path / "checkpoint.pt"
    save_checkpoint({"step": 1}, path)
    save_checkpoint({"step": 2}, path)
    assert torch.load(path, weights_only=True)["step"] == 2


def test_load_checkpoint_returns_what_save_checkpoint_wrote(tmp_path):
    model = torch.nn.Linear(3, 2)
    state = {"model": model.state_dict(), "step": 12, "samples_seen": 384}
    save_checkpoint(state, tmp_path / "checkpoint.pt")
    loaded = load_checkpoint(tmp_path / "checkpoint.pt")
    assert (loaded["step"], loaded["samples_seen"]) == (12, 384)
    torch.testing.assert_close(loaded["model"]["weight"], model.weight)
    assert not (tmp_path / "checkpoint.tmp").exists()


def test_load_checkpoint_places_tensors_on_map_location(tmp_path):
    save_checkpoint({"weight": torch.ones(2)}, tmp_path / "checkpoint.pt")
    assert load_checkpoint(tmp_path / "checkpoint.pt", map_location="meta")["weight"].is_meta


def test_load_checkpoint_refuses_a_file_that_would_run_arbitrary_pickled_code(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"step": 3, "note": Fraction(1, 3)}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path)
