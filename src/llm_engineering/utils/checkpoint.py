"""Checkpoint writing and reading: a temporary file plus one atomic rename, and the
load that resumes from it."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    """Write `state` to `path` atomically, so a killed job leaves no half file."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Read back what `save_checkpoint` wrote, with its tensors on `map_location`."""
    return torch.load(Path(path), map_location=map_location, weights_only=True)
