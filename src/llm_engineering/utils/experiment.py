"""Helpers every week's experiment harness uses: a file's digest, a schema-checked record, the machine a run used."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import platform
import socket

import jsonschema
import torch


def environment(device) -> dict:
    """The software and the device an arm trained on."""
    device = torch.device(device)
    cuda = device.type == "cuda"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "device_name": torch.cuda.get_device_name(device) if cuda else None,
        "hostname": socket.gethostname(),
    }


def digest(path) -> str:
    """The SHA-256 of the file at `path`, as the record pins each plot."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finite(value):
    """JSON has no NaN or infinity: a diverged arm's non-finite numbers are written as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return value


def write_record(record: dict, path, schema_path) -> None:
    """Validate `record` against the schema at `schema_path`, then write it to `path`."""
    record = _finite(record)
    jsonschema.validate(record, json.loads(Path(schema_path).read_text(encoding="utf-8")))
    Path(path).write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
