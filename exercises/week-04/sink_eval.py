#!/usr/bin/env python3
"""Week 4 attention-sink evaluation: fixed-window perplexity, with and without the sinks.

StreamingLLM's observation is that a rolling window which evicts the first few positions
degrades sharply, and that keeping those positions restores most of the loss. This evaluates
the same intervention as a pair of masks over one fixed slice: the window alone, and the
window plus the supplied sink positions. A third, plain causal mask gives the full-context
reference both are read against: what the model scores on the slice with no window at all.
Nothing is evicted and nothing is cached — the mask is what decides which keys a query may
read.

The trace, the slice, the window and the sink positions all come from the course asset. They
are not arguments: the comparison is only meaningful against the run the trace was recorded
from.

Positions stay absolute across the slice, so a late query attending a retained sink sees a
large positional offset. StreamingLLM re-indexes positions within the retained set instead;
this does not, which bounds what the two numbers say.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llm_engineering.model.attention import causal_mask


TRACE_NAME = "sink-trace.json"
# What the evaluation and the experiment record read; the builder writes more than this.
REQUIRED_KEYS = (
    "asset_id",
    "window",
    "sink_positions",
    "checkpoint",
    "checkpoint_sha256",
    "slice",
    "slice_sha256",
    # `compare.py` rebuilds the sink model from this, and it does so only after all 24
    # measured points. Demanding it here turns a lost GPU run into a load-time error.
    "config",
)


def load_trace(asset_dir: Path) -> dict:
    """Read `sink-trace.json` and check its two sibling files against the declared digests.

    The trace names the checkpoint and the evaluation slice it was recorded from and carries
    the SHA-256 of each. A file whose bytes no longer hash to the declared value is not the
    asset the trace describes, and the three perplexities would say nothing about it.
    """
    asset_dir = Path(asset_dir)
    trace_path = asset_dir / TRACE_NAME
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_KEYS if key not in trace]
    if missing:
        raise ValueError(f"{trace_path}: trace is missing {', '.join(missing)}")
    for name_key, digest_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("slice", "slice_sha256"),
    ):
        path = asset_dir / trace[name_key]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != trace[digest_key]:
            raise ValueError(
                f"{path}: sha256 is {digest}, but {TRACE_NAME} declares "
                f"{trace[digest_key]}; re-fetch the course asset"
            )
    return trace


def sink_mask(valid: Tensor, window: int, sink_positions: Sequence[int]) -> Tensor:
    """The `[B, 1, S, S]` sliding-window mask widened by the retained sink columns.

    `True` means the query may read the key, as everywhere else in the course. Retaining a
    sink adds one whole key column back to every query that sits at or after it — that is
    the intervention — but adds nothing a query could not already have seen in time, and
    nothing from a padded position.
    """
    band = causal_mask(valid, window=window)
    if not sink_positions:
        return band
    seq_len = valid.shape[1]
    index = torch.arange(seq_len, device=valid.device)
    columns = torch.zeros(seq_len, dtype=torch.bool, device=valid.device)
    columns[list(sink_positions)] = True
    # Retained sinks widen the window; they never let a query read its own future.
    retained = columns[None, :] & (index[None, :] <= index[:, None])
    valid_pairs = (valid[:, None, :] & valid[:, :, None]).unsqueeze(1)   # [B, 1, S, S]
    return band | (retained[None, None] & valid_pairs)


def evaluate(
    model: nn.Module,
    slice_ids: Tensor,
    window: int,
    sink_positions: Sequence[int],
) -> dict:
    """Perplexity over the slice under the window alone, with the sinks, and with no window.

    `slice_ids` is the `S + 1` course window, so `S` positions are scored: each of the first
    `S` ids predicts its successor. The whole slice goes through the model once per mask, and
    the three forwards differ in nothing else.
    """
    device = next(model.parameters()).device
    inputs = slice_ids[:-1].unsqueeze(0).to(device)
    targets = slice_ids[1:].unsqueeze(0).to(device)
    valid = torch.ones_like(inputs, dtype=torch.bool)
    masks = {
        "window_only": sink_mask(valid, window, []),
        "with_sinks": sink_mask(valid, window, sink_positions),
        # The reference both are read against: the same slice with no window at all.
        "full_context": causal_mask(valid),
    }
    perplexities = {}
    with torch.no_grad():
        for name, mask in masks.items():
            logits = model(inputs, attn_mask=mask)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
            )
            perplexities[name] = torch.exp(loss).item()
    return perplexities
