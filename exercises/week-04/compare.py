#!/usr/bin/env python3
"""Week 4 comparison protocol `w04-attention` version 3.

Six arms — multi-head, grouped-query at four KV heads, and latent attention, each dense and
each at a sliding window — measured against all four scaled-dot-product backends, for 24
points over three model constructions. Nothing trains: every point is a forward pass over a
whole sequence (a prefill), so what the protocol compares is what an attention shape costs to
run and to store. The model is wider than the course model, 2,048 instead of 512, so that its
matrix multiplications give the GPU enough work to fill it.

The analytic half below counts that cost from the configuration alone: what one token
occupies in one layer's cache, which is the number latent attention is chosen for, and
attention's FLOPs counted twice on purpose — the pairs the mask leaves valid, and the full
square a kernel multiplies when it cannot skip masked pairs — because the window's saving is
semantic until a kernel or an eviction policy realizes it. Those counts give each point a
position on the roofline and a bounded single-device MFU.

The measured half requests one backend per point, records the backend it got or the
refusal it raised, and times a warmed, synchronized run of forwards. A dense arm is forwarded
with no mask, so the backend applies causality itself and may skip the masked half of the
square; a windowed arm needs the band as an explicit mask, because SDPA has no window argument.

Three provided measurements put the 24 points in context. A large BF16 matrix multiplication
shows what fraction of the declared peak this device reaches at all. The fastest multi-head
point is run once more under `torch.compile`, which fuses the elementwise work between the
matrix multiplications. And a decode step — one new query per sequence against a cache — is
timed for each kind of attention at several cache lengths, because decoding is where the
stored cache is read, and so where its size costs time.

The peaks are arguments and never constants: MFU is only meaningful against the peak of
the device the run actually used, at the precision the run actually used.

The record also carries the attention-sink comparison — the window alone, with the sinks, and
the full context, plus two controls and a sweep over windows — read from the course asset
under `--asset-dir`; without that asset the section keeps its shape and says why it is empty.
`protocol.dtype` is the precision of the measurement points. The sink perplexities are
not measurements of the device and are computed at the model's own precision, because
autocasting a quality number to match a cost number would only add noise to it.

You write the analytic cost model (`attention_parameters`, `stored_cache_elements`,
`forward_matmul_flops`, `traffic_bytes_per_token`), the `roofline` arithmetic, and the
measurement of one point (`measure_arm`). Everything else is provided: it builds each arm's
configuration, runs the 24 points, the three context measurements and the sink comparison,
assembles and validates the record, draws the plot, and prints a summary of your numbers.
Read it, but do not change it.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import random
import socket
import sys
import time

import jsonschema
import matplotlib
matplotlib.use("Agg")  # write PNGs on a headless compute node
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from llm_engineering.model.attention import causal_mask
from llm_engineering.model.transformer import Transformer
from llm_engineering.utils.config import (
    ExperimentConfig,
    ModelConfig,
    config_fingerprint,
    load_config,
    save_config,
)
from llm_engineering.utils.rng import set_seed

# Run as a script the directory is on sys.path; imported by path from a test it is not.
# Appended rather than prepended, so the exercise directory never shadows a stdlib or
# site-packages module for anything else the process imports afterwards.
sys.path.append(str(Path(__file__).resolve().parent))
import sink_eval


RECORD_NAME = "experiment.json"
PLOT_NAME = "comparison.png"
SCHEMA_PATH = Path(__file__).with_name("experiment-record.schema.json")
PROTOCOL_ID = "w04-attention"
PROTOCOL_VERSION = 3
# Week 2's warm-up count, and twice its timed count: a forward is cheap enough to repeat.
WARMUP_FORWARDS = 5
TIMED_FORWARDS = 20
# The window the six arms are compared at, a quarter of the measured sequence. The sink
# trace carries a window of its own, read from the asset by `sink_eval.load_trace`; the two
# are different quantities, and the trace's never appears here as a constant.
WINDOW = 1024
# Every point runs at bf16, and the traffic model counts the same two bytes a value.
BYTES_PER_VALUE = 2
TRAFFIC_MODEL = "weights-once-plus-stored-cache"
# Dense attention is counted against the dense hardware peak; a sparse peak would need the
# measured operation to satisfy the sparsity convention, and a masked square does not.
SPARSITY_CONVENTION = "dense"
# Which FLOP count `flops_per_token` carries: model FLOPs, the useful work. That is the dense
# total with its attention term counted over the pairs the mask leaves valid, so a kernel
# that multiplies masked pairs anyway gets no credit for them.
FLOP_CONVENTION = "dense-total-with-semantic-attention"
# The square BF16 matrix multiplication that shows what this device reaches at all.
CEILING_GEMM_SIZE = 8192
# The decode step: one new query per sequence, against caches of these lengths.
DECODE_BATCH = 8
DECODE_CACHE_LENGTHS = [8192, 32768, 131072]
# The windows the sink sweep evaluates, with and without the trace's sink positions.
SINK_SWEEP_WINDOWS = [64, 128, 256, 512]
# The seed the random-position control draws its positions under.
SINK_CONTROL_SEED = 0
# Recorded once, never benchmarked here: the two interfaces the week distinguishes.
# `window_tradeoff.py` is where FlexAttention is measured.
INTERFACES = {
    "sdpa": "backend dispatch: one kernel per call, chosen by shape, dtype and mask",
    "flex_attention": "a programmable score-and-mask interface: the mask is a function",
}
BACKENDS = ["MATH", "EFFICIENT_ATTENTION", "FLASH_ATTENTION", "CUDNN_ATTENTION"]
# Kind x window. The values are absolute, so an arm is the same model whichever
# configuration it is applied to; `name` is the arm's name in the record and the plot.
ARMS = [
    {"name": "mha-dense", "attention": "mha", "n_heads": 16, "n_kv_heads": 16,
     "d_c": None, "d_r": None, "window": None},
    {"name": "mha-window", "attention": "mha", "n_heads": 16, "n_kv_heads": 16,
     "d_c": None, "d_r": None, "window": WINDOW},
    {"name": "gqa4-dense", "attention": "mha", "n_heads": 16, "n_kv_heads": 4,
     "d_c": None, "d_r": None, "window": None},
    {"name": "gqa4-window", "attention": "mha", "n_heads": 16, "n_kv_heads": 4,
     "d_c": None, "d_r": None, "window": WINDOW},
    {"name": "mla-dense", "attention": "mla", "n_heads": 16, "n_kv_heads": None,
     "d_c": 512, "d_r": 64, "window": None},
    {"name": "mla-window", "attention": "mla", "n_heads": 16, "n_kv_heads": None,
     "d_c": 512, "d_r": 64, "window": WINDOW},
]
# The decode step's four forms: the cached keys and values of multi-head and grouped-query
# attention, and latent attention's cache read two ways, absorbed and unabsorbed.
DECODE_FORMS = [
    {"name": "mha", "arm": "mha-dense"},
    {"name": "gqa4", "arm": "gqa4-dense"},
    {"name": "mla-absorbed", "arm": "mla-dense"},
    {"name": "mla-unabsorbed", "arm": "mla-dense"},
]
# The two groups the plot keeps separate — what the model does, and what it costs — and the
# panels in each. The record reports this mapping, and the schema pins it as a constant.
GROUPS = {
    "semantic results": [
        "sink perplexity by window", "semantic against realized FLOPs",
    ],
    "resource measurements": [
        "stored cache elements", "peak allocated bytes", "prefill MFU",
        "decode step latency",
    ],
}
PANELS = tuple(GROUPS)


def attention_parameters(config: ModelConfig) -> int:
    """The attention projections in one layer, for the kind the configuration names.

    Multi-head and grouped-query attention hold the query and the output at `d_model**2`
    each and the key and the value at `d_model * head_dim * n_kv_heads` each, which is
    `4 * d_model**2` only when every head keeps its own key and value. Latent attention
    holds seven matrices instead — down to the latent, the two up-projections, the shared
    rotary key, the rotary query, the content query, and the output — so the
    `4 * d_model**2` shortcut cannot stand in for it.
    """
    if config.attention == "mla":
        heads = config.n_heads
        return (
            config.d_model * config.d_c
            + 2 * config.d_c * heads * config.head_dim
            + config.d_model * config.d_r
            + config.d_model * heads * config.d_r
            + config.d_model * heads * config.head_dim
            + config.d_model ** 2
        )
    return (
        2 * config.d_model ** 2
        + 2 * config.d_model * config.head_dim * config.n_kv_heads
    )


def stored_cache_elements(config: ModelConfig) -> int:
    """Values one token occupies in one layer's cache.

    Multi-head and grouped-query attention store a key and a value for every KV head,
    `2 * n_kv_heads * head_dim`, so grouping the heads is what shrinks the figure. Latent
    attention stores the compressed latent and the one shared rotary key instead,
    `d_c + d_r`, and the head count leaves the expression entirely.

    A sliding window does not appear here. Masking a key out does not free it: without an
    eviction policy the windowed and unwindowed points of one kind store the same values.
    """
    if config.attention == "mla":
        return config.d_c + config.d_r
    return 2 * config.n_kv_heads * config.head_dim


def forward_matmul_flops(
    config: ModelConfig, batch_size: int, seq_len: int, window: int | None = None
) -> dict[str, int]:
    """Forward matmul FLOPs by component, two FLOPs per multiply-add.

    Attention is counted twice, and the two counts answer different questions.
    `semantic_attention_flops` counts the query/key pairs the mask leaves valid,
    `sum(min(i + 1, w))` of them, which is the work the shape needs.
    `realized_attention_flops` counts the full `seq_len**2` square a kernel multiplies when it
    cannot skip masked pairs, which is the work the hardware does for an explicit mask. They
    differ even at `w = seq_len`, by the causal factor `(seq_len + 1) / (2 * seq_len)`, so the
    window's own sparsity — `semantic(w) / semantic(seq_len)` — is a separate ratio from the
    causal one, and the two are never multiplied into a single "sparsity".

    `total` follows the dense convention and carries `realized_attention_flops`, never the
    semantic count. The protocol takes model FLOPs from it by swapping the realized term for
    the semantic one. `window=None` means an unbounded causal mask, `w = seq_len`.
    """
    b, s, layers = batch_size, seq_len, config.n_layers
    d, d_ff, vocab = config.d_model, config.d_ff, config.vocab_size
    w = s if window is None else window
    in_window_pairs = sum(min(i + 1, w) for i in range(s))
    # Every attended pair costs one score and one weighted value. Latent attention scores
    # at the query width, which the shared rotary key widens by `d_r` per head; the value
    # it averages is `d_model` wide under either kind.
    score_width = (
        config.n_heads * (config.head_dim + config.d_r)
        if config.attention == "mla"
        else d
    )
    per_pair = 2 * b * layers * (score_width + d)
    components = {
        "projections": 2 * b * s * layers * attention_parameters(config),
        "semantic_attention_flops": per_pair * in_window_pairs,
        "realized_attention_flops": per_pair * s * s,
        "mlp": 4 * b * s * layers * d * d_ff,
        "vocab": 2 * b * s * vocab * d,
    }
    components["total"] = sum(
        value for name, value in components.items() if name != "semantic_attention_flops"
    )
    return components


def traffic_bytes_per_token(config: ModelConfig, seq_len: int) -> float:
    """Bytes one token moves across HBM under the `weights-once-plus-stored-cache` model.

    Each weight crosses HBM once for the whole sequence, so its share of one token is the
    weight bytes over `seq_len`; on top of that sits the token's own stored cache, which it
    writes in every layer. Both are BF16. The model is named in the record because the arithmetic intensity of a run means
    nothing without it: a model that reads every weight once per token, or one that counts
    activations, puts the same measurement somewhere else on the roofline.
    """
    weights = (
        config.n_layers
        * (attention_parameters(config) + 2 * config.d_model * config.d_ff)
        + config.vocab_size * config.d_model
    )
    if not config.tie_embeddings:
        weights += config.vocab_size * config.d_model
    cache = config.n_layers * stored_cache_elements(config)
    return BYTES_PER_VALUE * (weights / seq_len + cache)


def roofline(
    flops_per_token: float,
    traffic_bytes: float,
    tokens_per_s: float,
    peak_flops: float,
    peak_bandwidth: float,
) -> dict[str, float]:
    """Where a measured point sits on the roofline, and how much of the peak it reaches.

    `arithmetic_intensity_flops_per_byte` is the point's horizontal position and
    `ridge_flops_per_byte` is the device's, `peak_flops / peak_bandwidth`. The comparison
    between the two is the classification the week asks for: at or above the ridge the
    operation is compute-bound, below it bandwidth-bound. Both are recorded because the
    verdict is the pair, not either number — and the ridge belongs to the device, so a
    point measured against a different peak is a different classification.

    The two achieved rates are the measured throughput times the per-token counts. `mfu`
    is the achieved model FLOP/s over the matching theoretical peak — matching in
    precision and in the dense-or-sparse convention, which is why the peaks are passed in
    and never taken from a constant.
    """
    return {
        "arithmetic_intensity_flops_per_byte": flops_per_token / traffic_bytes,
        "ridge_flops_per_byte": peak_flops / peak_bandwidth,
        "achieved_flops_per_s": flops_per_token * tokens_per_s,
        "achieved_bandwidth_bytes_per_s": traffic_bytes * tokens_per_s,
        "mfu": flops_per_token * tokens_per_s / peak_flops,
    }


def arm_config(base: ExperimentConfig, arm: dict) -> ExperimentConfig:
    """A copy of `base` carrying one arm's shape, so the arms differ in nothing else.

    `n_kv_heads` is `None` under latent attention because there are no key/value heads left
    to count; `sliding_window` is `None` on the dense arms, which is an unbounded mask.
    """
    config = deepcopy(base)
    config.run_name = arm["name"]
    config.model.attention = arm["attention"]
    config.model.n_heads = arm["n_heads"]
    config.model.n_kv_heads = arm["n_kv_heads"]
    config.model.d_c = arm["d_c"]
    config.model.d_r = arm["d_r"]
    config.model.sliding_window = arm["window"]
    return config


def measure_arm(
    model: Transformer,
    inputs: torch.Tensor,
    mask: torch.Tensor | None,
    arm: dict,
    backend: str,
    device: torch.device,
) -> dict:
    """Request exactly one SDPA backend for one arm and record what came back.

    The forwards run under `no_grad` and `autocast`: the protocol's precision is `bf16`, and
    an autograd graph would inflate `peak_allocated_bytes`, which is one of the numbers this
    record exists to report. Timing brackets the timed forwards only, after the warm-up and
    inside the synchronized scope, so the measurement is of a warm device.

    A refusal is data. The requested backend is never retried into another one: the whole
    value of the record is that it says which backend served this shape and which would not,
    and a retry would quietly answer a different question.
    """
    batch_size, seq_len = inputs.shape
    try:
        with sdpa_kernel([getattr(SDPBackend, backend)]), torch.no_grad(), torch.autocast(
            device.type, dtype=torch.bfloat16
        ):
            for _ in range(WARMUP_FORWARDS):
                model(inputs, attn_mask=mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            for _ in range(TIMED_FORWARDS):
                model(inputs, attn_mask=mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
    except RuntimeError as error:
        return {
            "arm": arm["name"],
            "requested_backend": backend,
            "selected_backend": None,
            "failure": str(error),
            "reason": "backend_refused",
            "latency_s": None,
            "tokens_per_s": None,
            "peak_allocated_bytes": None,
        }

    measured = {
        "arm": arm["name"],
        "requested_backend": backend,
        "selected_backend": backend,
        "failure": None,
        "latency_s": elapsed / TIMED_FORWARDS,
        "tokens_per_s": TIMED_FORWARDS * batch_size * seq_len / elapsed,
        "peak_allocated_bytes": None,
    }
    if device.type == "cuda":
        measured["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    else:
        # Latency is real on a CPU; the allocator figure and the device-relative rates are
        # not, and saying so is more useful than reporting a number that means nothing.
        measured["reason"] = "cuda_unavailable"
    return measured


def _roofline_section(
    flops_per_token: float, traffic_bytes: float, tokens_per_s: float | None, peak: dict
) -> dict:
    """One point's roofline block: the analytic position always, the rates when measured.

    The arithmetic intensity needs neither a measurement nor a device peak, so every point
    carries it — a refused point included, since where the shape *would* sit is exactly what
    the refusal leaves unanswered. The ridge needs the peaks but not a measurement, so a
    refused point on a device run carries it too and stays classifiable; a CPU run has no
    peaks and records it `null`. The achieved rates and the MFU need both, which is why a
    CPU run records them as `null`.
    """
    section = {
        "flop_convention": FLOP_CONVENTION,
        "flops_per_token": flops_per_token,
        "traffic_bytes_per_token": traffic_bytes,
        "arithmetic_intensity_flops_per_byte": flops_per_token / traffic_bytes,
        "ridge_flops_per_byte": None,
        "achieved_flops_per_s": None,
        "achieved_bandwidth_bytes_per_s": None,
        "mfu": None,
    }
    if peak["flops_per_s"] is not None:
        section["ridge_flops_per_byte"] = peak["flops_per_s"] / peak["bandwidth_bytes_per_s"]
    if tokens_per_s is not None and peak["flops_per_s"] is not None:
        section.update(
            roofline(
                flops_per_token,
                traffic_bytes,
                tokens_per_s,
                peak["flops_per_s"],
                peak["bandwidth_bytes_per_s"],
            )
        )
    return section


def _model_flops(flops: dict) -> int:
    """Model FLOPs of one forward: the dense total with the semantic attention term."""
    return (
        flops["total"]
        - flops["realized_attention_flops"]
        + flops["semantic_attention_flops"]
    )


def _seconds_per_call(call, device: torch.device) -> float:
    """Synchronized seconds per call, after the protocol's warm-up, over its timed count."""
    for _ in range(WARMUP_FORWARDS):
        call()
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(TIMED_FORWARDS):
        call()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - started) / TIMED_FORWARDS


def _gemm_ceiling(device: torch.device, peak: dict) -> dict:
    """What one large square BF16 matrix multiplication reaches on this device.

    The declared peak is the datasheet's, at the maximum clock. A device held below that clock
    by a power limit, or by anything else, never reaches it, and a matrix multiplication this
    large is the most favourable operation there is. Its achieved rate is therefore the
    practical ceiling the model's MFU is read against.
    """
    n = CEILING_GEMM_SIZE
    section = {"size": n, "achieved_flops_per_s": None, "fraction_of_peak": None}
    if device.type != "cuda":
        return {**section, "reason": "cuda_unavailable"}
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    seconds = _seconds_per_call(lambda: a @ b, device)
    section["achieved_flops_per_s"] = 2 * n**3 / seconds
    if peak["flops_per_s"] is not None:
        section["fraction_of_peak"] = section["achieved_flops_per_s"] / peak["flops_per_s"]
    return section


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Scaled dot-product attention as two plain matrix multiplications and a softmax.

    `q` holds the query rows that share one key head; with one new token per sequence those
    are the heads of a group. No mask is needed: a decode query may read every cached key.
    """
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    return torch.matmul(torch.softmax(scores.float(), dim=-1).to(v.dtype), v)


def _decode_step(model: ModelConfig, form: str, cache_len: int, device: torch.device):
    """One decode step of attention in one layer, as a call, over a random cache.

    Multi-head and grouped-query attention read cached keys and values. Latent attention
    caches the latent and one shared rotary key, side by side in one tensor. Read absorbed, it
    folds the key up-projection into each head's query and the value up-projection into the
    output, so every head attends over the latent itself: multi-query attention over the
    cache. Read unabsorbed, it rebuilds every head's keys and values from the whole cache on
    every step.
    """
    b, s, heads, d = DECODE_BATCH, cache_len, model.n_heads, model.head_dim
    g = torch.Generator(device=device).manual_seed(0)

    def r(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=g)

    if model.attention == "mha":
        kv = model.n_kv_heads
        q, k, v = r(b, kv, heads // kv, d), r(b, kv, s, d), r(b, kv, s, d)
        return lambda: _attend(q, k, v, d ** -0.5)
    d_c, d_r = model.d_c, model.d_r
    cache = r(b, 1, s, d_c + d_r)
    latent, rotary_key = cache[..., :d_c], cache[..., d_c:]
    q_content, q_rotary = r(b, heads, d), r(b, heads, d_r)
    # The logits keep the scale of the head's own query width, whichever way they are formed.
    scale = (d + d_r) ** -0.5
    w_uk, w_uv = r(d_c, heads * d), r(d_c, heads * d)
    if form == "mla-absorbed":
        # The same two up-projections, regrouped per head, so both forms compute one attention.
        w_uk_heads = w_uk.view(d_c, heads, d).permute(1, 2, 0).contiguous()
        w_uv_heads = w_uv.view(d_c, heads, d).permute(1, 0, 2).contiguous()

        def absorbed():
            q_latent = torch.einsum("bhd,hdc->bhc", q_content, w_uk_heads)
            q = torch.cat([q_latent, q_rotary], dim=-1).unsqueeze(1)
            out = _attend(q, cache, latent, scale).squeeze(1)
            return torch.einsum("bhc,hcd->bhd", out, w_uv_heads)

        return absorbed

    def unabsorbed():
        k = (latent.squeeze(1) @ w_uk).view(b, s, heads, d).transpose(1, 2)
        v = (latent.squeeze(1) @ w_uv).view(b, s, heads, d).transpose(1, 2)
        k = torch.cat([k, rotary_key.expand(b, heads, s, d_r)], dim=-1)
        q = torch.cat([q_content, q_rotary], dim=-1).unsqueeze(2)
        return _attend(q, k, v, scale)

    return unabsorbed


def _decode_section(config: ExperimentConfig, device: torch.device, peak: dict) -> dict:
    """Decode-step latency for each form at each cache length, beside its analytic bytes.

    `cache_bytes` is what the cache occupies: your `stored_cache_elements` for every cached
    position of every sequence. `read_bytes` is what this step, built from plain matrix
    multiplications, reads from it. The achieved bandwidth divides the bytes read by the
    measured time, so a step whose time goes elsewhere, to computation or to tensors it builds
    and reads again, shows as a low figure.
    """
    points = []
    for form in DECODE_FORMS:
        model = arm_config(config, next(a for a in ARMS if a["name"] == form["arm"])).model
        elements = stored_cache_elements(model)
        # Keys and values are read once each. Built from separate matrix multiplications, both
        # latent forms read the latent twice: absorbed, once beside the rotary key to score
        # and once as the value; unabsorbed, once into the keys and once into the values. A
        # kernel that fused the two products would read it once.
        read = elements + (model.d_c if model.attention == "mla" else 0)
        for cache_len in DECODE_CACHE_LENGTHS:
            cache_bytes = DECODE_BATCH * cache_len * elements * BYTES_PER_VALUE
            read_bytes = DECODE_BATCH * cache_len * read * BYTES_PER_VALUE
            point = {
                "form": form["name"], "arm": form["arm"], "batch_size": DECODE_BATCH,
                "cache_length": cache_len, "stored_cache_elements": elements,
                "cache_bytes": cache_bytes, "read_bytes": read_bytes, "latency_s": None,
                "achieved_bandwidth_bytes_per_s": None, "fraction_of_peak_bandwidth": None,
            }
            if device.type != "cuda":
                points.append({**point, "reason": "cuda_unavailable"})
                continue
            with torch.no_grad():
                seconds = _seconds_per_call(
                    _decode_step(model, form["name"], cache_len, device), device
                )
            torch.cuda.empty_cache()
            point["latency_s"] = seconds
            point["achieved_bandwidth_bytes_per_s"] = read_bytes / seconds
            if peak["bandwidth_bytes_per_s"] is not None:
                point["fraction_of_peak_bandwidth"] = (
                    read_bytes / seconds / peak["bandwidth_bytes_per_s"]
                )
            points.append(point)
    return {"batch_size": DECODE_BATCH, "cache_lengths": DECODE_CACHE_LENGTHS, "points": points}


def _compiled_point(
    model: Transformer, inputs: torch.Tensor, arm: dict, backend: str, device: torch.device,
    flops_per_token: float, traffic: float, peak: dict,
) -> dict:
    """The fastest multi-head point once more, with the model under `torch.compile`.

    Compilation fuses chains of elementwise operations — normalization, rotation, activation,
    residual additions — into fewer kernels that each read and write memory once. Your
    `measure_arm` times it exactly as it times the other points; its warm-up forwards absorb
    the compilation.
    """
    section = {"arm": arm["name"], "backend": backend, "compiler": "torch.compile"}
    if device.type != "cuda":
        return {**section, "latency_s": None, "tokens_per_s": None, "mfu": None,
                "reason": "cuda_unavailable"}
    measured = measure_arm(torch.compile(model), inputs, None, arm, backend, device)
    line = _roofline_section(flops_per_token, traffic, measured["tokens_per_s"], peak)
    result = {**section, "latency_s": measured["latency_s"],
              "tokens_per_s": measured["tokens_per_s"], "mfu": line["mfu"]}
    if measured["failure"] is not None:
        result["reason"] = "backend_refused"
    return result


def _sink_evaluation(asset_dir: Path, device: torch.device) -> tuple[dict, dict]:
    """The attention-sink comparison from the course asset, and its protocol fields.

    The window and the sink positions are the trace's own: they describe the run the trace
    was recorded from, and reading them from anywhere else would compare two different runs.
    The model is rebuilt from the configuration the trace carries, for the same reason.

    Two controls read the with-sinks perplexity against something other than full context.
    The same window with as many random positions retained shows whether any extra column
    helps or only the sink positions do. The window narrowed by as many positions as there
    are sinks, with the sinks retained, holds the cache to at most the size of the window
    alone. A
    sweep repeats the window-only and with-sinks numbers at several windows.

    Without the asset the section keeps its shape and reports `asset_missing`, so the
    protocol still completes and its record still validates.
    """
    try:
        trace = sink_eval.load_trace(asset_dir)
    except FileNotFoundError:
        return (
            {
                "asset_id": None,
                "checkpoint_sha256": None,
                "slice_sha256": None,
                "perplexity_window_only": None,
                "perplexity_with_sinks": None,
                "perplexity_full_context": None,
                "random_positions": None,
                "perplexity_random_positions": None,
                "equal_cache_window": None,
                "perplexity_equal_cache": None,
                "sweep": None,
                "reason": "asset_missing",
            },
            {"sink_window": None, "sink_positions": None},
        )

    asset_dir = Path(asset_dir)
    model = Transformer(ModelConfig(**trace["config"]["model"])).to(device).eval()
    # The checkpoint is a plain `state_dict` storing bf16; loading copies into the model's
    # own dtype, so the three perplexities are computed at the course default rather than
    # at the storage precision, and not under the measurement points' autocast either.
    model.load_state_dict(
        torch.load(asset_dir / trace["checkpoint"], map_location=device)
    )
    slice_ids = torch.from_numpy(np.load(asset_dir / trace["slice"])).long()
    window, positions = trace["window"], list(trace["sink_positions"])
    perplexities = sink_eval.evaluate(model, slice_ids, window, positions)
    # As many positions as the trace names, drawn from the positions that are not sinks and
    # that some scored query sees only through retention: a position closer than one window
    # to the last query is inside every window that could reach it.
    scored = len(slice_ids) - 1
    candidates = [p for p in range(scored - window) if p not in positions]
    random_positions = sorted(
        random.Random(SINK_CONTROL_SEED).sample(candidates, len(positions))
    )
    random_control = sink_eval.evaluate(model, slice_ids, window, random_positions)
    equal_cache_window = window - len(positions)
    equal_cache = sink_eval.evaluate(model, slice_ids, equal_cache_window, positions)
    sweep = []
    for sweep_window in SINK_SWEEP_WINDOWS:
        result = sink_eval.evaluate(model, slice_ids, sweep_window, positions)
        sweep.append({
            "window": sweep_window,
            "perplexity_window_only": result["window_only"],
            "perplexity_with_sinks": result["with_sinks"],
        })
    return (
        {
            "asset_id": trace["asset_id"],
            "checkpoint_sha256": trace["checkpoint_sha256"],
            "slice_sha256": trace["slice_sha256"],
            "perplexity_window_only": perplexities["window_only"],
            "perplexity_with_sinks": perplexities["with_sinks"],
            "perplexity_full_context": perplexities["full_context"],
            "random_positions": random_positions,
            "perplexity_random_positions": random_control["with_sinks"],
            "equal_cache_window": equal_cache_window,
            "perplexity_equal_cache": equal_cache["with_sinks"],
            "sweep": sweep,
        },
        {
            "sink_window": trace["window"],
            "sink_positions": list(trace["sink_positions"]),
        },
    )


def run_protocol(
    config: ExperimentConfig, device: str | torch.device, asset_dir: Path, peak: dict
) -> dict:
    """Run the 24 points over three model constructions and return the record without `plot`.

    One model per *kind* — multi-head, grouped-query, latent — built from that kind's dense
    arm. The dense arm is forwarded with no mask, so the backend applies causality itself
    (`is_causal`) and may skip the masked half of the square. The kind's windowed point
    reuses the same model and is forwarded with the band as an explicit mask, so
    `ModelConfig.sliding_window` stays `None` for every model the protocol builds: the
    configured window is the convenience a training run gets, not the measurement path.
    Three constructions instead of six is what keeps the whole protocol inside its
    few-minute budget.

    Every point sees the same batch, drawn once under the configuration's seed. After the
    24 points come the matrix-multiplication ceiling, the compiled multi-head point, the
    decode steps and the sink comparison.

    `asset_dir` is where the attention-sink asset is looked for. `peak` is the device's
    declared ceiling — `flops_per_s`, `bandwidth_bytes_per_s`, and the `source` they were
    read off, each `None` on a run that reports no device-relative rate.
    """
    device = torch.device(device)
    batch_size = config.training.microbatch_size_per_rank
    seq_len = config.data.sequence_length
    set_seed(config.rng.seed, config.rng.deterministic)
    inputs = torch.randint(
        0, config.model.vocab_size, (batch_size, seq_len), device=device
    )
    valid = torch.ones_like(inputs, dtype=torch.bool)
    device_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    )

    points = []
    compiled = None
    model = None
    for arm in ARMS:
        applied = arm_config(config, arm)
        if arm["window"] is None:
            # ARMS is ordered dense-then-windowed within each kind, and the schema pins that
            # order as a constant, so the dense arm of a kind always builds its model first.
            model = Transformer(applied.model).to(device).eval()
        mask = None if arm["window"] is None else causal_mask(valid, window=arm["window"])
        flops = forward_matmul_flops(applied.model, batch_size, seq_len, arm["window"])
        flops_per_token = _model_flops(flops) / (batch_size * seq_len)
        traffic = traffic_bytes_per_token(applied.model, seq_len)
        cache = stored_cache_elements(applied.model)
        # The shape is the arm's, so the four backend points of one arm repeat it exactly.
        shape = {
            "device": device_name,
            "batch_size": batch_size,
            "sequence_length": seq_len,
            "window": arm["window"],
            "mask": "is_causal" if mask is None else "explicit",
            "n_heads": applied.model.n_heads,
            # `ModelConfig` resolves an unset `n_kv_heads` to `n_heads`; latent attention has
            # no key/value heads at all, and the record must not imply four.
            "n_kv_heads": (
                None if applied.model.attention == "mla" else applied.model.n_kv_heads
            ),
            "head_dim": applied.model.head_dim,
            "d_c": applied.model.d_c,
            "d_r": applied.model.d_r,
            "analytic": {
                "stored_cache_elements": cache,
                "cache_bytes": cache * BYTES_PER_VALUE,
                "semantic_attention_flops": flops["semantic_attention_flops"],
                "realized_attention_flops": flops["realized_attention_flops"],
            },
        }
        for backend in BACKENDS:
            measured = measure_arm(model, inputs, mask, arm, backend, device)
            points.append({**measured, **deepcopy(shape), "roofline": _roofline_section(
                flops_per_token, traffic, measured["tokens_per_s"], peak
            )})
        if arm is ARMS[0]:
            # The fastest served backend of the multi-head dense arm, compiled once more.
            served = [p for p in points if p["latency_s"] is not None]
            fastest = min(served, key=lambda p: p["latency_s"]) if served else None
            backend = fastest["requested_backend"] if fastest else BACKENDS[0]
            compiled = _compiled_point(
                model, inputs, arm, backend, device, flops_per_token, traffic, peak
            )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ceiling = _gemm_ceiling(device, peak)
    decode = _decode_section(config, device, peak)
    sink, sink_protocol = _sink_evaluation(asset_dir, device)
    return {
        "schema_version": 3,
        # What every point of the run shared, recorded once instead of on all 24 rows.
        "protocol": {
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
            "dtype": "bf16",
            # The timing boundary the 24 points share. A latency is not reproducible
            # without the counts it was taken over, so they are recorded, not implied.
            "warmup": WARMUP_FORWARDS,
            "repeats": TIMED_FORWARDS,
            "arms": ARMS,
            "backends": BACKENDS,
            "interfaces": INTERFACES,
            "traffic_model": TRAFFIC_MODEL,
            "sparsity_convention": SPARSITY_CONVENTION,
            "flop_convention": FLOP_CONVENTION,
            "peak_source": peak["source"],
            "theoretical_peak_flops_per_s": peak["flops_per_s"],
            "theoretical_bandwidth_bytes_per_s": peak["bandwidth_bytes_per_s"],
            **sink_protocol,
        },
        "config": asdict(config),
        "config_fingerprint": config_fingerprint(config),
        # The software a reader needs to repeat the run; the hardware is per point.
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "python": platform.python_version(),
            "hostname": socket.gethostname(),
        },
        "points": points,
        "ceiling": ceiling,
        "compiled": compiled,
        "decode": decode,
        "sink": sink,
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plot_comparisons(record: dict, path: Path) -> dict:
    """Draw the two panel groups the record keeps separate, and name what was drawn.

    The groups answer different questions and never share an axis: what the model *does* —
    the sink perplexities across windows beside the full-context reference, and the FLOPs the
    window saves in principle against the FLOPs a kernel that cannot skip performs — against
    what it *costs*, in stored cache, allocator peak, achieved MFU and decode time. The
    returned mapping is `GROUPS`, which the record reports as the plot's structure and the
    schema pins as a `const`, so a panel that moved between the two groups fails validation
    before the record is written.
    """
    names = [arm["name"] for arm in ARMS]
    points = {(p["arm"], p["requested_backend"]): p for p in record["points"]}
    first = {name: points[(name, BACKENDS[0])] for name in names}
    sink, decode = record["sink"], record["decode"]
    # The reason a device measurement is absent belongs to the points that carry it, not to
    # the panel's title: sniffing the title would caption the memory panel with whatever
    # reason happened to appear first in the record.
    device_reason = next(
        (point["reason"] for point in record["points"]
         if point.get("reason") and point["peak_allocated_bytes"] is None),
        None,
    )

    def fused_peak(name):
        values = [points[(name, b)]["peak_allocated_bytes"] for b in BACKENDS[1:]]
        values = [v for v in values if v is not None]
        return min(values) if values else None

    figure = plt.figure(figsize=(20, 10), layout="constrained")
    top, bottom = figure.subfigures(2, 1)
    top.suptitle(PANELS[0])
    bottom.suptitle(PANELS[1])
    axes = dict(zip(GROUPS[PANELS[0]], top.subplots(1, 2)))
    axes.update(zip(GROUPS[PANELS[1]], bottom.subplots(1, 4)))

    def not_measured(axis, reason):
        # An empty panel with no caption is indistinguishable from a panel of zeros, and the
        # two say opposite things about the run. The reason is the record's own.
        axis.text(0.5, 0.5, f"not measured ({reason})" if reason else "not measured",
                  ha="center", va="center", style="italic", transform=axis.transAxes)

    axis = axes["sink perplexity by window"]
    if sink.get("reason"):
        not_measured(axis, sink["reason"])
    else:
        windows = [row["window"] for row in sink["sweep"]]
        axis.plot(windows, [row["perplexity_window_only"] for row in sink["sweep"]],
                  "o-", label="window only")
        axis.plot(windows, [row["perplexity_with_sinks"] for row in sink["sweep"]],
                  "o-", label="window + sink positions")
        axis.axhline(sink["perplexity_full_context"], color="black", linestyle="--",
                     label="full context (reference)")
        window = record["protocol"]["sink_window"]
        axis.plot([window], [sink["perplexity_random_positions"]], "x", color="gray",
                  markersize=10, label="window + random positions")
        axis.plot([sink["equal_cache_window"]], [sink["perplexity_equal_cache"]], "s",
                  color="green", label="equal cache: narrower window + sinks")
        axis.set_xscale("log", base=2)
        axis.set_xticks(windows, [str(w) for w in windows])
        axis.set_xlabel("window (positions)")
        axis.set_ylabel("perplexity")
        axis.legend(fontsize="small")
    axis.set_title("sink perplexity by window")

    axis = axes["semantic against realized FLOPs"]
    axis.bar(names, [first[n]["analytic"]["semantic_attention_flops"] for n in names],
             label="semantic")
    axis.bar(names, [first[n]["analytic"]["realized_attention_flops"] for n in names],
             label="realized", fill=False)
    axis.set_title("semantic against realized FLOPs")
    axis.legend()

    axis = axes["stored cache elements"]
    axis.bar(names, [first[n]["analytic"]["stored_cache_elements"] for n in names])
    axis.set_title("stored cache elements")

    axis = axes["peak allocated bytes"]
    math = [first[n]["peak_allocated_bytes"] for n in names]
    fused = [fused_peak(n) for n in names]
    if all(v is None for v in math + fused):
        not_measured(axis, device_reason)
    else:
        x = np.arange(len(names))
        axis.bar(x - 0.2, [np.nan if v is None else v for v in math], 0.4, label="MATH")
        axis.bar(x + 0.2, [np.nan if v is None else v for v in fused], 0.4,
                 label="best fused backend")
        axis.legend()
    axis.set_title("peak allocated bytes")

    axis = axes["prefill MFU"]
    mfus = [[points[(n, b)]["roofline"]["mfu"] for n in names] for b in BACKENDS]
    if all(v is None for row in mfus for v in row):
        not_measured(axis, device_reason)
    else:
        x = np.arange(len(names))
        for i, (backend, row) in enumerate(zip(BACKENDS, mfus)):
            # A refused point is drawn as nothing, never as a zero bar.
            axis.bar(x + (i - 1.5) * 0.2, [np.nan if v is None else v for v in row], 0.2,
                     label=backend)
        compiled = record["compiled"]
        if compiled.get("mfu") is not None:
            axis.plot([names.index(compiled["arm"])], [compiled["mfu"]], "*", color="black",
                      markersize=14, label="torch.compile")
        ceiling = record["ceiling"]["fraction_of_peak"]
        if ceiling is not None:
            axis.axhline(ceiling, color="black", linestyle=":", label="large BF16 matmul")
        axis.legend(fontsize="small")
    axis.set_title("prefill MFU")

    axis = axes["decode step latency"]
    if all(p["latency_s"] is None for p in decode["points"]):
        not_measured(axis, decode["points"][0].get("reason"))
    else:
        for form in DECODE_FORMS:
            rows = [p for p in decode["points"] if p["form"] == form["name"]]
            axis.plot([p["cache_length"] for p in rows],
                      [np.nan if p["latency_s"] is None else p["latency_s"] for p in rows],
                      "o-", label=form["name"])
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("cached positions per sequence")
        axis.set_ylabel("seconds per step, one layer")
        axis.legend(fontsize="small")
    axis.set_title("decode step latency")

    for title in ("semantic against realized FLOPs", "stored cache elements",
                  "peak allocated bytes", "prefill MFU"):
        axes[title].set_xticks(range(len(names)), names, rotation=30, ha="right")
    figure.savefig(path)
    plt.close(figure)
    return GROUPS


def _print_summary(record: dict) -> None:
    """Print each point's numbers, the context measurements and the sink perplexities.

    `-` means not measured.
    """

    def show(value, scale, spec):
        return "-" if value is None else format(value * scale, spec)

    print(
        f"  {'arm':<12} {'backend':<19} {'served':<8} {'mask':<9} {'cache elems':>11} "
        f"{'latency ms':>10} {'peak MiB':>9} {'MFU':>6}"
    )
    for point in record["points"]:
        served = "refused" if point["selected_backend"] is None else "yes"
        print(
            f"  {point['arm']:<12} {point['requested_backend']:<19} {served:<8} "
            f"{point['mask']:<9} {point['analytic']['stored_cache_elements']:>11} "
            f"{show(point['latency_s'], 1e3, '.2f'):>10} "
            f"{show(point['peak_allocated_bytes'], 2 ** -20, '.1f'):>9} "
            f"{show(point['roofline']['mfu'], 1, '.3f'):>6}"
        )
    compiled, ceiling = record["compiled"], record["ceiling"]
    print(
        f"  {compiled['arm']} on {compiled['backend']} under torch.compile: "
        f"latency {show(compiled['latency_s'], 1e3, '.2f')} ms, "
        f"MFU {show(compiled['mfu'], 1, '.3f')}"
    )
    print(
        f"  {ceiling['size']}x{ceiling['size']} BF16 matmul: "
        f"{show(ceiling['fraction_of_peak'], 1, '.3f')} of the declared peak"
    )
    print(
        f"  {'decode form':<15} {'cache len':>9} {'cache MiB':>10} {'read MiB':>9} "
        f"{'step us':>9} {'TB/s':>6}"
    )
    for point in record["decode"]["points"]:
        print(
            f"  {point['form']:<15} {point['cache_length']:>9} "
            f"{point['cache_bytes'] / 2 ** 20:>10.1f} {point['read_bytes'] / 2 ** 20:>9.1f} "
            f"{show(point['latency_s'], 1e6, '.0f'):>9} "
            f"{show(point['achieved_bandwidth_bytes_per_s'], 1e-12, '.2f'):>6}"
        )
    sink = record["sink"]
    if sink.get("reason"):
        print(f"  sink perplexity: not evaluated ({sink['reason']})")
    else:
        print(
            f"  sink perplexity: window only {sink['perplexity_window_only']:.2f}, "
            f"with sinks {sink['perplexity_with_sinks']:.2f}, "
            f"full context {sink['perplexity_full_context']:.2f}; "
            f"random positions {sink['perplexity_random_positions']:.2f}, "
            f"equal cache {sink['perplexity_equal_cache']:.2f}"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Week 4 comparison protocol")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("evidence/week-04"))
    parser.add_argument("--asset-dir", type=Path, default=Path("assets/week-04"))
    parser.add_argument("--peak-flops", type=float)
    parser.add_argument("--peak-bandwidth", type=float)
    parser.add_argument("--peak-source")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    peak = {
        "flops_per_s": args.peak_flops,
        "bandwidth_bytes_per_s": args.peak_bandwidth,
        "source": args.peak_source,
    }
    if device.type == "cuda" and None in peak.values():
        parser.error(
            "--peak-flops, --peak-bandwidth and --peak-source are required with "
            "--device cuda: an MFU means nothing except against the peak of the device "
            "the run used, at the precision it used"
        )
    if any(value is not None for value in peak.values()) and None in peak.values():
        parser.error(
            "the three --peak-* arguments are given together or not at all: the ridge "
            "is peak_flops / peak_bandwidth, so half a device is not a device"
        )

    config = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)

    record = run_protocol(config, device, args.asset_dir, peak)
    # Validate before drawing. The plotter reads deep into the record, so a record the
    # schema would have rejected by name fails there as a missing key somewhere inside
    # matplotlib instead. The digest stands in until the file it digests exists.
    record["plot"] = {"path": PLOT_NAME, "sha256": "0" * 64, "groups": GROUPS}
    jsonschema.validate(record, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))

    plot_path = args.out / PLOT_NAME
    _plot_comparisons(record, plot_path)
    record["plot"]["sha256"] = _digest(plot_path)
    save_config(config, args.out / "config.yaml")
    (args.out / RECORD_NAME).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _print_summary(record)
    print(f"wrote {args.out / RECORD_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
