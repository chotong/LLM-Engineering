# LLM from Scratch

A complete, from-scratch PyTorch implementation of a modern decoder-only Large Language Model (LLM) pretraining framework—built component by component from core transformer primitives and modern attention variants to custom optimizers, training-stability diagnostics, and distributed data parallelism over raw `torch.distributed` collectives.

Every core module in [`src/llm_engineering/`](src/llm_engineering/) is implemented directly in PyTorch, validated with unit and multi-process tests under [`tests/`](tests/), and benchmarked with reproducible experimental records and figures under [`evidence/`](evidence/).

---

## Implemented Architecture & Systems

### 1. Core Transformer & Positional Encodings
- **Pre-norm Decoder-Only Transformer** ([`model/transformer.py`](src/llm_engineering/model/transformer.py), [`model/embeddings.py`](src/llm_engineering/model/embeddings.py)): Weight-tied token embeddings, `RMSNorm`, residual pre-norm `TransformerBlock`, and two-matrix GELU `MLP`.
- **Positional Representations**: Configurable **RoPE** (`RotaryEmbedding` with per-document `document_position_ids` for packed sequences), **Sinusoidal** (`SinusoidalPositionEmbedding`), and **NoPE** (no positional encoding).

### 2. Modern Attention Mechanisms
- **MHA / GQA / MQA & Composed Masking** ([`model/attention.py`](src/llm_engineering/model/attention.py)): `CausalSelfAttention` supporting Multi-Head, Grouped-Query (`n_kv_heads`), and Multi-Query attention, optional **QK-Norm**, and composed boolean masks combining causality, padding validity, and document-packing boundaries (`causal_mask`).
- **Sliding-Window Attention & Attention Sinks**: Per-layer local/global window interleaving, banded mask composition, FlexAttention `window_mask_mod`, and attention-sink perplexity trade-off evaluation ([`exercises/week-04/sink_eval.py`](exercises/week-04/sink_eval.py), [`exercises/week-04/window_tradeoff.py`](exercises/week-04/window_tradeoff.py)).
- **Multi-Head Latent Attention (MLA)**: Unabsorbed `MultiheadLatentAttention` compressing keys/values into a shared low-rank latent paired with a decoupled rotary key.

### 3. Optimizers, Schedules & Stability Diagnostics
- **Custom Optimizers** ([`training/optimizers.py`](src/llm_engineering/training/optimizers.py)):
  - `AdamW`: Bias-corrected first/second moments with decoupled weight decay.
  - `Muon`: Newton-Schulz orthogonalized momentum (`newton_schulz`) for hidden 2D weight matrices, paired with AdamW for embeddings, norms, and 1D parameters.
- **Learning-Rate Schedules**: `cosine_with_warmup` and Warmup-Stable-Decay (`wsd_with_warmup`) with support for branched decay legs.
- **Mixed-Precision Training & Diagnostics** ([`training/trainer.py`](src/llm_engineering/training/trainer.py)): FP32 master-weight mixed-precision loop, `DynamicLossScaler`, pre-clip gradient norm tracking, rolling loss `spike_score`, and `max_attention_logit` monitoring.

### 4. Distributed Training from Raw Collectives
- **Bucketed DDP** ([`training/distributed.py`](src/llm_engineering/training/distributed.py)): Custom `DistributedDataParallel` overlapping gradient reduction with the backward pass via contiguous buckets and raw `torch.distributed` collectives.
- **ZeRO-1 Optimizer Sharding**: `ZeroRedundancyAdamW` sharding optimizer states across ranks using reduce-scatter prior to updates and all-gather afterward, verified for numerical parity against single-process training and profiled against PyTorch FSDP2.

---

## Experimental Benchmarks & Evidence

All engineering stages include reproducible configs ([`configs/`](configs/)), evaluation harnesses ([`exercises/`](exercises/)), and archived experiment records and figures ([`evidence/`](evidence/)):

| Stage | Focus | Key Evidence & Figures |
|---|---|---|
| **Stage 1** (`week-02`) | Minimal GPT, analytic parameter/FLOP/`6NT`/memory estimates vs. measurements | [`evidence/week-02/`](evidence/week-02/) — [Batch & dtype sweep](evidence/week-02/batch_dtype_sweep.png) |
| **Stage 2** (`week-03`) | MHA, GQA, MQA, document-packed masking, RoPE vs. Sinusoidal vs. NoPE, Chinchilla scaling | [`evidence/week-03/`](evidence/week-03/) & [`evidence/week-03-chinchilla/`](evidence/week-03-chinchilla/) — [Architecture comparison](evidence/week-03/comparison.png), [Compute budget](evidence/week-03/budget.png) |
| **Stage 3** (`week-04`) | Sliding-window attention, attention sinks, MLA, SDPA/FlexAttention backends & decode cache | [`evidence/week-04/`](evidence/week-04/) — [Backend comparison](evidence/week-04/comparison.png), [Window trade-off](evidence/week-04/window-tradeoff.png) |
| **Stage 4** (`week-05`) | AdamW vs. Muon, WSD branched decay, mixed precision, QK-Norm & run stability | [`evidence/week-05/`](evidence/week-05/) — [Optimizer comparison](evidence/week-05/comparison.png), [Stability diagnostics](evidence/week-05/stability.png), [Run dashboard](evidence/week-05/dashboard.png) |
| **Stage 5** (`week-06`) | Bucketed DDP & ZeRO-1 parity, collective communication timing, per-rank memory vs. FSDP2 | [`evidence/week-06/`](evidence/week-06/) — [Numerical parity](evidence/week-06/parity.png), [Collectives](evidence/week-06/collectives.png), [Memory breakdown](evidence/week-06/memory.png) |

<details>
<summary>Preview selected benchmark figures</summary>

#### Optimizer & Stability Comparison (AdamW vs. Muon, WSD, QK-Norm)
![Optimizer Comparison](evidence/week-05/comparison.png)

#### Distributed Data Parallelism & ZeRO-1 Memory vs. FSDP2
![Distributed Memory Breakdown](evidence/week-06/memory.png)

#### Modern Attention Backends (GQA, Sliding Window, MLA)
![Modern Attention Comparison](evidence/week-04/comparison.png)

</details>

---

## Quick Start

### Requirements & Installation

Requires Python 3.11+ and PyTorch 2.0+:

```bash
pip install -e ".[dev]"
```

### Run the Test Suite

Run all unit, model, optimizer, distributed, and harness tests (excluding tests requiring external downloads):

```bash
pytest tests/ -m "not external_artifact"
```

### Train a Model

Run commands from the repository root so relative config and asset paths resolve cleanly.

**CPU smoke run** (uses the included mini token shard `assets/synth_monad_mini_v1.npy`):

```bash
python scripts/train.py --config configs/debug.yaml
```

**Full training run** (configure `data.tokens_path` in the YAML config or use a GPU/SLURM cluster via [`scripts/run.sh`](scripts/run.sh) and [`CLUSTER.md`](CLUSTER.md)):

```bash
python scripts/train.py --config configs/week-05.yaml
```

Each run saves `config.yaml`, `metrics.jsonl`, `checkpoint.pt`, and `loss.png` under `runs/<run_name>/`.

### Generate Text

Sample continuations from a completed run directory:

```bash
python scripts/generate.py --run-dir runs/debug --prompts 4 --new-tokens 48 --temperature 0.8
```

---

## Repository Structure

```text
.
├── src/llm_engineering/
│   ├── model/           # Transformer, RMSNorm, Sinusoidal/RoPE, MHA/GQA/MQA, Sliding Window, MLA
│   ├── training/        # AdamW, Muon (Newton-Schulz), Cosine/WSD schedules, Trainer, DDP, ZeRO-1
│   ├── data/            # TokenWindows dataset, sequence shifting, tokenizer loader
│   └── utils/           # YAML config dataclasses, checkpointing, JSONL logging, plotting, RNG
├── scripts/             # train.py, generate.py, SLURM job wrappers
├── configs/             # Experiment and debug YAML configurations
├── exercises/           # Benchmark harnesses, measurement scripts, JSON schemas (weeks 2–6)
├── evidence/            # Archived metrics, validated experiment records, and figures
├── assets/              # Mini token shard, attention-sink model/traces, reference runs
└── tests/               # Pytest unit and multi-process verification suite
```
