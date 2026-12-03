# Week 4 exercise: modern attention

You bound attention's reach with a sliding window, add multi-head latent attention (MLA)
beside the Week 3 attention as a second way to shrink what a token stores, evaluate a
prepared attention-sink trace, and measure six attention shapes against four
scaled-dot-product backends, beside a decode step that reads their caches. Nothing trains
this week: every measurement is a forward pass.
The mechanisms are taught in the Week 4 lecture (`#/week-04` on the lecture site). This
file is the whole exercise: what to write, what to leave alone, what to run, and what to
submit.

## 1. What this week adds

- **The sliding window**: query `i` reads only the `w` most recent keys, composed with the
  Week 3 mask rules, stated a second time as a FlexAttention mask function, and chosen per
  layer so local and full layers can interleave. Lecture: the *Sliding-Window Attention* tab
  ("The Banded Mask, at Last", "Depth Restores Reach", "Mask Semantics, Kernel Work, and
  Cache Residency Are Separate", "A Window Only Pays If the Kernel Skips"), and "SDPA
  dispatch and FlexAttention programmability differ" in the *FlashAttention* tab.
- **Attention sinks**: perplexity over one fixed slice under a window, with and without the
  sink positions the trace names, against the full-context reference, plus two controls and
  a sweep over windows. Lecture: the *Attention Sinks* tab.
- **Multi-head latent attention**, unabsorbed: a stored latent plus one shared rotary key,
  from which every head's key and value are rebuilt. Lecture: the *Multi-head Latent
  Attention* tab, especially "Mechanics: One Shared Latent", "The RoPE Conflict: Rotation
  and Up-Projection Do Not Commute" and "Decoupled RoPE adds one shared rotary key". The
  provided decode step also times the absorbed form, which you do not write ("Absorbed MLA
  runs as multi-query attention over the latent").
- **Measurement against a roofline**: stored cache elements, peak allocated memory,
  synchronized latency, achieved FLOP/s and bandwidth, and single-device MFU, per backend,
  read against what one large matrix multiplication and a compiled forward reach on the same
  GPU. A decode step then shows what reading each cache costs. Lecture: *The Memory Wall*
  tab, and "Decode reads every cached key and value" in the *Recap & Roadmap* tab.

## 2. What is new in the code you were given

Your starter is the course's reference solution to Week 3 plus this week's scaffold, not
your own Week 3 attempt. Your Week 3 work stays on your Week 3 branches. You may compare
against it, but nothing this week depends on it.

**Start from the tag.** The Week 4 starter is the tag `starter/w04/v4` in your pair
repository on GitHub. Your Week 3 branches `attempt/w03` and `submit/w03` stay as they are.
This week you work on a new branch named `attempt/w04`. First fetch the tag and check
whether your partner has already created the branch:

```
git fetch origin --tags
git ls-remote --heads origin attempt/w04
```

If the second command prints nothing, the branch does not exist yet. Create it from the tag
and push it:

```
git switch -c attempt/w04 starter/w04/v4
git push -u origin attempt/w04
```

If it prints a line, the branch exists. Then, and in every other clone you work in, such as
your partner's or your clone on the cluster, fetch the branch and switch to it:

```
git fetch origin
git switch attempt/w04
```

If either `git switch` command refuses because files you copied into that clone during
Week 3 would be overwritten, for example `src/` files you copied with `rsync` or untracked
files under `evidence/week-03/`, set them aside with

```
git stash --include-untracked
```

and run the same `git switch` command again.

Your Week 3 work is in the commits you pushed, so nothing is lost.

You both commit to `attempt/w04`. Before you push, commit your work and run
`git pull --rebase`, which puts your new commits on top of your partner's, then `git push`.
If `git pull --rebase` stops on a conflict, edit the files it names, `git add` them, then run
`git rebase --continue`. Section 10 says how to submit.

**If you already started from `starter/w04/v3`.** The v4 starter changes only provided code:
the harness parts of `exercises/week-04/compare.py`, `configs/week-04.yaml`,
`exercises/week-04/experiment-record.schema.json` and the public tests. The functions you
write keep their names, signatures and contracts, so your work carries over unchanged. A
submission made on v3 stays valid, but v4 is recommended. After `git fetch origin --tags`,
this command shows the commits of your own on `attempt/w04`:

```
git log --oneline starter/w04/v3..origin/attempt/w04
```

*If it prints nothing*, the branch holds nothing of yours. Move it to v4 and push:

```
git switch attempt/w04
git reset --hard starter/w04/v4
git push --force-with-lease
```

*If it prints your commits*, agree who moves the branch. You both commit and push all your
work first. Then that partner runs:

```
git fetch origin --tags
git switch attempt/w04
git pull --rebase
git rebase --onto starter/w04/v4 starter/w04/v3
git push --force-with-lease
```

The rebase replays your commits on top of v4: your files stay exactly as you wrote them,
and `compare.py` gets your functions inside the v4 harness. If the rebase stops on a
conflict, you have changed a provided file. Run `git rebase --abort`, which leaves the
branch as it was, and ask the tutors or on the course forum.

In both cases, every other clone, your partner's and your clones on the cluster, then
takes the moved branch:

```
git fetch origin
git switch attempt/w04
git reset --hard origin/attempt/w04
```

Then rerun the two graded jobs (section 7) and commit the new evidence. A record written by
v3 does not validate against the v4 schema.

**Complete, from the Week 3 solution** (you use these, you do not write them):

- `src/llm_engineering/model/embeddings.py`: `RotaryEmbedding`,
  `SinusoidalPositionEmbedding` and `document_position_ids`. Latent attention uses
  `RotaryEmbedding` at width `d_r`.
- Inside your own model files: `CausalSelfAttention` in `attention.py`, and `RMSNorm`, `MLP`
  and `TransformerBlock.forward` in `transformer.py`. Build around them and do not rewrite
  them. Latent attention is a sibling of `CausalSelfAttention`, not a rewrite of it.
- `src/llm_engineering/training/trainer.py`, `scripts/train.py`, `scripts/generate.py`, and
  the two earlier exercise scripts `exercises/week-02/measure.py` and
  `exercises/week-03/compare.py`, now the course's own. Nothing this week trains, but these
  still build a `Transformer`, so their tests need your stack.

**Re-stubbed for Week 4** (yours, section 3):

- `causal_mask` is a stub again **as a whole**: you write the Week 3 composition
  (causality, validity, documents) again and add the window.
- `TransformerBlock.__init__`, `Transformer.__init__` and `Transformer.forward` are stubs
  again. `transformer.py` already imports everything the course solution uses from the
  attention and embedding files.
- `window_mask_mod` and `MultiheadLatentAttention` are new stubs.

**Changed provided code**: `src/llm_engineering/utils/config.py`. `ModelConfig` gains
`attention` (`mha`, the default, or `mla`), `d_c`, `d_r`, `sliding_window` and
`layer_types`, with their validation (section 5).

**New files**:

- `exercises/week-04/compare.py`, the measurement protocol. Most of it is provided. You
  write the analytic cost model, the roofline arithmetic and the measurement of one point
  (section 3).
- `exercises/week-04/sink_eval.py`, the attention-sink evaluation. It provides `load_trace`.
  You write the sink mask and the evaluation.
- `exercises/week-04/window_tradeoff.py`, the window-tradeoff run. Provided and complete:
  you only run it (section 8).
- `exercises/week-04/experiment-record.schema.json` and
  `exercises/week-04/window-tradeoff-experiment-record.schema.json`, the two record schemas.
- `configs/week-04.yaml` and `configs/week-04-debug.yaml`, the graded and the CPU smoke
  shapes (section 7).
- `assets/week-04/sink-model.pt`, `assets/week-04/sink-slice.npy` and
  `assets/week-04/sink-trace.json`, the sink model, its evaluation slice and the trace, and
  `assets/week-04/window-trio.json`, the supplied trio's held-out loss (section 8).
- `tests/week04/`. `tests/model/test_attention.py`, `tests/model/test_transformer.py` and
  `tests/utils/test_config.py` are rewritten for Week 4.

`evidence/week-03/` and `evidence/week-03-chinchilla/` hold the course's own Week 3 runs, not
yours.

## 3. What to implement

| Path | What you write | Public tests |
|---|---|---|
| `src/llm_engineering/model/attention.py` | `causal_mask` with its window, `window_mask_mod`, `MultiheadLatentAttention` | `tests/model/test_attention.py` |
| `src/llm_engineering/model/transformer.py` | `TransformerBlock.__init__`, `Transformer` | `tests/model/test_transformer.py`, and the configured-window test in `tests/model/test_attention.py` |
| `exercises/week-04/compare.py` | `attention_parameters`, `stored_cache_elements`, `forward_matmul_flops`, `traffic_bytes_per_token`, `roofline`, `measure_arm` | `tests/week04/test_compare.py` |
| `exercises/week-04/sink_eval.py` | `sink_mask`, `evaluate` | `tests/week04/test_sink_eval.py` |

A workable order: `causal_mask` with the window, then `window_mask_mod`, then the block and
the stack with `layer_types`, then `MultiheadLatentAttention` and the block's choice of
attention, then the two sink functions, then the four analytic functions and `roofline`,
then `measure_arm`, then the CPU smoke run (section 7), which needs all of these.

**You write all of it from scratch**: implement each mechanism yourself behind the public
names and signatures the stubs declare. In `compare.py` and `sink_eval.py` you write only the
functions that raise `NotImplementedError`. Everything else in those two files is provided
course code that calls your functions: building each arm, running the 24 points and the
three context measurements, loading the sink asset (`load_trace`) and running the sink
comparison with its controls and sweep, assembling and validating the record, drawing the
plot, the command line, and the printed summary of your numbers. You may add private
helpers (names starting with `_`) to the files you write. Keep every public name and
signature the stubs declare, and do not add files: the submission check fails on any file
outside the paths you submit. Each stub's error message and docstring give its exact
arguments and return keys.

**What you may use.** Each stub file already imports what the course solution uses, for
example `torch`, `torch.nn.functional as F` and, in `compare.py`, `sdpa_kernel` and
`SDPBackend`. You may import anything else from the Python standard library, `torch` and
`numpy`. Building blocks are fine: `nn.Linear`, tensor operations, `F.cross_entropy`, the
provided `RotaryEmbedding`, `CausalSelfAttention`, `RMSNorm` and `MLP`. Compute latent
attention with `torch.nn.functional.scaled_dot_product_attention` (SDPA): the tests compare
you against it. What you may not use is a library routine that already implements a
mechanism you are asked to write: `nn.MultiheadAttention` and
`F.multi_head_attention_forward`, any ready-made latent attention or sliding-window mask,
such as the ones in `transformers`, a FLOP counter such as `torch.utils.flop_counter` (the
analytic counts come from the configuration alone, without building a model), and
`torch.utils.benchmark`, whose own warm-up and repeat rules are not the protocol's.

**What your code must match.** The lecture teaches each mechanism. The points below fix the
names, conventions and settings the course adds to it, and the tests rely on them.

- **Names.** Week 3's names stay: `attn_norm`, `attn`, `mlp_norm` and `mlp` on a block, and
  `token_embedding`, `position_embedding`, `blocks`, `final_norm` and `lm_head` on the model.
  `MultiheadLatentAttention(d_model, n_heads, d_c, d_r, rotary_r)` keeps `n_heads`,
  `head_dim = d_model // n_heads`, `d_c`, `d_r` and `rotary_r` as attributes of those names,
  and has seven bias-free projections: `kv_down_proj` (`d_model -> d_c`), `k_up_proj` and
  `v_up_proj` (`d_c -> n_heads * head_dim`), `k_rot_proj` (`d_model -> d_r`), `q_rot_proj`
  (`d_model -> n_heads * d_r`), `q_proj` (`d_model -> n_heads * head_dim`) and `o_proj`
  (`d_model -> d_model`). At `d_model` 512, four heads, `d_c` 256 and `d_r` 64 it has
  1,081,344 parameters.
- **The mask function.** `window_mask_mod(window)` returns `mask_mod(b, h, q_idx, kv_idx)`,
  which must equal `causal_mask(valid, window=window)` on an all-valid batch. FlexAttention
  traces it, so it may use tensor operations only: a Python `if` or `max` over the indices
  cannot run.
- **Latent attention.** `forward(x, attn_mask=None, position_ids=None)` follows
  `CausalSelfAttention`'s mask rules: without a mask, attention is causal. With a mask, the
  mask alone decides and is never combined with `is_causal=True`, and a query row with no
  allowed key comes out as exactly zero and stays finite. `position_ids` defaults to
  `0 .. S-1`. One rotary key serves every head. Lay out each head's query and key as the
  content columns followed by the rotary columns. The order is a layout, not a setting:
  swapping it in both the query and the key gives the same output. The tests rely on it,
  though: they read the shared rotary key as the trailing `d_r` columns of the key SDPA
  receives, with that key expanded to all `n_heads` heads (no `enable_gqa`). Pass no
  explicit `scale`: SDPA's default for this query width is the one required. The test in
  `tests/model/test_attention.py` intercepts the call through `F.scaled_dot_product_attention`,
  the name the stub imports, so call it by that name.
- **The block's choice.** Under `attention: mla`, `TransformerBlock` builds a
  `MultiheadLatentAttention` whose `rotary_r` is a `RotaryEmbedding` of its own over
  `config.d_r` columns, `config.max_context_length` positions and `config.rope_theta`.
  Otherwise it builds the Week 3 `CausalSelfAttention`, with a `RotaryEmbedding` over
  `config.head_dim` under `pos_encoding: rope` (`tests/model/test_transformer.py`).
- **Initialization.** Initialize the token embedding table from `N(0, 0.02)`, as in Weeks 2
  and 3, so a fresh model starts at a loss near `ln 8192`, about 9.0. Every `nn.Linear`,
  latent attention's seven included, keeps PyTorch's default initialization.
- **The stack.** Week 3's stack rules still hold: `lm_head` is a bias-free
  `nn.Linear(D, V)`, tied to the embedding table under `tie_embeddings: true`, every RMSNorm
  takes `config.norm_eps`, and `Transformer.forward` passes the same position ids to every
  block. Which mask each layer gets is in section 5.
- **The sink evaluation.** `evaluate` returns perplexities: the exponential of the mean
  next-token cross-entropy over the `S` scored positions. It runs without autograd and
  without autocast, at the model's own precision. `slice_ids` arrives on the CPU, so move it
  to the model's device: the graded GPU run passes a CPU tensor and a model on the GPU.
- **The measurement of one point.** `measure_arm` runs `WARMUP_FORWARDS` untimed forwards and
  then `TIMED_FORWARDS` timed ones, `model(inputs, attn_mask=mask)`, with only the requested
  SDPA backend allowed, under `torch.no_grad()` and bf16 autocast on the point's device (the
  CPU included). `mask` is `None` for a dense arm: pass it through as it is, since the model
  treats no mask as causal (section 5), and never build a mask of your own. The harness also
  hands it the multi-head model under `torch.compile` once (section 8). The warm-up forwards
  absorb the compilation, so the timed ones measure the compiled model. Only the timed
  forwards are timed, with `time.perf_counter` as in Week 2
  (the test intercepts `time.perf_counter`, so call it by that name),
  on a synchronized device, and the peak allocated memory covers the same timed forwards and
  nothing before them. `latency_s` is seconds per timed forward. A refusal is recorded once
  and never retried into another backend. On the CPU there is no allocator peak:
  `peak_allocated_bytes` is `None` with `reason` `cuda_unavailable`.
  `tests/week04/test_compare.py` checks with a stand-in model what a CPU run can show: the
  forward counts, which forwards the clock covers, the latency per timed forward, no
  autograd, bf16 autocast, and a refusal recorded once. The synchronization and the
  peak-memory reset matter only on the GPU, where no public test sees them.

Grading also runs a separate hidden test suite on the same files.

## 4. What not to change, and what you can ignore

The four files in section 3 and the evidence files in section 10 are your submission. Do
not edit any other file: the submission check fails on a committed change to any file you do
not submit, and your code must work with the provided versions.

- **Read, do not change:** `src/llm_engineering/utils/config.py`,
  `src/llm_engineering/model/embeddings.py`, the two Week 4 configs, the two schemas, and
  everything under `assets/week-04/`. Inside your model files, keep `CausalSelfAttention`,
  `RMSNorm`, `MLP` and `TransformerBlock.forward` as they are.
- **In `compare.py` and `sink_eval.py`, change only your parts**: the eight functions in
  section 3. Keep the constants at the top of `compare.py` (`ARMS`, `BACKENDS`,
  `WARMUP_FORWARDS`, `TIMED_FORWARDS`, `TRAFFIC_MODEL` and the rest) as they are: the schema
  pins the same values, so a changed constant invalidates the whole record.
- **Run, do not change:** `exercises/week-04/window_tradeoff.py`, `scripts/run.sh`,
  `scripts/slurm/` and the public tests.
- **Ignore this week:** `exercises/week-02/measure.py`, `exercises/week-03/compare.py`, and
  the evidence under `evidence/week-02/`, `evidence/week-03/` and
  `evidence/week-03-chinchilla/`. They keep working once your stack does. `configs/debug.yaml`
  is Week 2's one-head shape and cannot express this week's arms.

## 5. The binding shapes and contracts

Weeks 2 and 3 still hold: raw windows are `[B,S+1]`, `inputs` and `labels` are `[B,S]`,
hidden states are `[B,S,D]`, logits are `[B,S,V]`, and head `h` is the `h`-th block of
columns of its projection's output.

**The mask.** `causal_mask` returns `[B,1,S,S]` booleans, `True` meaning the query may read
that key, SDPA's polarity:

```
allowed[b,q,k] = valid[b,q] AND (k <= q) AND valid[b,k] AND same_document[b,q,k]
                 AND (window is None OR q - window + 1 <= k)
```

The window is inclusive: query `q` reads the keys `max(0, q - w + 1) <= k <= q`. A window of
1 is the query position alone, and a window at or above the sequence length is plain causal
attention. With `window=None` the mask is exactly Week 3's. The tests check the window at
`w=1`, at the left edge (early queries with fewer than `w` predecessors) and at `w >= S`.

**Which mask each layer gets.** `Transformer.forward` builds the windowed mask itself only
when `sliding_window` is configured **and** no mask is passed. A mask the caller passes is
used as it stands for every layer, a `full_attention` one included, and is never combined
with the configured window: that caller holds the `valid` rows and the document ids and has
already composed the window it wants. `layer_types` sets the reach per layer: a layer named
`full_attention` gets no mask and reads its whole prefix, one named `sliding_attention` gets
the window. With `layer_types` unset, every layer uses the window when one is configured.

**Latent attention.** The latent is `[B,S,d_c]`, and from it every head's content key and
value are rebuilt as `[B,n_heads,S,head_dim]`. The rotary key is one `[B,1,S,d_r]` tensor
shared by every head. Each head's query and key are `head_dim + d_r` wide, content columns
first as section 3 lays them out, and the value stays `head_dim` wide. `rotary_r` rotates
the two rotary halves only. What a
token stores is the latent and the shared rotary key, never the per-head keys and values
rebuilt from them: that rebuilding is what "unabsorbed" names. This path claims no
absorbed-kernel throughput. The decode step in section 8 times an absorbed form, but the
harness builds it from plain matrix multiplications on random tensors. Your class stays
unabsorbed.

**The analytic cost model** (`compare.py`), from the configuration alone:

- `attention_parameters(config)` is an `int`: the parameters of one layer's attention
  projections for the kind `config.attention` names, equal to the parameter count of the
  `attn` of a `TransformerBlock` built from `config`.
- `stored_cache_elements(config)` is an `int`: the values one token stores in one layer's
  cache. A sliding window does not change it, because masking a key out does not free it.
- `forward_matmul_flops(config, batch_size, seq_len, window=None)` is a `dict` of `int`s for
  one forward through the whole model, matmuls only, at **two FLOPs per multiply-add**:
  `projections` (the attention projections), `semantic_attention_flops`,
  `realized_attention_flops`, `mlp`, `vocab` (the output head) and `total`. Attention is
  counted twice on purpose. `semantic_attention_flops` counts only the query/key pairs the
  mask leaves valid, the work the shape needs. `realized_attention_flops` counts the full
  square of pairs, the work a kernel does when it cannot skip masked pairs, as with an
  explicit mask. `total` is every component except `semantic_attention_flops`. The harness
  turns it into model FLOPs for the roofline (section 8), so your function still returns
  `total` with the realized term. `window=None` is an unbounded causal mask. The course's
  convention for one attended query/key pair, in every head of every layer: both attention
  matmuls count, the score product at the query/key width and the value product at
  `head_dim`, two FLOPs per multiply-add. The query/key width is `head_dim`, or
  `head_dim + d_r` under `mla`.
- `traffic_bytes_per_token(config, seq_len)` is a `float` under the traffic model
  `weights-once-plus-stored-cache`: every weight crosses HBM once for the whole sequence and
  is shared by its `seq_len` tokens, and each token adds its own stored cache in every
  layer, `n_layers` times the `stored_cache_elements(config)` values, at `BYTES_PER_VALUE`
  bytes (2, BF16) a value. The weights are the matrices the forward multiplies by: the
  attention and MLP projections and the embedding table, plus the output head when it is
  not tied. The RMSNorm gains are left out.
- `roofline(flops_per_token, traffic_bytes, tokens_per_s, peak_flops, peak_bandwidth)` is a
  `dict` of `float`s. `flops_per_token` is the model FLOPs per token the harness computes
  from your `total` (section 8), and `traffic_bytes` is the traffic per token.
  - `arithmetic_intensity_flops_per_byte`: the point's FLOPs per byte of traffic.
  - `ridge_flops_per_byte`: the device's intensity at which its two peaks meet. A point at
    or above the ridge is compute-bound, below it bandwidth-bound.
  - `achieved_flops_per_s` and `achieved_bandwidth_bytes_per_s`: what the measured
    throughput amounts to per second.
  - `mfu`: the achieved model FLOP/s as a fraction of the peak FLOP/s.

**One measured point.** `measure_arm(model, inputs, mask, arm, backend, device)` takes the
point's `[B,1,S,S]` band as `mask`, or `None` for a dense arm, and returns `arm` (the arm's
name), `requested_backend`, `selected_backend`, `failure`, `latency_s`,
`tokens_per_s` (tokens per second over the timed forwards) and `peak_allocated_bytes`. A
point either was served, with `selected_backend` equal to `requested_backend` and `failure`
`None`, or was refused, which the backend signals by raising `RuntimeError`: then
`selected_backend` and every measurement are `None`, `failure` holds the error's text, and
`reason` is `backend_refused`.

**The sink evaluation** (`sink_eval.py`). `sink_mask(valid, window, sink_positions)` is
`causal_mask(valid, window=window)` with the key columns in `sink_positions` added back for
every query at or after them, never for a padded query and never from a padded key.
`evaluate(model, slice_ids, window, sink_positions)` takes the `S + 1` slice on the CPU,
runs it on the model's device, scores its `S` positions in one forward per mask, and returns `window_only`, `with_sinks` and
`full_context` (the plain causal mask, no window) as floats. The harness calls it seven
times, with other windows and other retained positions (section 8), so nothing in either
function may assume the trace's window or its sink positions.

**Configuration.** The provided loader rejects an invalid shape when the config is read: a
`sliding_window` below 1; `attention: mla` without a `d_c` of at least 1, without an even
`d_r` of at least 2, or without `pos_encoding: rope`; a `d_c` or `d_r` under `attention: mha`;
and a `layer_types` with a length other than `n_layers`, a value other than
`sliding_attention` or `full_attention`, a `sliding_attention` layer with no
`sliding_window`, or a `sliding_window` with no `sliding_attention` layer to use it. The
config tests therefore pass from the start.

## 6. How to run the tests

```
pytest -q
```

In the starter this reports 74 failures and 117 passes. That is the expected
starting state, not a broken checkout. Most failures are `NotImplementedError` from your
stubs, among them tests in `tests/training/test_trainer.py`, `tests/week02/test_measure.py`
and `tests/week03/test_compare.py`: that code is earlier canonical work you do not write,
but it builds a `Transformer`. The other `tests/week03/test_compare.py` failures are
`subprocess.CalledProcessError`: those tests run Week 3's comparison, which trains through
your model files in a separate process, and that process stops at your stubs. The passes are
the parts you do not rewrite (the embeddings, `CausalSelfAttention`, `RMSNorm`, `MLP`, the
config, data and script tests), and the tests of the earlier weeks' scripts and of this
week's provided code that need no stub, such as `load_trace`, the command line and the
window-tradeoff run. While you work,
`pytest tests/model tests/week04 -q` runs this week's tests alone.

The public tests are part of the pass, but passing them is not enough: grading also runs a
hidden suite on the same files and checks your evidence (section 10).

Run the tests on your laptop. On the cluster they run as a CPU job, which starts sooner than
a GPU job:

```
scripts/run.sh job --partition=cpu --gres=none --cpus-per-task=4 --time=00:15:00 -- python -m pytest tests -q
```

## 7. The run

Run everything from the repository root. How to keep your clone on the cluster up to date
is the same as in Week 2 (`exercises/week-02/README.md`, section 7, "Working on the
cluster").

Two configurations. `configs/week-04.yaml` is the graded measurement shape: eight layers,
`d_model` 2048, sixteen heads of 128, `d_ff` 6144, rotary, at batch 4 and sequence length
4,096. It is wider than the course model (`d_model` 512) so that its matrix multiplications
give the GPU enough work to fill it. Its weights stay at their random initialization, since
nothing trains. `configs/week-04-debug.yaml` is the CPU smoke shape: `d_model` 256, two
layers, sequence length 512, batch 2. Nothing trains, so their `max_steps`, `log_interval`
and `warmup_steps` sit at the smallest values the config accepts. No step is ever taken.

**The smoke run.** Check that your code runs at all on the CPU first, under a minute for
all 24 points, then the window-tradeoff run into the same directory:

```
python exercises/week-04/compare.py --config configs/week-04-debug.yaml --device cpu \
    --out runs/week-04-smoke
python exercises/week-04/window_tradeoff.py --out runs/week-04-smoke --device cpu
```

The protocol prints one line per point (arm, backend, served or refused, mask, stored cache
elements, latency, peak memory, MFU), a line each for the compiled point and the matmul
ceiling, one line per decode point (form, cache length, cache and read MiB, step time,
bandwidth), and the sink perplexities. On the CPU the peak memory, the MFU, the compiled
point, the ceiling and every decode time print as `-`, and the window-tradeoff run records
every kernel as `cuda_unavailable`. Its other two sections are the same as on a GPU. The
smoke shape's 512 positions are fewer than the arms' window of 1,024, so on the CPU a
windowed arm is plain causal attention given as an explicit mask: the smoke run checks
that your code runs, not what the window does. SDPA prints warnings
about kernels it did not use, such as "Flash attention requires q,k,v to have the same last
dimension". They are expected: they go with the points a backend refused.

**The graded run** needs a GPU, so it runs as two batch jobs in the default 30-minute queue.
Both write to `evidence/week-04` and read the course assets from `assets/week-04` by
default:

```
scripts/run.sh job -- python exercises/week-04/compare.py --config configs/week-04.yaml \
    --peak-flops <BF16 dense FLOP/s> --peak-bandwidth <HBM bytes/s> \
    --peak-source "<where each number comes from>"
scripts/run.sh job -- python exercises/week-04/window_tradeoff.py
```

Each job prints its job id and writes its log to `logs/lme-job-<job id>.out`. `squeue --me`
shows whether it is queued or running. The window-tradeoff run does not read the protocol's
output, so the two jobs may run at the same time. On UC3's H100 the protocol takes about
two minutes, most of it in the `MATH` points, and the window-tradeoff run about a minute,
plus the time in the queue.

**The peaks.** On a GPU, `compare.py` refuses to run without `--peak-flops`,
`--peak-bandwidth` and `--peak-source`, and it takes the three together or not at all. There
is no default, because an MFU and a ridge mean something only against the peaks of the
device that actually ran, at the precision it ran. Choosing them is part of the exercise:
give the BF16 dense peak in FLOP/s and the HBM bandwidth in bytes/s as plain numbers,
written like `1e15`, and say in `--peak-source`, in your own words, where each came from.
Three facts help:

- UC3's GPU queues allocate an H100 SXM5 with 94 GB of HBM (`nvidia-smi` reports it as
  "NVIDIA H100" with 95,830 MiB). The lecture's reference figures describe the 80 GB H100
  SXM. The two parts have the same 132 SMs and the same maximum SM clock, 1,980 MHz, so
  their dense BF16 peak is the same. Their memory differs, so the bandwidth of yours is not
  the lecture's.
- NVIDIA's headline BF16 figure for the H100 SXM, 1,979 TFLOP/s, is quoted with 2:4
  structured sparsity. A sparse peak is valid only for an operation that satisfies the
  sparsity convention, and a masked dense square does not. The protocol records
  `sparsity_convention` `dense`.
- Rather than search for this part's figures (a search for a 94 GB H100 finds the H100
  NVL, a different part), compute the theoretical bandwidth from the memory itself. On a
  GPU node, `nvidia-smi` prints the part's maximum SM clock and maximum memory clock:

  ```
  scripts/run.sh job -- nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.memory --format=csv
  ```

  The memory bus is 6,016 bits wide, as NVML reports it on UC3's nodes. `nvidia-smi` does
  not print it. HBM transfers data twice per clock on every bit of the bus.

Each job's log begins with a line naming the job, its node and its commit, followed by the
`nvidia-smi -L` line naming the GPU. If that line names a different device, run the
protocol again with that device's peaks.

**Precision.** Every prefill point runs in bf16 under autocast, matching the BF16 dense
peak, and the matmul ceiling and the decode steps run on bf16 tensors. The schema pins
`protocol.dtype`, so an fp32 record is invalid. The sink perplexities are a quality number,
computed at the model's own precision. Mixed precision is Week 5's.

**Budget.** 24 points of 25 forwards each at batch 4 and sequence length 4,096, the
compiled point's 25 more, three model constructions and one compilation: about 1e16 FLOPs
if every point is served, well inside the one-hour ceiling. The ceiling and the decode steps
add little to that. There are no checkpoints and nothing to delete afterwards except
`runs/week-04-smoke/`. `runs/` is scratch, not evidence.

## 8. The measurement protocol

The protocol is `w04-attention` version 3, implemented in `exercises/week-04/compare.py`.
The schema pins its constants, so a record that deviates fails validation before it is
written: `id`, `version`, `dtype` `bf16`, the six `arms`, the four `backends`, the two
`interfaces`, `traffic_model` `weights-once-plus-stored-cache`, `sparsity_convention`
`dense`, `flop_convention` `dense-total-with-semantic-attention`, the shared timing boundary
`warmup` 5 and `repeats` 20 (`WARMUP_FORWARDS` and `TIMED_FORWARDS`), and the sizes of the
three context measurements below. The peaks, their source, and the trace's window and sink
positions are recorded, not pinned.

| Arm | `attention` | `n_heads` | `n_kv_heads` | `d_c` | `d_r` | `window` |
|---|---|---|---|---|---|---|
| `mha-dense` | `mha` | 16 | 16 | — | — | none |
| `mha-window` | `mha` | 16 | 16 | — | — | 1024 |
| `gqa4-dense` | `mha` | 16 | 4 | — | — | none |
| `gqa4-window` | `mha` | 16 | 4 | — | — | 1024 |
| `mla-dense` | `mla` | 16 | — | 512 | 64 | none |
| `mla-window` | `mla` | 16 | — | 512 | 64 | 1024 |

Every head is 128 wide on the graded shape, and the window is a quarter of its sequence.
Latent attention stores 576 values per token per layer there, against 4,096 for multi-head
attention.

Each arm is requested against `MATH`, `EFFICIENT_ATTENTION`, `FLASH_ATTENTION` and
`CUDNN_ATTENTION`: **24 points over three model constructions**, in `ARMS` order and, within
an arm, `BACKENDS` order. Every point is one forward over the whole sequence, a prefill. The
provided code builds one model per kind from its dense arm, with no configured window, and
the windowed arm reuses that model, so the two differ only in the mask and in how it
reaches the kernel. A dense arm is forwarded with no mask (`mask=None`), so the backend
applies causality itself (`is_causal`) and may skip the masked half of the square. A
windowed arm is forwarded with the band as an explicit mask, because SDPA has no window
argument. Each point records which in `mask`: `is_causal` or `explicit`. Every point sees
the same batch, drawn once under the config's seed, and the provided code calls your
`measure_arm` for it.

*Which* backend refuses *which* shape is an observation, not an expectation, and no backend
is guaranteed to serve any shape. Some points may refuse, on a GPU as well as on the CPU. A
refusal is data to record, not a defect in your code. Read each refusal's message beside the
point's `mask`: which property of the shape or the call does the kernel object to?

Each point carries its shape (`device`, `batch_size`, `sequence_length`, `window`, `mask`,
the head counts, `head_dim`, `d_c`, `d_r`), an `analytic` block (`stored_cache_elements`,
`cache_bytes` and both attention FLOP counts), your measurement, and a `roofline` block. The
roofline counts model FLOPs: the harness takes your `forward_matmul_flops(...)["total"]`,
swaps its realized attention term for the semantic one, and divides by the batch's tokens.
A point therefore earns MFU only for the pairs its mask leaves valid, and a windowed point
on a kernel that multiplies the whole square gets no credit for the masked pairs. The
intensity is recorded even for a refused point, since it needs no measurement, and so is the
ridge when peaks were given. On the CPU there are no peaks, so the ridge, both achieved rates
and the MFU are null, while latency and intensity are still real.

**Three context measurements.** Beside the 24 points the harness runs three more. Each
needs a GPU: on the CPU it records `reason` `cuda_unavailable` and null numbers.

- **The matmul ceiling** (`ceiling`). One 8192 × 8192 BF16 matrix multiplication, timed
  with the same warm-up and repeats on a synchronized device: its achieved FLOP/s and its
  `fraction_of_peak` of your declared peak. A matrix multiplication this large is the most
  favorable operation a GPU runs, so this fraction is the practical ceiling for MFU on this
  device. UC3's H100s run under a 415 W power limit (the part allows 700 W), which holds
  their clocks below the datasheet's. That does not change the peak you declare, which
  describes the part: the ceiling measures how much of it this device reaches.
- **The compiled point** (`compiled`). The `mha-dense` arm on its fastest served backend
  once more, with the model under `torch.compile`, timed by your own `measure_arm`. Its
  warm-up forwards absorb the compilation, about 15 seconds. It records `latency_s`,
  `tokens_per_s` and `mfu`, on the same model FLOPs as the eager point.
- **The decode step** (`decode`). One decode step of attention in one layer: one new query
  per sequence, batch 8, against caches of 8,192, 32,768 and 131,072 positions, for four
  forms. `mha` and `gqa4` read their cached keys and values. `mla-absorbed` folds the key
  up-projection into each head's query and the value up-projection into the output, so
  every head attends over the latent itself: multi-query attention over the cache.
  `mla-unabsorbed` rebuilds every head's keys and values from the whole cache on every
  step. The step is plain matrix multiplications and a softmax on random tensors of the
  arm's shape, written to read like the lecture's decode recap, so it uses neither your
  model nor an SDPA backend. Each point records `stored_cache_elements` (from your
  function), `cache_bytes` (what the cache occupies: batch × cache length × stored cache
  elements × 2 bytes), `read_bytes` (what this step reads from the cache), `latency_s`
  (timed like the ceiling), and the achieved bandwidth on `read_bytes` with its fraction of
  your declared bandwidth.
  Absorbed latent attention reads the latent twice, once beside the rotary key for the
  scores and once as the value, so its `read_bytes` exceeds its `cache_bytes`.

**The sink section.** `assets/week-04/sink-trace.json` holds per-layer, per-head attention
mass over a fixed 1,025-token slice beginning at a document start, the evaluation window,
the measured sink positions, the producing configuration, and the SHA-256 of
`assets/week-04/sink-model.pt` and `assets/week-04/sink-slice.npy`. The trace, sink
positions, slice, tokenizer and seed are fixed by the course. The provided code reads the
window (128) and the sink positions from the trace, never from an argument, rebuilds the
model from the trace's configuration, loads the checkpoint, and calls your `evaluate` for
the window-only, with-sinks and full-context perplexities. It then calls `evaluate` again
for two controls and a sweep:

- **Random positions** (`random_positions`, `perplexity_random_positions`): the same window
  with as many positions retained as the trace names sinks, drawn under a fixed seed from
  the positions that are not sinks and lie at least one window before the last scored
  token, so that some query sees each of them only because it is retained. It separates
  "any extra column" from "these columns".
- **Equal cache** (`equal_cache_window`, `perplexity_equal_cache`): the window narrowed by
  as many positions as there are sinks, with the sinks retained, so the cache holds at most
  as many positions as under the window alone (fewer for a query that comes before a sink).
- **The sweep** (`sweep`): window-only and with-sinks perplexity at windows 64, 128, 256
  and 512.

Full context is the reference both windowed numbers are read against. It keeps up to 1,024
positions, so it is not an equal-cache competitor. Every number here is the same frozen
model on the same slice: the same tokens, scored under different masks. With no trace under
`--asset-dir` the protocol still completes: the section keeps its shape with null
perplexities and `reason` `asset_missing`, and the plot's panel says the same.

Nothing here evicts or caches anything, so no windowed number describes a serving policy.
Positions stay **absolute**, so a late query reading a retained sink sees a large positional
offset (StreamingLLM re-indexes them). The difference between the perplexities is not a
target.

**The window-tradeoff run.** A windowed point of the protocol reaches its kernel as an
explicit mask, and a kernel given an explicit mask multiplies the whole square, so the
window saves no work there. The provided `exercises/week-04/window_tradeoff.py`
(protocol `w04-window-tradeoff` version 1, pinned the same way) shows the other side. It
calls your `causal_mask` and `window_mask_mod`.

- **Kernels.** Attention alone on random bf16 inputs at batch 8, four heads of 128, at
  `(S, w)` of `(1024, 256)` and `(8192, 1024)`: SDPA with the `causal_mask` band pinned to
  cuDNN, and compiled FlexAttention with a causal block mask and with one built from your
  `window_mask_mod`, whose skipped tiles are where the saving comes from. Each point records
  the fraction of pairs the band keeps beside the fraction of tiles computed, and each kernel
  its `device_time_s` (profiler kernel time) and `wall_time_s` (synchronized wall time). The
  first compile is `compile_s`, kept out of both.
- **Cached positions.** Arithmetic, not a measurement: positions kept across eight layers at
  `S=8192`, `w=1024` if each local layer evicted what its window no longer reads, for dense,
  all-local and interleaved (three local then one full, twice). Eviction is Week 11's.
- **The trio.** Three staff models trained at one budget that differ only in reach (dense,
  all-local, interleaved), read from `assets/week-04/window-trio.json` as held-out
  perplexity and mean loss by position bucket. They train at a window of 64 over eight
  layers. Work out with the lecture's reach formula ("Depth Restores Reach") the first
  position from which the all-local model can no longer reach the start of the sequence,
  and check it against the asset's bucket edges. Without the asset the section reports
  `asset_missing`.

## 9. What the record keeps separate

Three things people call "sliding-window attention" are different, and the record keeps them
apart (points 1 to 3). Point 4 is where your window-tradeoff record shows whether a kernel
skips work. These questions are for reading your records. Nothing you write about them is
submitted.

1. **The mask defines semantics only.** Given to a kernel as an explicit mask it still
   costs the whole square. Do not infer lower work from a masked point.
2. **Less attention work needs a kernel that skips out-of-window blocks or tokens.** Without
   one, `realized_attention_flops` is identical for the windowed and dense points of a kind
   while `semantic_attention_flops` falls. On a backend that serves both arms of a kind, is
   the windowed point faster than the dense one? Its MFU counts only the semantic pairs, so
   what happens to its MFU against the dense point's, and why?
3. **A smaller stored cache needs eviction to the same visible set.**
   `stored_cache_elements` is identical for the windowed and dense points of a kind: masking
   a key out does not free it.
4. **Where can a window save work, and what can it cost?** Read your window-tradeoff record
   with these questions:
   - At `S = 8192, w = 1024`, how does the fraction of tiles the window's block mask computes
     compare with the fraction of pairs the band keeps? Does its `device_time_s` fall against
     the causal block mask, and against cuDNN with the band, by a similar factor?
   - At `S = 1024, w = 256`, set each flex kernel's `device_time_s` beside its
     `wall_time_s`. If the two disagree, what is the wall clock measuring that the device
     clock is not, and which of the two answers "is this kernel faster"?
   - Set the protocol's windowed points beside these kernels. Does any kernel here turn the
     window's semantic saving into less time where the protocol's windowed points do not,
     and what does it do that a kernel given an explicit mask does not?
   - In the trio, compare the three models bucket by bucket. In the first bucket no window
     truncates anything, so how far apart are they there, and what does that tell you about
     how large a gap in a later bucket must be before you read anything into it? What can
     one run per arm let you say about interleaving, and what can it not?

   The trio is reported as measured, whatever it shows.

The gap between the semantic and the realized count holds two separate ratios: the window's
own sparsity, and the causal factor, which is there even with no window. Do not multiply
them and call the product "the speed-up".

Cache elements, parameter counts, both FLOP counts and the decode step's bytes are
arithmetic from the configuration and come out the same for everyone. `latency_s`,
`peak_allocated_bytes`, the MFU, the ceiling, the compiled point and the decode times belong
to your device, the backend that served the shape, and your run. The perplexities are one
model over one slice. Three more places to look:

- **The roofline.** Which of your points sit below the ridge, and does the arm or the
  backend that served it move the achieved MFU more? How far is your best eager MFU from
  the matmul ceiling, and how far from the compiled point? What does `torch.compile` fuse,
  and what does the gap between the eager and the compiled point say about where the eager
  forward spends its time?
- **The decode step.** From which cache length on does each form's step time grow in
  proportion to its `read_bytes`, if at all, and what sets the time where it does not? Why
  does a step built from separate matrix multiplications read the latent twice, in both
  latent forms, so that each reads more than it stores, and what would a kernel that fuses
  the two products read? Both forms read the same bytes from the cache. How does the
  unabsorbed step time compare with the absorbed one, and what does it build, write and read
  again on every step that grows with the cache?
- **The sinks.** How far does the window alone move perplexity from the full-context
  reference, and do the retained sink columns move it back toward the reference, leave it,
  or move it away? Do as many random positions do the same, or only the sink positions? At
  equal cache, how does the narrower window with the sinks compare with the window alone?
  How does the gap between the two curves change across the sweep's windows? Positions stay
  absolute here, so what would re-indexing the retained sinks change?

## 10. What to submit

You submit by pointing the branch `submit/w04` of your pair repository on GitHub at the
commit you want graded. The deadline is **Thursday 12 November 2026, 10:00 Berlin time**
(09:00 UTC). The course grades the commit of the last push to `submit/w04` before the
deadline, as GitHub's own record of pushes shows it. Pushes after the deadline are not used,
and commits you never pushed do not count. If you delete `submit/w04` before the deadline,
you have not submitted. Either of you can push it, and the last push counts, so agree on who
submits.

You submit the four files from section 3, plus five evidence files under `evidence/week-04/`:

- `evidence/week-04/experiment.json`, the experiment record;
- `evidence/week-04/comparison.png`, six panels in two groups kept separate: semantic
  results (sink perplexity by window, with the full-context reference and the two controls,
  and semantic against realized FLOPs) and resource measurements (stored cache elements,
  peak allocated bytes for `MATH` against the best fused backend, prefill MFU per arm and
  backend with a star for the compiled point and a dotted line at the matmul ceiling, and
  decode step latency against cache length on log-log axes);
- `evidence/week-04/config.yaml`, the resolved base configuration the six arms came from;
- `evidence/week-04/window-tradeoff.json`, the window-tradeoff record;
- `evidence/week-04/window-tradeoff.png`, the same two groups: semantic results (the trio's
  loss by position) and resource measurements (kernel time, cached positions under
  eviction).

**Step by step.** Work in the clone that holds your finished files, on `attempt/w04`, from
the repository root. The runs write the evidence files on the cluster. If you commit from
your laptop, copy `evidence/week-04/` back first (Week 2's section 7 shows how).

1. Commit the nine files:

   ```
   git add src/llm_engineering/model/attention.py src/llm_engineering/model/transformer.py \
       exercises/week-04/compare.py exercises/week-04/sink_eval.py evidence/week-04
   git commit -m "Week 4 submission"
   ```

2. Take in your partner's commits and push your branch:

   ```
   git pull --rebase
   git push
   ```

3. Check the commit you are on. On your laptop, run `bash scripts/check_submission.sh`. On
   the cluster, run `scripts/run.sh test`. Both check only committed work.
4. Submit the commit you are on:

   ```
   git push --force origin HEAD:submit/w04
   ```

   This creates `submit/w04` on GitHub, or moves it to your commit. `--force` lets the
   branch move to any commit, even to one that does not build on your earlier submission.
5. Check that GitHub has it:

   ```
   git fetch origin
   git rev-parse HEAD origin/submit/w04
   ```

   The two lines must show the same commit.

To resubmit before the deadline, repeat steps 1 to 5 (skip step 1 if nothing changed). The
same command in step 4 moves `submit/w04` to your new commit. Work you commit to
`attempt/w04` after the deadline does not change your submission.

Within a minute of each push to `submit/w04`, your repository's **Actions** tab on GitHub
shows a *Submission check* run for the pushed commit. It runs `scripts/check_submission.sh`,
the same check as `scripts/run.sh test`. Its result is feedback, not your grade. On a commit
whose stubs are still in place, it fails with the failures of section 6.

Both scripts validate their record before writing it, against
`exercises/week-04/experiment-record.schema.json` and
`exercises/week-04/window-tradeoff-experiment-record.schema.json`, so an invalid record is
never written. Read the schemas: they list every required key, type and constant.

A measured value is never a threshold. Nothing asks a latency to beat a number, an MFU to
clear a fraction or reach the ceiling, a backend to serve every shape, a decode step to
reach the bandwidth, or the retained-sink perplexity to fall below the window-only one or
the random-position one. The pass is decided by submission integrity, the public and hidden
tests, and these checks on your evidence:

- both records validate against their schemas;
- `evidence/week-04/comparison.png` and `evidence/week-04/window-tradeoff.png` exist;
- each record's `plot.sha256` is the digest of the plot submitted next to it, so commit the
  plots the runs drew and do not redraw or edit them;
- `evidence/week-04/config.yaml` is the resolved configuration the protocol wrote, so its
  fingerprint is the record's `config_fingerprint`.

## 11. Where to look

- The Week 4 lecture (`#/week-04` on the lecture site): the tabs in section 1, the reference
  GPU and the MFU in *The Memory Wall* ("The H100 SXM is our reference GPU", "Model FLOPs
  utilization (MFU) compares model work with peak"), the decode recap in *Recap & Roadmap*
  ("Decode reads every cached key and value"), the cache counts and the absorbed form in
  *Multi-head Latent Attention* ("MLA caches 576 numbers, not 32,768", "Absorbed MLA runs
  as multi-query attention over the latent"), and the two "Exercise:" slides in its
  *Summary* tab.
- `exercises/week-03/README.md` for the mask rules and the attention you build on, and
  `exercises/week-02/README.md` for the measurement vocabulary (warm-up, synchronized
  timing, peak allocated memory) and working on the cluster.
- Read first: the docstrings and stub messages in `src/llm_engineering/model/attention.py`,
  `src/llm_engineering/model/transformer.py`, `exercises/week-04/compare.py` and
  `exercises/week-04/sink_eval.py`, then `run_protocol` in `compare.py` for how your
  functions are called, `_decode_step` beside it for the four decode forms, then
  `exercises/week-04/experiment-record.schema.json`.
