# Week 3 exercise: multi-head attention and position

You extend Week 2's single attention head into multi-head, grouped-query and multi-query
attention, compose the masks a padded or packed batch needs, repeat the block into a stack,
and rotate position into queries and keys. Then you train six shapes of the same model and
compare what each costs against what it learns. The mechanisms are taught in the Week 3
lecture (`#/week-03` on the lecture site). This file is the whole exercise: what to write,
what to leave alone, what to run, and what to submit.

## 1. What this week adds

- **Multi-head attention**: `n_heads` query heads at the same model width, each over its own
  slice (lecture tab *Multi-Head Attention*).
- **Grouped-query and multi-query attention**: `n_kv_heads` key/value heads, each shared by
  a group of query heads (tab *Grouped-Query Attention*, slide "What GQA Saves").
- **Composed masks**: causality, token validity and one document at a time in one boolean
  mask, with the matching loss boundaries (tab *Causal Masking in Depth*).
- **The full stack**: the Week 2 pre-norm block repeated `n_layers` times, then a final
  RMSNorm (tab *The Full Stack*).
- **Rotary position embeddings (RoPE)** over the full head, and **NoPE**, no position signal
  at all, as choices beside Week 2's sinusoidal rows (tabs *Rotary Position Embeddings* and
  *NoPE & the Design Space*).

## 2. What is new in the code you were given

Your starter is the course's reference solution to Week 2 plus this week's scaffold, not
your own Week 2 attempt. Your Week 2 work stays on your Week 2 branches. You may compare
against it, but nothing this week depends on it.

**Start from the tag.** The Week 3 starter is the tag `starter/w03/v5` in your pair
repository on GitHub. Your Week 2 branches `attempt/w02` and `submit/w02` stay as they are.
This week you work on a new branch named `attempt/w03`. First fetch the tag and check
whether your partner has already created the branch:

```
git fetch origin --tags
git ls-remote --heads origin attempt/w03
```

If the second command prints nothing, the branch does not exist yet. Create it from the tag
and push it:

```
git switch -c attempt/w03 starter/w03/v5
git push -u origin attempt/w03
```

If it prints a line, the branch exists. Then, and in every other clone you work in, such as
your partner's or your clone on the cluster, fetch the branch and switch to it:

```
git fetch origin
git switch attempt/w03
```

If either `git switch` command refuses because files you copied into that clone during
Week 2 would be overwritten, for example `src/` files you copied with `rsync` or untracked
files under `evidence/week-02/`, set them aside with

```
git stash --include-untracked
```

and run the same `git switch` command again.

Your Week 2 work is in the commits you pushed, so nothing is lost.

You both commit to `attempt/w03`. Before you push, commit your work and run
`git pull --rebase`, which puts your new commits on top of your partner's, then `git push`.
If `git pull --rebase` stops on a conflict, edit the files it names, `git add` them, then run
`git rebase --continue`. Section 11 says how to submit.

**Complete, from the Week 2 solution** (you use these, you do not write them):

- `src/llm_engineering/training/trainer.py` and `scripts/train.py`, the training loop and its
  entry point. Every arm of this week's experiment trains through them.
- `exercises/week-02/measure.py`, which still builds Week 2's one-block model through your
  new stack, and `scripts/generate.py`, which lets a trained model continue a few documents.
- Inside your own model files, `RMSNorm`, `MLP` and `SinusoidalPositionEmbedding.__init__`
  are complete. Build around them and do not rewrite them.

**Re-stubbed for Week 3** (yours, section 3): the rest of the three model files. Week 2's
`causal_attention` is gone. `CausalSelfAttention` now takes head counts, a rotary module, a
mask and positions. `SinusoidalPositionEmbedding.forward` takes position ids instead of a
length. `TransformerBlock` takes a `ModelConfig`, and `Transformer` holds a list of `blocks`.

**Changed provided code**: `src/llm_engineering/utils/config.py`. `ModelConfig` now
defaults to the Week 3 base (four heads, eight layers, `rope`). It gains a derived
`head_dim` property (`d_model // n_heads`, not a config field) and an
`architecture_recipe_revision` field, a bookkeeping field that names the shape recipe in
section 7 and that you leave alone. Loading now also
rejects `n_kv_heads < 1`, an `n_heads` not divisible by `n_kv_heads`, and `rope` with an odd
head dimension.

**New files**:

- `exercises/week-03/compare.py`, the comparison protocol. Most of it is provided. You write
  the analytic cost model and three written comparisons (section 8).
- `configs/week-03.yaml` and `configs/week-03-chinchilla.yaml`, the two graded runs.
- `exercises/week-03/experiment-record.schema.json`, the schema your record must satisfy.
- `tests/week03/test_compare.py`. The three files under `tests/model/` are rewritten, and
  `tests/utils/test_config.py`, `tests/conftest.py` and `tests/week02/test_measure.py` are
  adjusted to the new defaults.

`configs/base.yaml` and `configs/week-02.yaml` (one head, one block, sinusoidal) are
unchanged.

## 3. What to implement

| Path | What it holds | Public tests |
|---|---|---|
| `src/llm_engineering/model/attention.py` | `causal_mask`, `CausalSelfAttention` | `tests/model/test_attention.py` |
| `src/llm_engineering/model/embeddings.py` | `SinusoidalPositionEmbedding.forward`, `RotaryEmbedding`, `document_position_ids` | `tests/model/test_embeddings.py`, `tests/model/test_attention.py` |
| `src/llm_engineering/model/transformer.py` | `TransformerBlock`, `Transformer` | `tests/model/test_transformer.py` |
| `exercises/week-03/compare.py` | your parts of the comparison protocol (section 8) | `tests/week03/test_compare.py` |

A workable order: the mask and attention, then the position code, then the block and the
stack, then the three analytic functions in `compare.py` (section 8), then the CPU smoke run
(section 7), which needs all of these.

**You write the model files from scratch**: implement each mechanism yourself behind the
public names and signatures the stubs declare. In `compare.py` you write only the three
functions that raise `NotImplementedError` and the three declarations under "Your
declarations". Everything else in that file is provided. You may add private helpers
(names starting with `_`) to the files you write. Keep every public name and signature the
stubs declare, and do not add files: the submission check fails on any file outside the
paths you submit.

**What you may use.** Each stub already imports what the course solution uses, for example
`torch` and `torch.nn.functional as F`. You may import anything else from the Python
standard library, `torch` and `numpy`. Building blocks are fine: `nn.Linear`,
`nn.Embedding`, tensor operations, and the provided `RMSNorm` and `MLP`. Compute attention
with `torch.nn.functional.scaled_dot_product_attention` (SDPA). The tests compare you
against it, and there is no hand-written softmax path this week. What you may not use is a
library routine that already implements a mechanism you are asked to write: SDPA's
`enable_gqa` argument (the grouping of query heads onto key/value heads is yours),
`nn.MultiheadAttention` and `F.multi_head_attention_forward`, `nn.TransformerDecoderLayer`
and its relatives, and any ready-made rotary embedding, such as the ones in
`transformers`. The public tests use some of these as references to compare your code
against.

**What your code must match.** The lecture teaches each mechanism. The points below fix the
names, conventions and settings the course adds to it, and the tests rely on them.

- **Names.** The tests reach these attributes, so keep them: `q_proj`, `k_proj`, `v_proj`,
  `o_proj` and `rotary` on the attention, `attn_norm`, `attn`, `mlp_norm` and `mlp` on a
  block, and `token_embedding`, `position_embedding`, `blocks`, `final_norm` and `lm_head` on
  the model.
- **Attention.** `CausalSelfAttention(d_model, n_heads, n_kv_heads=None, rotary=None)` has
  four bias-free projections. `q_proj` and `o_proj` map `D` to `D`. `k_proj` and `v_proj` map
  `D` to `n_kv_heads * head_dim`, with `head_dim = D // n_heads`. `n_kv_heads` defaults to
  `n_heads`.
- **Which query heads share a key/value head.** Consecutive query heads share one: with
  `g = n_heads // n_kv_heads`, query heads `0 .. g-1` read key/value head 0, the next `g`
  read key/value head 1, and so on.
- **The mask and padded rows.** Section 5 gives the mask's rule and its polarity. A query
  row with no allowed key, such as a padded token's, comes out of the attention as exactly
  zero, and the output stays finite.
- **RoPE.** `RotaryEmbedding(dim, max_len, theta=10000.0)` holds float32 `cos` and `sin`
  tables of shape `[max_len, dim // 2]` as non-persistent buffers, so RoPE adds no
  parameters and no `state_dict` entries. Section 5 gives the pairing, the frequencies and
  the direction of the rotation. `forward(x, position_ids)` returns `x`'s shape and dtype,
  and a position at or beyond `max_len` raises `IndexError`. Do not clamp it. Attention
  rotates the queries and the keys of every head, after the split into heads and before the
  scores, never the values. Without `position_ids` the positions are `0 .. S-1`.
- **Where position enters the stack.** Under `rope`, each `TransformerBlock` builds its own
  `RotaryEmbedding` over `config.head_dim`, `config.max_context_length` positions and
  `config.rope_theta`, and `position_embedding` is `None`. Under `sinusoidal`,
  `position_embedding` is a `SinusoidalPositionEmbedding` over
  `config.max_context_length` positions and `config.d_model` columns. Its rows are added to
  the token embeddings as they are, with neither scaled, and no block has a rotary module.
  Under `nope` there are no position rows and no rotary tables. `Transformer.forward`
  passes the same mask and the same position ids to every block.
- **Initialization.** Initialize the token embedding table from `N(0, 0.02)`, as in Week 2.
  The table is also the output head, so its scale sets the first logits: a fresh model starts
  at a loss of about `ln 8192`, which is 9.0. Every `nn.Linear` keeps PyTorch's default
  initialization.
- **The stack.** `lm_head` is a bias-free `nn.Linear(D, V)`. With `tie_embeddings: true`,
  `lm_head.weight` is the embedding table itself.
  Every RMSNorm takes its `eps` from `config.norm_eps`. The stack must still build Week 2's
  one-head, one-block, sinusoidal shape. Exact parameter counts: 25,174,528 for the base
  config, 23,077,376 at `n_kv_heads: 2`, 22,028,800 at `n_kv_heads: 1`, and 6,817,280 for the
  Week 2 shape.
- **Packed batches.** `document_position_ids` turns `[B,S]` document ids into positions that
  count from 0 and restart wherever the id changes.

Grading also runs a separate hidden test suite on the same files.

## 4. What not to change, and what you can ignore

The four files in section 3 and the evidence files in section 11 are your submission. Do
not edit any other file. Your code must work with the provided versions.

- **Read, do not change:** `src/llm_engineering/utils/config.py`,
  `src/llm_engineering/training/trainer.py`, `scripts/train.py`, the configs, and
  `exercises/week-03/experiment-record.schema.json`. Inside your model files, keep the
  complete `RMSNorm`, `MLP` and `SinusoidalPositionEmbedding.__init__` as they are.
- **In `exercises/week-03/compare.py`, change only your parts:** the three functions that
  raise `NotImplementedError` and the three declarations under "Your declarations". Keep the
  constants at the top (`ARMS`, `PANELS`, the file names, the protocol id and the KV-cache
  constants) as they are: the schema pins the same values, so a changed constant invalidates
  the whole record.
- **Run, do not change:** `scripts/run.sh`, `scripts/slurm/`, `scripts/generate.py` and the
  public tests.
- **Ignore this week:** `exercises/week-02/measure.py` and the Week 2 evidence under
  `evidence/week-02/` (a staff run, not yours). They keep working once your stack does.

## 5. The binding shapes and contracts

Week 2's shapes still hold: raw windows `[B,S+1]`, `inputs` and `labels` `[B,S]`, hidden
states `[B,S,D]`, logits `[B,S,V]`. Week 3 adds the head axis. The queries have `n_heads`
heads of `head_dim = D // n_heads` and the keys and values `n_kv_heads` heads of the same
width. Head `h` is columns `h·head_dim … (h+1)·head_dim − 1` of its projection's output.
Each head's attention runs over `[B, heads, S, head_dim]`, and joining the heads puts each
back in its own columns of `[B,S,D]` before `o_proj`.

**The mask.** `causal_mask(valid, document_ids=None)` takes `[B,S]` booleans (`True` for a
real token) and optional `[B,S]` document ids, and returns `[B,1,S,S]` booleans:

```
allowed[b,q,k] = valid[b,q] AND (k <= q) AND valid[b,k] AND same_document[b,q,k]
```

`True` means the query may read that key, which is SDPA's polarity. `nn.MultiheadAttention`
uses the opposite convention (`True` blocks), so do not borrow its documentation. Without a
mask, attention is plainly causal. With a mask, the mask alone decides which keys a query
reads. The same mask as an additive `0`/`-inf` tensor gives the same rows, but
`CausalSelfAttention` itself accepts the boolean form only.

For the loss, a label of `-100` marks a target to skip: every padded target and the target
after each document's last token. `cross_entropy` ignores it by default. There is nothing to
implement for this rule: the provided trainer's `cross_entropy` already skips `-100`, and
the tests build such labels themselves. Under packing, positions restart at 0 in every
document (`document_position_ids`), and the mask and positions are built per batch from that
batch's own document ids. Positions must stay below `max_context_length`. The training runs
use unpadded windows of one token stream and call the model without a mask. The mask path is
what the tests check.

**RoPE.** For `d = head_dim` (even) and base `b = rope_theta`, pair `j = 0 … d/2 - 1` has
frequency `omega_j = b^(-2j/d)`. Position `m` rotates the adjacent columns `(2j, 2j+1)` of a
query or key by the angle `m·omega_j`, `(x₀, x₁) -> (x₀cos − x₁sin, x₀sin + x₁cos)`, and
writes them back to the same two columns. The score then depends only on the offset:
`(R_m q)ᵀ(R_n k) = qᵀ R_{n−m} k`.

**Config.** The knobs are `n_kv_heads`, `pos_encoding: sinusoidal | rope | nope`, and
`rope_theta`. RoPE always covers the full head. There is no partial-rotation knob this week.

## 6. How to run the tests

```
pytest tests/model tests/training tests/week03 -q
```

In the starter this reports 43 failures and 18 passes. That is the expected starting state,
not a broken checkout. Thirty-six failures are `NotImplementedError` from your stubs, four
of them in `tests/training`, whose tests fail although the trainer is complete because they
build a `Transformer`. Seven `tests/week03/test_compare.py` tests fail with
`subprocess.CalledProcessError`: they train arms through `scripts/train.py` in a separate
process, and that process stops at your stubbed `Transformer`. The passes are the Week 2
parts you do not rewrite (`RMSNorm`, `MLP`, the sinusoidal table) and the
`test_compare.py` tests that check only the provided harness.
The full suite, `pytest tests/ -m "not external_artifact"`, adds two failures in
`tests/week02/test_measure.py`, which builds a `Transformer` too. The public tests are
part of the pass, but passing them is not enough: grading also runs a hidden suite on the
same files and checks your evidence (section 11).

Run the tests on your laptop. On the cluster they run as a CPU job, which starts sooner than
a GPU job:

```
scripts/run.sh job --partition=cpu --gres=none --cpus-per-task=4 --time=00:15:00 -- python -m pytest tests/model tests/training tests/week03 -q
```

## 7. The run

Run everything from the repository root. How to keep your clone on the cluster up to date
is the same as in Week 2 (`exercises/week-02/README.md`, section 7, "Working on the
cluster").

`configs/week-03.yaml` is the graded configuration: the course base shape, eight layers,
`d_model` 512, four heads and rotary positions, for 2,700 steps. It comes from the course
depth recipe, `d_model = ceil(64L/128)*128`, `n_heads = d_model/128`, `d_ff = 3*d_model`:
`L` = 4, 8, 12, 16 give `d_model` 256, 512, 768, 1024, `n_heads` 2, 4, 6, 8, and `d_ff` 768,
1536, 2304, 3072. `configs/base.yaml` is that recipe at `L=8`. At `L=16` it gives a
176,194,560-parameter tied model. The recipe is a documented convention and nothing more:
no code reads it, and there is no helper that computes it. To try another depth, write the
numbers into a config yourself.

**The smoke run.** It trains all six arms through the provided harness, which calls your
three analytic functions, so it needs the model files and those functions. It takes about
ten seconds on the CPU, mostly process start-up:

```
python exercises/week-03/compare.py --config configs/debug.yaml --device cpu \
    --out runs/week-03-smoke --runs-dir runs/week-03-smoke
```

It prints one line per arm (parameters, KV-cache MiB, final loss and tokens/s) and then
stops with exit status 1, because your three comparisons are still `None`. That is expected.
It worked if it printed six arms. Ignore its prompt to write the comparisons: they come from
the graded run.

**The graded six-arm run.** It took 55 minutes on one H100, longer than the 30-minute default
queue allows, so submit it to the long queue with a 90-minute limit. Its outputs go to
`evidence/week-03` and its runs to `runs/week-03` by default:

```
scripts/run.sh job --partition=gpu_h100 --time=01:30:00 -- python exercises/week-03/compare.py --config configs/week-03.yaml
```

Each job prints its job id and writes its log to `logs/lme-job-<job id>.out`. `squeue --me`
shows whether it is queued or running.

At the end it prints the summary of your numbers to the log and stops with exit status 1,
so the job shows as `FAILED`. That is expected. It has already written
`evidence/week-03/comparison.png` and `evidence/week-03/config.yaml`, and it keeps the
assembled record in `runs/week-03/pending-experiment.json`, but it writes no
`evidence/week-03/experiment.json` while your comparisons are `None`. Read the summary and
the plot, write the three comparisons (section 10), then let the harness finish the record.
If you edit on your laptop, first copy the edited `compare.py` into your clone on the
cluster, the same way as in Week 2 (`exercises/week-02/README.md`, section 7). Finishing
trains nothing, so it runs as a short CPU job:

```
scripts/run.sh job --partition=cpu --gres=none --time=00:10:00 -- python exercises/week-03/compare.py --finish runs/week-03/pending-experiment.json
```

It adds your comparisons, validates the record against the schema and writes
`evidence/week-03/experiment.json`. `--finish` reads the plot from `--out`, so give it the
same `--out` as the run, which by default it is.

**The Chinchilla run.** The base arm trains at 3.51 tokens per parameter, **17.6% of the
Chinchilla-optimal 20**, and the smaller grouped arms at slightly more. That is deliberate:
it keeps all six inside one required run of under an hour. A second required run trains the
base arm alone to 20 tokens per parameter, 15,400 steps, so the short budget can be read
against a compute-optimal one. It took 54 minutes on one H100. It writes to its own
directories, so it does not depend on the six-arm run and the two jobs may run at the same
time:

```
scripts/run.sh job --partition=gpu_h100 --time=01:30:00 -- python exercises/week-03/compare.py --arms mha-rope --config configs/week-03-chinchilla.yaml \
    --out evidence/week-03-chinchilla --runs-dir runs/week-03-chinchilla
```

This record compares nothing, so it has no comparisons and the run writes
`evidence/week-03-chinchilla/experiment.json` directly. It is `mha-rope` because Week 4
starts from that shape, so later weeks compare against it. You do not choose the arm. Give it
its own `--out`: `compare.py` writes fixed file names and would otherwise overwrite the
six-arm evidence.

**The budget plot.** Once both records exist, draw `mha-rope` at both budgets on one axis.
This reads the two records and trains nothing:

```
scripts/run.sh job --partition=cpu --gres=none --time=00:10:00 -- python exercises/week-03/compare.py --plot-budget evidence/week-03/experiment.json evidence/week-03-chinchilla/experiment.json --out evidence/week-03
```

Each run's warm-up and cosine decay stretch over its own `max_steps`, so the two curves are
drawn against tokens seen, not against steps.

A coarse check that the base arm is sound, not a result to match: a correct `mha-rope` arm
ends a little above a loss of 3 at the short budget, and the Chinchilla run near 2.5. If
`mha-rope` ends far above that, suspect your stack before reading any comparison. The other
five arms may end elsewhere. Where they end is what section 10 asks about.

**See what your model learned.** Optionally, before you delete the run directories (section
9), let the Chinchilla model continue the same documents as your Week 2 model:

```
scripts/run.sh job --partition=cpu --gres=none --time=00:10:00 -- python scripts/generate.py --run-dir runs/week-03-chinchilla/mha-rope
```

## 8. The measurement protocol

The protocol is `w03-compare` version 1, implemented in `exercises/week-03/compare.py`. Its
constants are pinned as `const` values in `exercises/week-03/experiment-record.schema.json`,
so a deviating record fails validation before it is written: `id` `w03-compare`, `version`
1, `dtype` `fp32`, `backend` `torch-sdpa-default-dispatch`, and the KV-cache assumptions
`kv_cache_batch_size` 1 (one sequence) and `kv_cache_bytes_per_value` 2 (BF16). The six arms
are pinned too, in this order. Every arm trains the same steps on the same data in the same
order, so only the shape named here differs:

| Arm | `n_heads` | `n_kv_heads` | `pos_encoding` |
|---|---|---|---|
| `mha-rope` | 4 | 4 | `rope` |
| `one-head` | 1 | 1 | `rope` |
| `gqa-2` | 4 | 2 | `rope` |
| `mqa` | 4 | 1 | `rope` |
| `sinusoidal` | 4 | 4 | `sinusoidal` |
| `nope` | 4 | 4 | `nope` |

`mha-rope` is the base arm and appears in all three comparisons. `steps_per_arm`,
`batch_size`, `sequence_length` and `log_interval` are read from the config and recorded
rather than pinned, so the record says what it ran under.

**What is provided and what you write.** The provided code builds each arm's configuration,
trains each arm in a fresh process with `scripts/train.py`, reads back what it logged,
assembles and validates the record, draws the plots and prints the summary. Read it to see
how your functions are called. You write two things:

1. **The analytic cost model**, from the configuration alone, before anything runs:

   - `count_parameters(config)`: the exact number of parameters of the model the
     configuration describes, tied or untied as the config says. The test compares it with
     your built model's `numel`. The counts in section 3 are the ones to reproduce, and the
     depth recipe's `L=16` model has 176,194,560.
   - `projection_parameters(config)`: one layer's attention-projection parameters, as
     `{"qo": ..., "kv": ...}`. `qo` counts the query and output projections together, `kv`
     the key and value projections together.
   - `kv_cache_bytes(config, batch_size, seq_len, bytes_per_value)`: the bytes the keys and
     values cached by every layer occupy, for `batch_size` sequences of `seq_len` positions
     at `bytes_per_value` bytes per value. The harness reports it for one sequence over the
     model's whole context, `model.max_context_length`, not the training `sequence_length`,
     at BF16. For the base arm, `gqa-2` and `mqa` that is 16, 8 and 4 MiB, a count to check
     yours against.

2. **Your declarations**, at the top of `compare.py`: the three comparisons of section 10.

Each arm also reports two measured numbers, `wall_clock_s` and `tokens_per_s`.
`tokens_per_s` covers the second half of the run: from the first logged record with
`step >= max_steps // 2` to the last logged record, the tokens between them divided by the
seconds between them. That window also excludes warmup, which is why the protocol has no
warmup field: `schedule.warmup_steps` is 270 of 2,700 steps, long finished before the window
opens. Read with the record, that is this week's performance report: hardware from
`environment`, dtype, backend, batch size and sequence length from `protocol`, and warmup and
measurement method from this window.

## 9. Precision and the compute budget

Every arm runs in fp32. Do not enable autocast and do not turn on TF32 matmuls: Week 5 owns
mixed precision, and changing precision under one arm makes the six incomparable. The schema
pins `protocol.dtype` to `fp32`, so a record from an autocast run is not valid.

The budget is six arms of 2,700 steps at 32 sequences of 1024 tokens, about 531 million
tokens and roughly 1.0e17 FLOPs in total. The Chinchilla run adds about 505 million tokens
and another 1.0e17 FLOPs. If you shorten a run while debugging, keep at least two logged
records at or after `max_steps // 2`: throughput is measured across that window, and a
`max_steps // log_interval` of 1 leaves it with no width.

Each arm leaves a run directory under `runs/week-03/` holding `config.yaml`, `metrics.jsonl`,
`checkpoint.pt` and `loss.png`, with the arm's saved config beside it. One checkpoint at
this width is about 300 MB (the weights plus AdamW's two moments, all fp32), so the six come
to roughly 1.8 GB, and the Chinchilla run leaves one more. `runs/` is scratch, not evidence:
**delete `runs/week-03/` once `evidence/week-03/experiment.json` is written**,
`runs/week-03-chinchilla/` once its record is, and `runs/week-03-smoke/` with them.

## 10. The three comparisons

Three module constants in `compare.py`, `HEADS_COMPARISON`, `KV_HEADS_COMPARISON` and
`POSITION_COMPARISON`, are yours to write: a paragraph each, in your own words, relating the
analytic numbers to the measured ones. The harness puts them into the six-arm record's
`comparisons` object under `heads`, `kv_heads` and `position`, and writes no six-arm record
while any of them is `None`. Tutors read them and discuss them in the tutorial.

- `HEADS_COMPARISON`: `one-head` against `mha-rope`, the two loss curves against the two
  parameter counts. What differs between one head of width 512 and four of width 128? Does
  the gap between the curves open early and hold, or grow or close as training goes on?
- `KV_HEADS_COMPARISON`: `mha-rope`, `gqa-2` and `mqa`, the `kv` projection parameters per
  layer and the KV-cache bytes against the loss curves and tokens/s. What does each halving
  of the key/value heads do to the loss curve, next to how much cache it saves? Does tokens/s
  move in training at this size?
- `POSITION_COMPARISON`: `mha-rope`, `sinusoidal` and `nope`, the three loss curves. With no
  position signal, what can the `nope` arm still use to tell earlier tokens from later ones?
  Where in training do the three curves separate, and how far apart are they at the end?

These are observations at this size and this step count, from one run per arm, not
thresholds and not rankings that generalize. Say what your numbers show, and say where they
stop: how large would a gap have to be before you would trust it to survive a second seed?

## 11. What to submit

You submit by pointing the branch `submit/w03` of your pair repository on GitHub at the
commit you want graded. The deadline is **Wednesday 4 November 2026, 22:00 Berlin time**
(21:00 UTC). The course grades the commit of the last push to `submit/w03` before the
deadline, as GitHub's own record of pushes shows it. Pushes after the deadline are not used,
and commits you never pushed do not count. If you delete `submit/w03` before the deadline,
you have not submitted. Either of you can push it, and the last push counts, so agree on who
submits.

You submit the four files from section 3, plus seven evidence files. From the six-arm run:

- `evidence/week-03/experiment.json`, the experiment record;
- `evidence/week-03/comparison.png`, one panel per comparison, loss against step;
- `evidence/week-03/config.yaml`, the resolved base configuration the arms came from;
- `evidence/week-03/budget.png`, `mha-rope` at both budgets, loss against tokens.

From the Chinchilla run: `evidence/week-03-chinchilla/experiment.json`, its one-panel
`evidence/week-03-chinchilla/comparison.png`, and `evidence/week-03-chinchilla/config.yaml`.

**Step by step.** Work in the clone that holds your finished files, on `attempt/w03`, from
the repository root. The runs write the evidence files on the cluster. If you commit from
your laptop, copy both evidence directories back first (Week 2's section 7 shows how).

1. Commit the eleven files:

   ```
   git add src/llm_engineering/model/attention.py src/llm_engineering/model/embeddings.py \
       src/llm_engineering/model/transformer.py exercises/week-03/compare.py \
       evidence/week-03 evidence/week-03-chinchilla
   git commit -m "Week 3 submission"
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
   git push --force origin HEAD:submit/w03
   ```

   This creates `submit/w03` on GitHub, or moves it to your commit. `--force` lets the
   branch move to any commit, even to one that does not build on your earlier submission.
5. Check that GitHub has it:

   ```
   git fetch origin
   git rev-parse HEAD origin/submit/w03
   ```

   The two lines must show the same commit.

To resubmit before the deadline, repeat steps 1 to 5 (skip step 1 if nothing changed). The
same command in step 4 moves `submit/w03` to your new commit. Work you commit to
`attempt/w03` after the deadline does not change your submission.

Within a minute of each push to `submit/w03`, your repository's **Actions** tab on GitHub
shows a *Submission check* run for the pushed commit. It runs `scripts/check_submission.sh`,
the same check as `scripts/run.sh test`. Its result is feedback, not your grade. On a commit
whose stubs are still in place, it fails with the failures of section 6.

`compare.py` validates each record against `exercises/week-03/experiment-record.schema.json`
before writing it, so an invalid record is never written. Read the schema: it lists every
required key and every type.

A measured value is never a threshold. Nothing here asks your loss to reach a number, your
throughput to beat one, or one arm to beat another. The pass is decided by submission
integrity, the public and hidden tests, and these checks on your evidence:

- each `experiment.json` validates against the schema;
- `evidence/week-03/comparison.png`, `evidence/week-03/budget.png` and
  `evidence/week-03-chinchilla/comparison.png` exist;
- each record's `plot.sha256` is the digest of the `comparison.png` submitted next to it, so
  commit the plot the run drew and do not redraw or edit it;
- each `config.yaml` is the resolved configuration the run wrote, so its fingerprint is the
  record's `config_fingerprint`.

## 12. Where to look

- The Week 3 lecture (`#/week-03` on the lecture site): the tabs named in section 1, and the
  *Summary* tab's "Six Takeaways" as a checklist before you submit.
- Week 2's instructions, `exercises/week-02/README.md`, for the training entry point, the run
  directory, working on the cluster, and the estimate-versus-measure habit this week's
  comparisons repeat.
- Bonus chapter 2 (long-context position extension) is required reading after this lecture.
  Nothing in this exercise depends on it.
- Read first: the stubs' docstrings and error messages in the three model files, then
  `tests/model/test_attention.py` for the mask cases, then `exercises/week-03/compare.py` for
  how your functions are called and how a record is assembled.
