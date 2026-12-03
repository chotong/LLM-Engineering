# Week 2 exercise: one transformer block

You build a one-head, one-block decoder-only transformer, train it with your own first
training loop, and compare your own cost estimates (parameters, FLOPs, memory) against
three separate measurements. Then you let your model continue a few texts. The mechanisms
are taught in the Week 2 lecture (`#/week-02` on the lecture site). This file is the whole
exercise: what to write, what to leave alone, what to run, and what to submit.

## 1. What this week adds

- Token embeddings and sinusoidal positions (lecture tabs *Token Embeddings* and
  *Positional Embeddings*).
- Single-head scaled causal self-attention (*Self-Attention*).
- One pre-norm block: RMSNorm, residuals, the two-matrix GELU MLP (*Transformer Block*).
- The tied one-block model and the first training loop (*Minimal GPT*).
- Estimate versus measurement: parameter counts, forward-matmul FLOPs, `6NT`, analytic
  memory, and three measurement mechanisms (*Trade-offs Framework*; the tutorial walks
  through the measurements).

Week 3 extends these same files to multi-head attention, the repeated stack and RoPE. Its
starter begins from the course's canonical solution to this week, not from your code.

## 2. What is new in the code you were given

This is the first coding week. Your starter is the course framework you set up in Week 1
(install and setup are in the root `README.md`) plus this week's scaffold.

**Start from `main`.** The `main` branch of your pair repository on GitHub is this starter,
so there is no tag to check out. You work on a branch named `attempt/w02`. One of you
creates it from `main` and pushes it:

```
git switch main
git pull --rebase
git switch -c attempt/w02
git push -u origin attempt/w02
```

If you already have commits on `main`, run the same commands: the new branch keeps them. If
those commits change any file other than the nine in section 10, the check lists them and
says how to undo each.

In every other clone you work in, such as your partner's or your clone on the cluster, fetch
the branch and switch to it:

```
git fetch origin
git switch attempt/w02
```

You both commit to `attempt/w02`. Before you push, commit your work and run
`git pull --rebase`, which puts your new commits on top of your partner's, then `git push`.
If `git pull --rebase` stops on a conflict, edit the files it names, `git add` them, then run
`git rebase --continue`. Section 10 says how to submit.

**Already there from Week 1** (you use these; you do not write them):

- `src/llm_engineering/data/dataset.py` — `TokenWindows` loads the pre-tokenized shard as
  raw `[B,S+1]` windows; `shift_window` splits one into inputs and labels. Read it.
- `src/llm_engineering/utils/config.py` — the typed config (`ModelConfig`,
  `TrainingConfig`, `ExperimentConfig`), `load_config`, `config_fingerprint`. Read the
  dataclasses; your code takes its sizes from them.
- `src/llm_engineering/utils/logging.py` — `append_jsonl` and `read_jsonl`.
- `configs/debug.yaml` (the CPU smoke run on `assets/synth_monad_mini_v1.npy`),
  `configs/base.yaml` (the depth-eight model Week 3 builds on), and the cluster submission
  scripts `scripts/run.sh` and `scripts/slurm/`.
- `tests/data/` and `tests/utils/` — tests of the provided code.

**Arrived this week:**

- The four model and training stubs and `exercises/week-02/measure.py` (section 3); their
  docstrings and error messages say what to build. Their public tests are listed in
  section 3.
- `scripts/train.py` — the training entry point: it builds your `Transformer`, AdamW, a
  warmup-plus-cosine schedule and the data loader, runs your `Trainer`, and writes the run
  directory. Read it to see how your classes are called.
- `scripts/generate.py` — lets a trained model continue a few documents from the data
  (section 7). You only run it.
- `configs/week-02.yaml` — changed from the Week 1 copy: the graded run is now 4,160 steps
  with 416 warmup steps. It reads the full course shard, which `scripts/run.sh setup` links on the cluster
  (root `README.md`, "Where outputs and data live"), so the graded run and the measurement
  protocol run there; on a laptop only `configs/debug.yaml` and its mini shard run.
- `exercises/week-02/experiment-record.schema.json` — the schema your record must satisfy.
- `assets/week-02/reference-experiment.json` and
  `assets/week-02/h100-profiler-trace.json.gz` — a course record of the protocol's
  measurements and a profiler trace from one H100, used as the fallback in section 9 and
  worth opening in any case (section 8).

## 3. What to implement

| Path | What it holds | Public tests |
|---|---|---|
| `src/llm_engineering/model/attention.py` | `causal_attention`, `CausalSelfAttention` | `tests/model/test_attention.py` |
| `src/llm_engineering/model/embeddings.py` | `SinusoidalPositionEmbedding` | `tests/model/test_embeddings.py` |
| `src/llm_engineering/model/transformer.py` | `RMSNorm`, `MLP`, `TransformerBlock`, `Transformer` | `tests/model/test_transformer.py` |
| `src/llm_engineering/training/trainer.py` | `Trainer`, the first optimizer loop | `tests/training/test_trainer.py` |
| `exercises/week-02/measure.py` | your parts of the measurement protocol (section 8) | `tests/week02/test_measure.py` |

A workable order is the table's: attention, positions, the block and the model, the
trainer, then the smoke run (section 7), then `measure.py`.

**You write the model files and the trainer from scratch**: implement each mechanism
yourself behind the public names the stubs declare. In `measure.py` you write only the
functions that raise `NotImplementedError` and the three declarations marked as yours;
everything else in that file is provided.

**What you may use.** Each stub already imports what the course solution uses, for example
`math`, `torch` and `torch.nn.functional as F`. You may import anything else from the
Python standard library, `torch` and `numpy`. Building blocks are fine: `nn.Linear`,
`nn.Embedding`, `nn.Parameter`, tensor operations, `F.gelu`, `torch.softmax` and
`F.cross_entropy`. A library routine that already implements the mechanism you are asked
to write is not: `F.scaled_dot_product_attention`, `nn.MultiheadAttention`, `nn.RMSNorm`,
`nn.TransformerEncoderLayer` and their relatives. The public tests use some of these as
references to compare your code against.

Loading and shifting the token windows is **provided** by
`src/llm_engineering/data/dataset.py`. You do not write it and are not graded on it. Call
`shift_window`, and do not shift a second time.

**What your code must match.** The lecture teaches each mechanism. The points below fix
the names, conventions and settings the course adds to it, and the tests rely on them.

- **Attention.** `causal_attention` is the scaled dot-product attention of the lecture's
  *Self-Attention* tab, with `d`, the last dimension of `q`, in the scale. Its causal mask
  allows the diagonal: position `i` attends to positions `0..i`. `CausalSelfAttention` is
  one head at full width, with four bias-free, square `D x D` projections named `q_proj`,
  `k_proj`, `v_proj` and `o_proj`.
- **Positions.** `SinusoidalPositionEmbedding` computes its `[max_len, d_model]` table
  once, when it is built, and registers it as a buffer named `pe`, so that it is not a
  parameter. Column `2i` of row `pos` holds `sin(pos / 10000 ** (2i / D))`, and column
  `2i + 1` holds the cosine of the same argument. `forward(seq_len)` returns the first
  `seq_len` rows.
- **Norm and MLP.** `RMSNorm` is the norm of the *Transformer Block* tab, with a learned
  gain named `weight` that starts at ones. The `MLP` has two bias-free projections, `fc1`
  from `D` to `d_ff` and `fc2` back to `D`, with the **exact** GELU between them, not its
  tanh approximation.
- **Block and model.** The block is pre-norm, with the attention branch `attn` first and the
  MLP branch `mlp` second: `attn_norm` normalizes the input of `attn`, and `mlp_norm` the
  input of `mlp`. The model holds the embedding table as `token_embedding`, applies
  `final_norm` after the block, and then the vocabulary head `lm_head`. Every RMSNorm
  takes its `eps` from the config's `norm_eps` (`1e-5`). With `tie_embeddings: true`,
  `lm_head.weight` is the embedding table itself (the same tensor, not a copy).
- **Embedding initialization.** Initialize the embedding table from `N(0, 0.02)`. The
  table is also the output head, so its scale sets the first logits: with
  `nn.Embedding`'s default `N(0, 1)`, a fresh model starts at a loss in the hundreds
  instead of about `ln 8192`, which is 9.0.
- **Training step.** `train_step` runs one step of the lecture's training loop (*Minimal
  GPT*, "Training repeats five steps") on one raw `[B, S+1]` batch, on the trainer's
  `device`. The loss is the mean over all `B*S` positions. Every parameter's `.grad` must
  be `None` when the forward pass runs, so clear the gradients to `None`, not to zeros.
  Each call takes one optimizer step and then one scheduler step. It returns
  `{"loss": ..., "lr": ...}`, with the learning rate that update used.
- **Training loop.** `train` takes exactly `config.max_steps` steps, counted in the
  attribute `step`, which starts at 0 and which `scripts/train.py` reads after the run.
  When the loader runs out, `train` starts it again from the beginning. Every
  `config.log_interval` steps it appends one line to `metrics.jsonl` in the run directory,
  with the fields `step`, `loss`, `lr`, `tokens` (the input tokens trained on so far,
  `B*S` per step) and `elapsed_s` (the seconds since `train` started).

Grading also runs a separate hidden test suite on the same files.

## 4. What not to change, and what you can ignore

The five files in section 3 and the evidence files in section 10 are your submission. Do
not edit any other file; your code must work with the provided versions.

- **Read, do not change:** `src/llm_engineering/data/dataset.py`,
  `src/llm_engineering/utils/config.py`, `src/llm_engineering/utils/logging.py`,
  `scripts/train.py`, `configs/week-02.yaml`, and
  `exercises/week-02/experiment-record.schema.json`.
- **In `exercises/week-02/measure.py`, change only your parts:** the functions that raise
  `NotImplementedError` and the three declarations under "Your declarations". Keep the
  protocol constants at the top (`PROTOCOL_ID` through `KAPPA`) as they are: the schema pins
  the same values, so a changed constant invalidates the whole record.
- **Run, do not change:** `scripts/run.sh`, `scripts/slurm/`, `scripts/generate.py`, and
  the public tests.
- **Ignore this week:** everything else under `src/llm_engineering/` (the tokenizer
  bridge, the checkpoint, seeding and plotting helpers the scripts use, and the empty
  packages later weeks fill) and the container build files. You get token IDs and build no
  tokenizer.

## 5. The binding shapes and contracts

Every test and the experiment record assume this notation:

- a raw training window has shape `[B,S+1]`;
- `inputs = raw[:, :-1]` and `labels = raw[:, 1:]` both have shape `[B,S]`;
- hidden states have shape `[B,S,D]`;
- logits have shape `[B,S,V]`;
- `S` always means the model sequence length after the shift.

`causal_attention` takes `[..., S, d]` queries, keys and values; `CausalSelfAttention`,
`RMSNorm`, `MLP` and `TransformerBlock` map `[B,S,D]` to `[B,S,D]`; `Transformer` maps
`[B,S]` int64 token IDs to `[B,S,V]` logits. The logits at position `i` are scored against
`labels[:, i]`, which is raw token `i + 1`.

## 6. How to run the tests

```
pytest tests/model tests/training tests/week02 -q
```

In the starter every test under those three directories fails with
`NotImplementedError`. That is the expected starting state, not a broken checkout: each
failure names a public surface you have not implemented yet. `tests/data/`, `tests/utils/`
and `tests/scripts/` cover provided code and pass from the start. The public tests are
feedback while you work, not your grade.

Run the tests on your laptop. On the cluster they run as a CPU job (section 7).

## 7. The run

Run everything from the repository root. First the ten-step CPU smoke run, to check that
your code runs at all; then submit the graded run to the cluster:

```
python scripts/train.py --config configs/debug.yaml
scripts/run.sh train configs/week-02.yaml
```

The smoke run prints only the configuration fingerprint, no losses. It worked if it ends
without an error and `runs/debug/` then holds `config.yaml`, `checkpoint.pt`, `loss.png` and
a `metrics.jsonl` that ends with ten new lines, one per step. Read the losses there. A rerun
appends to that file, so delete `runs/debug/` first if you want a fresh one.

The second command submits a batch job and prints its job id; its log is
`logs/lme-job-<job id>.out`, and `squeue --me` shows whether it is still queued or running.
The graded run trains 4,160 steps of 32 × 1,024 tokens: 136 million tokens, 20 per
parameter of the 6,817,280-parameter model, the compute-optimal ratio Chinchilla measured.
It takes about 2 minutes on one H100, startup included. Every run must stay under the
course's one-hour student-GPU budget. It writes `runs/week-02-one-block/config.yaml`,
`runs/week-02-one-block/metrics.jsonl`, `runs/week-02-one-block/checkpoint.pt` and
`runs/week-02-one-block/loss.png`. That directory is scratch space; do not commit it.

Two coarse checks that your loop is sound, not targets: the first logged loss sits near
`ln 8192`, about 9.0, the loss of a uniform guess over the vocabulary; a correct run ends
near 6, and one that ends far above 7 points to a bug.

**See what your model learned.** Once the graded run has finished, let the model continue
the first few documents of the data, and compare with an untrained model of the same shape:

```
scripts/run.sh job --partition=cpu --gres=none --time=00:10:00 -- python scripts/generate.py --run-dir runs/week-02-one-block
scripts/run.sh job --partition=cpu --gres=none --time=00:10:00 -- python scripts/generate.py --run-dir runs/week-02-one-block --untrained
```

Both run on the CPU queue, because sampling a few short texts needs no GPU.

Each prompt is printed with the model's continuation and the real one. Expect locally
plausible word sequences rather than sense: one block with one head sees little. Keep the
output. The models you train in later weeks continue the same prompts, which makes the
progress easy to see. `--temperature 0` picks the most likely token every time, and
`--help` lists the other options.

**Optional: Weights & Biases.** `--wandb <project>` makes `scripts/train.py` copy the
finished run's config, metrics and loss plot to a run in that W&B project. On the cluster,
the flag goes to the script, so submit the run as a job:

```
scripts/run.sh job -- python scripts/train.py --config configs/week-02.yaml --wandb llm-engineering
```

The run directory stays the record that counts, and nothing in the grading uses W&B. The
course image on the cluster has `wandb`: put `export WANDB_API_KEY=<your key>` in
`~/.bashrc` on the login node (the key is on <https://wandb.ai/authorize>). On your laptop,
`pip install wandb` and `wandb login` once. With `WANDB_MODE=offline` set, the run is only
written under the run directory, and `wandb sync` uploads it later, once you are logged in.

### Working on the cluster

The graded run, the protocol and `scripts/run.sh test` read the files in your clone on the
cluster (`CLUSTER.md`, Part D). Pick one of two ways to keep that clone up to date.

- **Edit on the cluster with VS Code (recommended).** Install the *Remote - SSH* extension,
  add the `Host uc3` entry from `CLUSTER.md` step B3 to your `~/.ssh/config`, run
  **Remote-SSH: Connect to Host...** and choose `uc3`. VS Code asks for your OTP and your
  service password. Then open your clone: `ws_find lme` prints your workspace, and your
  clone is the folder inside it. You now edit the files where the jobs read them, and you
  commit and push from there with the key from `CLUSTER.md` step D1. VS Code's terminal
  runs on the login node, so use it only for `git`, `scripts/run.sh` and `squeue`, never
  for tests or training (`CLUSTER.md`, B4). Do not run AI coding agents in this window:
  the cluster terminates processes that use a lot of CPU or memory on the login node. The
  bwHPC wiki describes this setup: <https://wiki.bwhpc.de/e/Development/VS_Code>.
- **Edit on your laptop and copy.** Your laptop clone is then the one you commit from. From
  its repository root, copy your code into the cluster clone before you submit a job:

  ```
  rsync -av src exercises tests uc3:"$(ssh uc3 ws_find lme)/<repository name>/"
  ```

  It overwrites those three folders' files on the cluster, so never edit on the cluster
  as well. Copy the protocol's outputs back the same way before you commit them. In a
  fresh clone the folder does not exist yet, so create it first:

  ```
  mkdir -p evidence/week-02
  rsync -av uc3:"$(ssh uc3 ws_find lme)/<repository name>/evidence/week-02/" evidence/week-02/
  ```

  Check your submission on the laptop with `bash scripts/check_submission.sh`. It calls
  `python`, so run it in the environment you installed the framework into
  (`pip install -e ".[dev]"`, root `README.md`), which has `torch`. The files you copied
  into the cluster clone, and the protocol's own outputs there, make `git pull` in that
  clone refuse to run. To bring it back to your pushed commits, run `git fetch` and then
  `git reset --hard @{u}` in it. This discards those files, which are now in your commits
  anyway.

Either way, run the public tests on the cluster as a CPU job, which starts sooner than a GPU
job:

```
scripts/run.sh job --partition=cpu --gres=none --cpus-per-task=4 --time=00:15:00 -- python -m pytest tests/model tests/training tests/week02 -q
```

## 8. The measurement protocol

The protocol is `w02-measure` version 1, implemented in `exercises/week-02/measure.py`.
Its constants are fixed, and the schema pins them:

| Constant | Value | Meaning |
|---|---|---|
| `warmup_steps` | 5 | untimed training steps before each measurement |
| `timed_steps` | 10 | the timed, memory-scoped training steps |
| `profiler_forward_passes` | 3 | forward passes in the profiler capture |
| `batch_sizes` | `[8, 16, 32, 64]` | the sweep |
| `dtypes` | `["fp32", "bf16"]` | the required precisions |
| `window_start`, `windows` | 0, 1600 | the data slice: the shard's first 1,600 windows |
| reference arm | `B=32`, `fp32` | used by the profiler and the memory gap |
| `kappa` | 4 | the saved-activation coefficient |

The four batch sizes crossed with the two dtypes are the eight required **arms**, in the
order `(8, fp32), (8, bf16), (16, fp32), …, (64, bf16)`. Every arm holds the model, the
sequence length, the data slice and the warmup fixed. A `bf16` arm runs the same fp32 model
under `torch.autocast(dtype=torch.bfloat16)`: the parameters and gradients stay fp32 (4
bytes each, with no separate master copy), and the activations and attention matrices are
2 bytes wide.

**What is provided and what you write.** The provided code builds each arm, runs the
protocol, assembles and validates the record, draws the plot, copies the run files and
prints a summary of your numbers. Read it to see how your functions are called. You write
three things:

1. **The analytic model**, from the configuration alone, before anything runs. One
   multiply-add is two FLOPs. With batch `B`, length `S`, `L` blocks, width `D`, MLP width
   `d_ff` and vocabulary `V`:

   - `count_parameters`: tied `VD + L(4D^2 + 2D d_ff + 2D) + D`; untied adds another `VD`.
     The Week 2 config gives 6,817,280 tied and 11,011,584 untied; `configs/base.yaml`
     (eight blocks) gives 25,174,528 tied. Work out where each term comes from in your
     model: the test compares the count with your built model's.
   - `forward_matmul_flops`: `projections` `8BSLD^2`, `attention` `4BS^2LD`, `mlp`
     `4BSLD d_ff`, `vocab` `2BSVD`, and their `total`.
   - `six_nt_flops(N, T)` is `6NT`, the coarse dense, parameter-dominated training
     estimate, kept separate from the component count. The record gives it for one
     optimizer step's tokens and for the whole configured run.
   - `memory_buckets`, in bytes, with `P` the model's parameter count: `parameters`
     `P b_param`, `gradients` `P b_grad`, `adam_moments` `2P*4`, `master_weights` `P*4`
     only if the implementation keeps an FP32 master copy (`master_weights: 1`, else 0),
     `activations` `kappa B S D L b_act`, `attention` `n_attn B L S^2 b_attn`, `logits`
     `B S V b_logits`, and their `total`. The widths come from the `assumptions` the
     provided code passes for each arm.

2. **Two of the three measurements.** Each mechanism owns exactly one thing, and no
   mechanism's number stands in for another's:

   - `profile_forward_flops` uses `torch.profiler`, with FLOPs requested, over three
     forward passes at the reference arm with no backward pass. It owns operator events and
     supported-operator FLOP estimates.
   - `benchmark_steps` owns tokens per second and the memory peaks. It runs the five warmup
     steps untimed and then times the ten timed steps in a warmed, synchronized region. Reset
     the allocator's peak statistics before the timed steps and read both peaks, allocated
     and reserved, after them. The lecture's *Trade-offs Framework* tab and the *CUDA
     semantics* notes below say how.
   - The third mechanism, the analytic model, is item 1.

3. **Your declarations**, at the top of `measure.py`:

   - `N_ATTN`, the number of full `[S,S]` attention matrices you count as resident: `2`
     for the conservative naive count, `1` under an inspected naive backend, `0` under a
     fused full-matrix kernel. The schema admits all three and the starter does not choose
     for you. Set it before the first protocol run: while it is `None`, the protocol stops
     with a `ValueError` before it prints anything. `kappa` is not a choice: it stays at 4.
   - `FLOPS_GAP_EXPLANATION`: why your analytic forward FLOP total and the profiler total
     disagree.
   - `MEMORY_GAP_EXPLANATION`: why your analytic bucket total at the reference arm and its
     measured peaks disagree.

**Read about the profiler and CUDA timing first.** The profiler is the tool you will use
most in this course to find out where time and memory go, so this is the part of
`measure.py` worth your time:

- the recipe *PyTorch Profiler*:
  <https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html>, in particular
  the sections on analyzing execution time, memory and using the tracing functionality;
- the API reference of `torch.profiler.profile`, `ProfilerActivity`, `key_averages` and
  `export_chrome_trace`: <https://docs.pytorch.org/docs/stable/profiler.html>;
- *CUDA semantics*, sections *Asynchronous execution* and *Memory management*:
  <https://docs.pytorch.org/docs/stable/notes/cuda.html>. They explain why a GPU timing
  needs `torch.cuda.synchronize()` and why reserved memory exceeds allocated memory.

Try the profiler on its own before you write the function: profile one forward pass of your
model in a REPL, print `prof.key_averages().table(sort_by="cpu_time_total", row_limit=15)`,
and find your matmuls. Then open the supplied `assets/week-02/h100-profiler-trace.json.gz`
in <https://ui.perfetto.dev> and find the same operators on the GPU timeline. You can
export your own trace with `prof.export_chrome_trace("trace.json")`; do not commit it.

**Running it.** After the graded run, run the protocol from the repository root on a
cluster GPU, as a batch job. Submit it once the graded run has finished, or put
`--dependency=afterok:<job id of the graded run>` after `scripts/run.sh job` and before the
`--` to start it only after that run succeeds. It reads the run's files. Its log is `logs/lme-job-<job id>.out`:

```
scripts/run.sh job -- python exercises/week-02/measure.py --config configs/week-02.yaml --run-dir runs/week-02-one-block --out evidence/week-02
```

`main` also takes `--device`. Point `--run-dir` at the completed graded run: it supplies
the record's `training_run` fields and the two run files copied under `--out`, next to the
plot and the record.

The first run, with `N_ATTN` set and the two explanations still `None`, prints a summary
of your numbers to the log: the analytic and profiler FLOPs with the profiler's operators,
the reference arm's memory buckets next to its measured peaks, and every arm's loss,
throughput and peak. Then it stops. It has already written the plot and copied
`metrics.jsonl` and `config.yaml` into `--out`, but it writes no record and exits with
status 1, so the job shows as `FAILED`. That is expected. Read the summary, write the two
explanations, and run the protocol again: the second run writes the record, which is
validated against the schema before it is written. The protocol takes about a minute on
an H100, and its FLOP counts and memory peaks repeat from run to run.

**The two gap explanations** are required. The schema checks only that each is at least
40 characters long. Each should cite the numbers it explains. Tutors read the explanations
and discuss them in the tutorial. The record repeats the numbers each explanation is
about: for the FLOPs, `analytic.forward_flops.total` and `profiler.flops_total`; for the
memory, the reference arm's bucket `total` and its `peak_allocated_bytes` and
`peak_reserved_bytes`. Each explanation is yours: work it out from your own numbers and your
own stated assumptions. Questions to start from:

- **FLOPs.** What exactly does each of the two totals count, and does that account for the
  ratio between them? Which operators does the profiler list, and which of your model's
  operations are missing from that list?
- **Memory.** What does your analytic model account for that the device holds during a
  training step, and what does it not? Which of the two measured peaks should your bucket
  total be read against, and why?

A sanity check on the sweep, not a result to report: on a GPU, a `bf16` arm should run
clearly faster than the `fp32` arm at the same batch size, and peak allocated bytes should
grow with the batch. If they do not, check your memory scope and your synchronization before
explaining anything. Do not infer a roofline regime or an MFU figure from these results;
Week 4 introduces roofline, fusion, and single-device MFU.

## 9. Precision arms and fallbacks

FP32 and BF16 are the required precisions, and the provided code runs exactly those eight
arms. Do not extend `DTYPES`: the schema pins `protocol.dtypes`, so adding to it
invalidates the whole record. FP16 is not measured this week.

On a machine without CUDA the eight required arms carry `status: "null"` and
`reason: "cuda_unavailable"`, still with measured `loss_mean` and `tokens_per_s` and with
null byte counts: profiler FLOPs and BF16 are measurable on CPU, allocator peaks are not,
and the plot's memory panel is omitted. The provided code handles all of this. This is a
complete, passing record. Your comparison in that case is the supplied
`assets/week-02/reference-experiment.json` and `assets/week-02/h100-profiler-trace.json.gz`,
which the provided code records under `fallback` with `used: true` and the SHA-256 of each
file. The reference record carries one H100's measurements (its arms, profiler totals and
memory peaks) and no explanations: read its numbers and the trace's operator events, and
write both gap explanations of section 8 yourself, from those numbers and your own analytic
model. Substituting those files for an arm you declared as a GPU arm counts toward the pass
only when course staff declare an incident.

## 10. What to submit

You submit by pointing the branch `submit/w02` of your pair repository on GitHub at the
commit you want graded. The deadline is **Wednesday 28 October 2026, 22:00 Berlin time**
(21:00 UTC). The course grades the commit of the last push to `submit/w02` before the
deadline, as GitHub's own record of pushes shows it. Pushes after the deadline are not
used, and commits you never pushed do not count. If you delete `submit/w02` before the
deadline, you have not submitted. Either of you can push it, and the last push counts, so
agree on who submits.

You submit the five files from section 3, plus four evidence files:

- `evidence/week-02/experiment.json` — the experiment record;
- `evidence/week-02/batch_dtype_sweep.png` — tokens/s and peak allocated bytes against
  batch size, one series per dtype;
- `evidence/week-02/metrics.jsonl` and `evidence/week-02/config.yaml` — copied from the
  run directory.

**Step by step.** Work in the clone that holds your finished files, on `attempt/w02`, from
the repository root. The protocol writes the evidence files on the cluster (section 8). If
you commit from your laptop, copy them back first (section 7).

1. Commit the nine files:

   ```
   git add src/llm_engineering/model/attention.py src/llm_engineering/model/embeddings.py \
       src/llm_engineering/model/transformer.py src/llm_engineering/training/trainer.py \
       exercises/week-02/measure.py evidence/week-02
   git commit -m "Week 2 submission"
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
   git push --force origin HEAD:submit/w02
   ```

   This creates `submit/w02` on GitHub, or moves it to your commit. `--force` lets the
   branch move to any commit, even to one that does not build on your earlier submission.
5. Check that GitHub has it:

   ```
   git fetch origin
   git rev-parse HEAD origin/submit/w02
   ```

   The two lines must show the same commit.

To resubmit before the deadline, repeat steps 1 to 5 (skip step 1 if nothing changed). The
same command in step 4 moves `submit/w02` to your new commit. Work you commit to
`attempt/w02` after the deadline does not change your submission.

Within a minute of each push to `submit/w02`, your repository's **Actions** tab on GitHub
shows a *Submission check* run for the pushed commit. It runs `scripts/check_submission.sh`,
the same check as `scripts/run.sh test`. Its result is feedback, not your grade. On a commit
whose stubs are still in place, it fails with the `NotImplementedError` failures of
section 6.

`exercises/week-02/experiment-record.schema.json` lists every required key and type, and
the provided code validates against it and keeps two rules the schema cannot express:
`analytic.memory_buckets` has one entry per arm, in arm order, and `config_fingerprint` is
the value `config_fingerprint` returns, the same one `scripts/train.py` prints.

A measured value is never a threshold: nothing asks your loss to reach a number or your
throughput to beat one. The pass is decided by submission integrity, the public and hidden
tests, a schema-valid record, and the deterministic checks on the evidence files. **A null
measurement passes** when the protocol is the pinned one, the reason is correct, and the
deterministic artifact is correct.

## 11. Where to look

- The Week 2 lecture (`#/week-02` on the lecture site), tabs as in section 1. *Trade-offs
  Framework* works the forward FLOPs at `B=32`, `S=1024`, the numbers the tests check.
- Bonus chapter 1 (tokenization) is required reading; nothing in this exercise depends
  on it.
- Read first: the four stubs and `exercises/week-02/measure.py`, then `scripts/train.py`,
  `src/llm_engineering/data/dataset.py`, and the tests in `tests/model/` and
  `tests/week02/`.
