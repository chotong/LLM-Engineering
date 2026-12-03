# Week 5 exercise: optimization

You write AdamW and Muon, a warmup-stable-decay (WSD) schedule that a decay leg can branch
off, a mixed-precision training step that measures the signals a failing run shows first, and
qk-norm. Then you train four short arms in one GPU job, time one optimizer step, and read your
arms against long runs the staff trained. The mechanisms are taught in the Week 5 lecture
(`#/week-05` on the lecture site).

The starter is the tag `starter/w05/v2` in your pair repository. Work on a branch
`attempt/w05` created from it, as section 2 of `exercises/week-04/README.md` shows for Week 4.

## 1. What this week adds

- **AdamW**: bias-corrected moments, weight decay applied to the weight. Lecture: *Adam, AdamW
  & the Graveyard*.
- **Muon**: orthogonalized momentum for the hidden matrices, AdamW for the rest. Lecture:
  *Muon*, especially "Newton-Schulz makes the matrix sign practical".
- **WSD and branched decay legs**. Lecture: *Schedules*, especially "Branch a decay leg
  without ending the stable run".
- **Run diagnostics**: pre-clip gradient norm, spike score, largest attention logit. Lecture:
  *Reading a Run*, *Loss Spikes & Stability*, and the QK-Clip monitor in *MuonClip at Scale*.
- **Mixed precision** over fp32 master weights, with loss scaling in the training step. Lecture:
  *Mixed Precision*.
- **qk-norm**, ablated at a hot learning rate. Lecture: "Match each control to its
  intervention point" in *Loss Spikes & Stability*.

## 2. Your files

The starter is the course's Week 4 solution plus this week's scaffold, not your own attempt.

| Path | What you do | Public tests |
|---|---|---|
| `src/llm_engineering/training/optimizers.py` | Write `_adamw_update`, `AdamW`, `newton_schulz`, `Muon`, `build_optimizer`, `wsd_with_warmup` and `build_scheduler`. `cosine_with_warmup` is complete. | `tests/training/test_optimizers.py` |
| `src/llm_engineering/training/trainer.py` | Write `spike_score` and `Trainer.train_step`. The loss scaler (`DynamicLossScaler`, which your step reads as `self.scaler`), `Trainer.__init__`, `train` and `checkpoint_state` are provided. It is submitted whole and grading runs your copy, so keep the provided code exactly as given. | `tests/training/test_trainer.py` |
| `src/llm_engineering/utils/checkpoint.py` | Write `load_checkpoint`. Keep `save_checkpoint`. | `tests/utils/test_checkpoint.py` |
| `src/llm_engineering/model/attention.py` | Write the qk-norm branch of both attention classes (create the norms, apply them in `forward`) and `max_attention_logit`. Keep the Week 4 solution and the `record_max_logit` hook. | `tests/model/test_attention.py` |
| `src/llm_engineering/model/transformer.py` | Pass `config.qk_norm` to each block's attention. | `tests/model/test_transformer.py` |
| `exercises/week-05/compare.py` | Write four functions and fill six placeholders (sections 6 and 7). It is submitted whole and grading runs your copy, so keep the rest exactly as given. | `tests/week05/test_compare.py` |
| `exercises/week-05/harness.py` | Read its docstrings. Leave alone. | `tests/week05/test_harness.py` |
| `scripts/train.py` | Leave alone. It calls your optimizer and schedule and takes `--resume`. | `tests/scripts/test_train.py` |
| `src/llm_engineering/utils/plotting.py` | Leave alone: the three plots are complete. | `tests/utils/test_plotting.py` |
| `src/llm_engineering/utils/config.py` | Read the new fields. Leave alone. | `tests/utils/test_config.py` |
| `src/llm_engineering/model/embeddings.py` | Read `RMSNorm`, which moved here. qk-norm reuses it. | `tests/model/test_embeddings.py` |
| `exercises/week-05/experiment-record.schema.json` | Read it before you write your conclusions. | |
| `configs/week-05.yaml`, `configs/week-05-hot.yaml`, `configs/week-05-debug.yaml`, `configs/week-05-hot-debug.yaml` | Read the first two. Leave all four alone. | |
| `assets/week-05/staff-runs/` | Read: the staff arms' summaries, one `arm.json` each. | |

A workable order: `optimizers.py`, then `train_step` and `spike_score` with `load_checkpoint`,
then qk-norm, then `compare.py`. A hidden suite checks the same files.

You may use any PyTorch primitive and subclass `torch.optim.Optimizer`. Do not call
`torch.optim.AdamW` or `torch.optim.Muon` inside your optimizers, and do not call
`FlopCounterMode` inside `newton_schulz_flops`.

Only the submitted paths (section 8) are graded. Every other file comes from the starter.

## 3. The binding contracts and settings

The docstrings own each contract. These points change results or checkpoint compatibility,
and the layout does not show them.

- `AdamW` keeps torch's state names, and `state["step"]` is a Python int: a tensor `step`
  cannot load the staff checkpoint.
- `build_optimizer` groups by role, not shape. Under Muon the token embedding and the output
  head take AdamW although both are 2-D.
- Every parameter carries the same `weight_decay`, the norm gains included, as in Moonlight,
  although many codebases exempt the 1-D parameters.
- `AdamW` takes all of `model.parameters()` as one param group, in that order, and you assign
  `self.q_norm` and then `self.k_norm` where the stub's placeholder sits, after `o_proj`. A
  checkpoint maps optimizer state to parameters by position, so another layout breaks
  `decay-60`: it crashes, or two moment vectors swap silently. Public tests pin both.
- The spike score compares a loss with the preceding `spike_window` completed losses,
  excluding the step it scores, with the population standard deviation. The lecture's
  formula (8) applies such a window to the gradient norm instead.
- `scripts/train.py` and `harness.py` turn off TF32, which the course image enables, as in the
  staff runs. Do not turn it back on.

## 4. How to run the tests

```
pytest tests/model tests/training tests/utils tests/scripts tests/week05 -q
```

In the starter 96 of 289 of these fail, all on the code you write. Outside this
command, some tests in `tests/week02` and `tests/week03` fail too, because they train through
your trainer. All turn green as your code works.

## 5. The run

**The CPU smoke.** Write `compare.py`'s four functions first: a run times the optimizer step
before any arm. The smoke trains all twelve arms at a two-layer, 64-wide shape on a laptop:

```
python exercises/week-05/compare.py --config configs/week-05-debug.yaml --hot-config configs/week-05-hot-debug.yaml --device cpu --all-arms --out runs/week-05-smoke/evidence --runs-dir runs/week-05-smoke/runs
```

While any of the six placeholders is `None`, a run trains its arms and stops before the
record. Give each a first value (a positive number per threshold, a draft sentence per
conclusion) and add `--collect` to the same command: it trains nothing and writes the record and
three plots. Once all six are filled, a run writes the record itself.

**The GPU job.** Push your code and pull it into your cluster clone (linked to the full data
shard by `scripts/run.sh setup`, as in Week 2). From its root:

```
scripts/run.sh job -- python exercises/week-05/compare.py --config configs/week-05.yaml
```

It takes about 7 minutes on the default queue, `gpu_h100_short`. It checks the staff data
first, then times the optimizer step and trains `decay-60`, `precision-probe`, `hot-noqk` and
`hot-qk` into `runs/week-05/`.

**The record.** `--collect` needs no GPU. Run it as a short CPU job:

```
scripts/run.sh job --partition=cpu --gres=none --time=00:10:00 -- python exercises/week-05/compare.py --config configs/week-05.yaml --collect
```

Or run the same `python` command on your laptop after copying down only the summaries, not
the 0.3 GB checkpoints:

```
rsync -av --include='*/' --include='arm.json' --include='optimizer-step.json' --exclude='*' <user>@uc3.scc.kit.edu:<clone>/runs/week-05/ runs/week-05/
```

It writes `evidence/week-05/`. Read the plots and the staff arms, revise, and collect again as
often as you like.

## 6. The arms and the optimizer step

Every arm is `configs/week-05.yaml` (the base) or `configs/week-05-hot.yaml` (the hot config)
with a few fields changed. The base is the Week 3 model at its Chinchilla budget, `U` = 15,400
steps of 32 × 1,024 tokens, with AdamW (betas 0.9, 0.95), WSD stable to the end, bf16,
qk-norm and a gradient clip of 1.0.

| Arm | Trained by | Changed from its config | Steps |
|---|---|---|---|
| `baseline` | staff | nothing, checkpoints at step 9,240 | 15,400 |
| `decay-60` | you | resumes the step-9,240 checkpoint, decays to zero | 9,240 → 10,164 |
| `decay-100` | staff | resumes the final checkpoint, decays to zero | 15,400 → 16,940 |
| `precision-probe` | you | `precision: fp32`, no warmup, logged every 10 steps | 100 |
| `muon` | staff | `optimizer.name: muon`, momentum 0.95, 5 Newton–Schulz steps, update-RMS scale 0.2 | 15,400 |
| `cosine` | staff | `schedule: cosine` | 10,164 |
| `hot-noqk` | you | the hot config with `qk_norm: false` | 1,540 |
| `hot-qk` | you | the hot config with `qk_norm: true` | 1,540 |
| `baseline-seed-43` | staff | seed 43 | 15,400 |
| `baseline-seed-44` | staff | seed 44 | 15,400 |
| `muon-seed-43` | staff | `muon` with seed 43 | 15,400 |
| `muon-seed-44` | staff | `muon` with seed 44 | 15,400 |

A decay leg's first update runs at the full rate, and it continues the baseline's shuffled data
where the checkpoint stopped. A seed changes both the initialization and the data order. The
hot config differs from the base only in `lr` (well above the base's), length, warmup, logging,
checkpointing and name.

**Your four functions.** `optimizer_step_profile(adamw, muon, device)` gets the `baseline` and
`muon` configs and returns the four values of the schema's `optimizer_step`. Build one model
from `adamw` on `device`, run one forward and backward pass on any batch of the configured shape
(random tokens will do), and build both optimizers over that model. Time one AdamW step, one
Muon step and `newton_schulz` alone, with no forward or backward inside the timed call, each as
one `harness.time_call` with `TIMING_WARMUP` and `TIMING_REPEATS`. The Newton–Schulz call runs
`newton_schulz` once on each hidden matrix's `p.grad` itself. Use `Transformer`,
`build_optimizer` and `newton_schulz` as `compare.py` imports them. You may add imports and
helpers to `compare.py`. The measurement answers the last
`OPTIMIZER_COMPARISON` question in section 7.
`newton_schulz_flops(shape, steps)` counts the matmul FLOPs of `steps` iterations on one matrix,
in the lecture's form (`A = X Xᵀ`, then `A A`, then `(bA + cA²) X`, on the wide orientation), without
elementwise work. `analytic_optimizer_state_bytes(config)` is the fp32 state an arm's rule
keeps. `first_crossing(records, spike_sigma)` is the first logged step at which each lead signal
reached its threshold, where a non-finite value counts as crossed.

**Optional: a critical-batch-size probe.** Not graded. Copy `configs/week-05.yaml` to a leg
config with `microbatch_size_per_rank: 64`, `lr: 0.000424` (√2 × 0.0003), `max_steps: 10164`,
`checkpoint_interval: null` and its own `run_name`, and resume it from the staff checkpoint
(lecture: "Couple the batch ramp to the learning rate"):

```
scripts/run.sh job -- python scripts/train.py --config <leg.yaml> --resume /pfs/work9/workspace/scratch/tu_iiojo01-lme-course/week-05/baseline/checkpoint-step-9240.pt
```

Compare its loss with the staff baseline's at the same tokens, not the same step. Its
`metrics.jsonl` counts tokens from 0, so add the prefix's 9,240 × 32,768 = 302,776,320 first.

## 7. Questions for your write-up

First, coarse checks that a run is sound, not results to match:

- The staff `baseline` ends near a loss of 2.5. If your `decay-60` ends far above 3, suspect
  your code before reading it as a finding.
- Your bf16 `hot-qk` runs clearly faster than your fp32 `precision-probe`.
- The analytic and measured `optimizer_state_bytes` agree for every arm.

Then answer each question from your record, plots and the staff data. A crossing is known
only to the `log_interval`, and the attention logit is measured on one sequence per logged
step.

- **`OPTIMIZER_COMPARISON`.** How far apart do `baseline` and `muon` end, and how does that gap
  compare with the spread of each rule's three seeds? The stable phase never decays: what can a
  comparison there say about a decayed run? What does each rule keep in optimizer state against
  `parameter_bytes`? Does your measured Newton–Schulz time account for Muon's tokens/s?
- **`SCHEDULE_COMPARISON`.** Your `decay-60` and the staff `cosine` end at the same step on the
  same data. How do they compare at the end, and where do their curves separate? What does
  `decay-100` do to the baseline's final loss? Count, in units of `U`, what training both
  decayed horizons, 0.66`U` (`decay-60`) and 1.1`U` (`decay-100`), costs under WSD and under
  cosine, given that a cosine run decays over its whole length.
- **`PRECISION_COMPARISON`.** What is your bf16-to-fp32 throughput ratio, `hot-qk` against
  `precision-probe` (same model, batch and logging)?
- **`STABILITY_DIAGNOSIS`.** Does either hot arm fail, and how: does its loss spike, go
  non-finite or stop improving? Which lead signals cross, in what order, and how does that
  timing relate to the loss? A signal may never cross. Your two thresholds are part of this
  diagnosis, chosen from your hot traces: for each signal, does one level separate `hot-noqk`
  from `hot-qk` and leave the staff baseline uncrossed?

## 8. What to submit

Commit, push, move `submit/w05` to that commit with `git push --force origin HEAD:submit/w05`,
and check that `git rev-parse HEAD origin/submit/w05` prints one commit twice. Section 10 of
`exercises/week-04/README.md` has each step. The deadline is **Wednesday 18 November 2026,
22:00 Berlin time**. The course grades the last push to `submit/w05` before it.

Submit the six code files `src/llm_engineering/training/optimizers.py`,
`src/llm_engineering/training/trainer.py`, `src/llm_engineering/utils/checkpoint.py`,
`src/llm_engineering/model/attention.py`, `src/llm_engineering/model/transformer.py` and
`exercises/week-05/compare.py`, and the five evidence files `evidence/week-05/experiment.json`,
`evidence/week-05/dashboard.png`, `evidence/week-05/comparison.png`,
`evidence/week-05/stability.png` and `evidence/week-05/config.yaml`.

The pass is decided by submission integrity and the public and hidden tests. A measured value
is never a threshold: no loss has to reach a number, Muon does not have to beat AdamW, and your
thresholds are your diagnosis, not a pass condition. No test reads your evidence, so a missing
or invalid record does not change the pass. The record and your conclusions are what you bring
to the tutorial that discusses this exercise.

## 9. Where to look

- `exercises/week-02/README.md` for the memory table and the first trainer,
  `exercises/week-03/README.md` for the Chinchilla run that fixes the budget, and
  `exercises/week-04/README.md` for the latent attention qk-norm extends.
