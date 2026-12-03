# Week 6 exercise: data parallelism from raw collectives

You write distributed data parallelism (DDP) with gradient buckets, and the two methods that
turn AdamW into ZeRO-1, from raw `torch.distributed` collectives. On your own CPU ranks you
check DDP and ZeRO-1 against a single-process run, time the collectives and count what each rank
holds. Then you price DDP on four H100s with your formulas. The Week 6 lecture (`#/week-06` on
the lecture site) teaches the mechanisms.

The starter is the tag `starter/w06/v1` in your pair repository. Work on a branch
`attempt/w06` created from it, as section 2 of `exercises/week-04/README.md` shows. On Windows,
work in WSL.

## 1. What this week adds

- **Collectives and their price**: all-reduce = reduce-scatter + all-gather, and bus
  bandwidth (*Price List* tab, "A ring all-reduce sends under 2S per GPU, for any N").
- **DDP with buckets**: gradients averaged bucket by bucket while backward still runs (*Data
  Parallelism* tab, "Buckets let communication overlap backward").
- **ZeRO-1**: AdamW's moments split across ranks, a reduce-scatter before the update and an
  all-gather after it (*ZeRO & FSDP* tab, "DDP and ZeRO use the same two halves").
- **Memory per rank under each strategy**, predicted and counted. The harness runs PyTorch's
  FSDP2 beside your classes as the fully sharded comparison. You write no FSDP2 code.

In this README, P is the number of parameters (elements, not bytes). The *ZeRO & FSDP* tab
uses P for bytes. Where that tab says "you wrap your Week 5 AdamW", it means that your ZeRO-1
reuses the Week 5 function `_adamw_update`.

## 2. Your files

The starter is the course's Week 5 solution plus this week's scaffold. It does not contain your
own Week 5 code. To see only this week's course changes, run
`git diff starter/w06/v1^ starter/w06/v1`. Add `-- <path>` to see one file.

| Path | What you do | Public tests |
|---|---|---|
| `src/llm_engineering/training/distributed.py` | New. Write the class `DistributedDataParallel` and two methods of `ZeroRedundancyAdamW`, `clip_grad_norm_` and `step`. The ZeRO-1 constructor, `_flat` and `_copy_into_parameters` are provided and work. | `tests/training/test_distributed.py` |
| `exercises/week-06/compare.py` | New. Write `bus_bandwidth` and `predicted_state_bytes`, and fill the three conclusions (section 6). | `tests/week06/test_compare.py`, `tests/scripts/test_week06_staff_config.py` |
| `exercises/week-06/harness.py`, `exercises/week-06/experiment-record.schema.json` | New. Read the docstrings and the schema. Leave alone. | `tests/week06/test_harness.py` |
| `configs/week-06-debug.yaml`, `configs/week-06.yaml` | New. Leave alone: the model of your CPU runs, and the 0.58B model you price. | |

The course also changed some files you had last week. Read the changes, but do not edit these
files.

| Path | What changed | Public tests |
|---|---|---|
| `scripts/train.py` | `init_from_torchrun` joins the process group, `wrap_for_strategy` builds your classes, and each rank trains on its own rows of the global batch. | `tests/scripts/test_train_distributed.py` |
| `src/llm_engineering/training/trainer.py` | `train_step` calls your synchronization methods. | `tests/training/test_trainer.py` |
| `src/llm_engineering/utils/config.py` | A `distributed` section: `strategy`, `bucket_size` in bytes, `backend`. | `tests/utils/test_config.py` |
| `src/llm_engineering/training/optimizers.py` | The docstring of `_adamw_update`, the rule your ZeRO-1 reuses. | `tests/training/test_optimizers.py` |
| `src/llm_engineering/utils/plotting.py`, `src/llm_engineering/utils/experiment.py` | This week's three plots, and the record helpers moved from `exercises/week-05/harness.py`. | `tests/utils/test_plotting.py`, `tests/utils/test_experiment.py` |

A workable order: DDP, ZeRO-1, the two formulas, then the run and the write-up. You can make
each step's tests pass before you start the next step. The public tests use two ranks. A hidden
suite checks the same files at three ranks.

Call each collective as `dist.<name>`, for example `dist.all_reduce`. The tests count your calls
by patching these names in `torch.distributed`, so `from torch.distributed import all_reduce` or
a collective stored in a local variable is not counted. For reduce-scatter and all-gather, any
of these variants counts: `dist.reduce_scatter`, `dist.reduce_scatter_single` or
`dist.reduce_scatter_tensor`, and `dist.all_gather`, `dist.all_gather_single` or
`dist.all_gather_into_tensor`. In torch 2.13 the tensor forms print a `FutureWarning`, which you
can ignore. Use the default `ReduceOp.SUM` and divide by the world size N yourself, as the slide
does. `ReduceOp.AVG` also works on gloo. Do not call
`torch.nn.parallel.DistributedDataParallel`, `torch.distributed.optim.ZeroRedundancyOptimizer`
or FSDP in your classes. You may add helpers to `distributed.py`.

Only the files listed in section 7 are graded. Every other file is taken from the starter.
Grading runs your copies of `distributed.py` and `compare.py`, so leave the provided code in
them unchanged.

## 3. The binding contracts

The docstrings state each contract. The tests check these points too.

**`DistributedDataParallel(module, bucket_size)`**

- Construction broadcasts rank 0's parameters. The wrapped model is `self.module`, and
  `self.buckets` is the list of buckets, each a list of parameters.
- Buckets fill from the last parameter of `module.parameters()` back to the first, because
  backward produces gradients in roughly that order. `bucket_size` is the maximum number of
  bytes in a bucket, and `None` puts all parameters in one bucket. A parameter whose size in
  bytes exceeds `bucket_size` gets a bucket of its own.
- A bucket's all-reduce starts as soon as its last gradient arrives: one
  `dist.all_reduce(..., async_op=True)` per bucket, on one flat tensor. To learn when a gradient
  is ready, use `parameter.register_post_accumulate_grad_hook(fn)`. It calls `fn(parameter)`
  once per backward, after `.grad` is final. The tied embedding is shared by two layers, but its
  hook still fires only once per backward.
- `finish_gradient_synchronization()` runs once after each backward. It waits for every bucket
  and leaves the average over ranks in every `.grad`. Calling it a second time before the next
  backward does nothing.
- No gradient accumulation, and every parameter receives a gradient on every step.

**`ZeroRedundancyAdamW`**

- The given constructor broadcasts rank 0's parameters. The provided helper `_flat` flattens and
  concatenates all parameters into one vector of P elements, padded with zeros to a multiple of
  N. Rank r owns the slice `[r*s, (r+1)*s)`, with `s = ceil(P/N)` in `self.shard_size`.
- `clip_grad_norm_(max_norm)` works in three steps. First, it reduce-scatters the gradients, so
  that `self.grad_shard` holds this rank's slice, averaged over ranks. Second, it all-reduces
  the squared norm of each rank's slice, which gives the square of the global norm. Third, it
  clips the slice the way `torch.nn.utils.clip_grad_norm_` does, scaling it by
  `max_norm / (norm + 1e-6)` when that factor is below 1. It returns the global norm before
  clipping, as a scalar tensor. Do not change any parameter's `.grad`: write the reduced slice
  only into `self.grad_shard`. The memory probe (`state_probe` in `harness.py`) counts full
  gradients under ZeRO-1.
- `step()` raises a `RuntimeError` naming `clip_grad_norm_` when this step's clip call is
  missing (the trainer passes `max_norm=math.inf` to measure without clipping). It takes a copy
  of this rank's slice of the flattened parameters, updates it with Week 5's AdamW rule, and
  all-gathers the updated slices into every rank's parameters with `_copy_into_parameters`.
  Updating one flat slice gives the same result as AdamW's per-tensor update only because every
  parameter takes the same weight decay.
- Keep the state in `self.state["shard"]`: the slice's two moments and its step count, an int
  as in Week 5. The tests and the probe add up the bytes of every tensor in `self.state`.
- AdamW only: loading a config that combines Muon with `zero1` or `fsdp2` raises a `ValueError`.
  `state_dict()` holds only this rank's slice, so a ZeRO-1 checkpoint saves the model weights
  but not the optimizer state.

**The two formulas in `compare.py`**

- `bus_bandwidth(collective, nbytes, seconds, world)` returns the bytes each rank's link carried
  per second. Count the bytes as the ring does in formula (1) on the *Price List* tab. `nbytes`
  is the whole tensor.
- `predicted_state_bytes(strategy, n_params, world)` returns a dict of one rank's `parameters`,
  `gradients` and `optimizer` bytes. Per parameter, fp32 parameters take 4 B, fp32 gradients
  4 B, and AdamW's two moments 4 B each, 8 B together. With one process (`none`) and under DDP,
  each rank holds full parameters, gradients and optimizer state. ZeRO-1 divides only the
  optimizer bytes by N. FSDP2 divides all three parts by N. Ignore padding.

## 4. How to run the tests

```
pytest tests/training tests/scripts tests/utils tests/week06 -q
```

In the starter 29 of 235 fail, all tests that reach your code: the tests in
`tests/training/test_distributed.py` and `tests/scripts/test_week06_staff_config.py`, the
formula and run tests in `tests/week06/test_compare.py`, three probe tests in
`tests/week06/test_harness.py`, and the two-rank DDP and ZeRO-1 tests in
`tests/training/test_trainer.py` and `tests/scripts/test_train_distributed.py`. They report a
stub's `NotImplementedError`, most through the rank or child process that raised it. The tests
spawn CPU ranks under gloo and need no GPU.

**Trying a class by hand.** A one-rank gloo group lets you build and call your classes in a
Python shell or a debugger, where every collective returns its own input:

```python
import torch.distributed as dist
dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29512", rank=0, world_size=1)
```

Run one test with `pytest tests/training/test_distributed.py -x -k <name>`. A test that stalls
for about 60 seconds and then fails usually means that one rank called a collective the other
ranks did not. Check that every rank calls the same collectives in the same order.

## 5. The run

From the repository root:

```
python exercises/week-06/compare.py
```

The script relaunches itself under torchrun, first at 2 and then at 4 CPU ranks. This takes
about 20 seconds on a laptop. At each world size it does three things. It times the three
collectives on tensors from 4 KiB to 64 MiB, and checks that a reduce-scatter followed by an
all-gather gives the same result as an all-reduce (the identity). It trains
`configs/week-06-debug.yaml` for 30 steps under DDP with one bucket, DDP with small buckets,
ZeRO-1 and FSDP2, and compares each with one process on the same global batch. And it counts the
bytes each rank holds after one step. Results land in `runs/week-06/`, and the key numbers
print, among them rank 0's held bytes beside your prediction. The GPU command in `compare.py`'s
docstring is optional and not part of this exercise.

The three conclusions are the constants `COLLECTIVES`, `MEMORY` and `COMMUNICATION_BUDGET` in
`compare.py`. While any of them is still `None`, the run stops before it writes the record. Give
each conclusion a draft sentence, then run `python exercises/week-06/compare.py --collect`. This
measures nothing. It rebuilds the record from the files in `runs/week-06/` and writes
`evidence/week-06/`. Once all three conclusions are filled in, a normal run writes the record by
itself. The record stores the conclusions as they were when it was written, so run `--collect`
again after your last edit.

## 6. Questions for your write-up

Signs that something is wrong, not results to match: an identity difference beyond rounding, a
DDP or ZeRO-1 loss curve that leaves the reference while FSDP2's does not, or held bytes that
differ from your prediction by more than the padding.

Answer each question from your record and plots, in the conclusion of the same name in
`compare.py`.

- **`COLLECTIVES`.** For small tensors, each collective's gloo curve is flat, because latency
  sets the time, not size. Roughly at what size does each collective's curve start to rise? Then
  compare the time of a reduce-scatter plus an all-gather with the time of one all-reduce of the
  same tensor, for small and for large tensors. Is the pair slower, faster or about the same,
  and why?
- **`MEMORY`.** Use `memory.png` and the record's `held` field. Which of the three parts
  (parameters, gradients, optimizer state) does each strategy shard across ranks? Do the bytes
  each rank holds match your `predicted_state_bytes`? Then take a 7B model on four 80 GB GPUs.
  Does its training state per GPU fit under DDP, ZeRO-1 and FSDP2? Count only parameters,
  gradients and optimizer state, not activations. Use this trainer's bytes per parameter from
  section 3 (4 B parameters, 4 B gradients, 8 B optimizer state), not the slide's
  mixed-precision 49 GB. In this trainer the fp32 parameters are the master weights. ZeRO-1
  cannot shard them, because forward reads them on every rank. Your `predicted_state_bytes`
  already follows this rule.
- **`COMMUNICATION_BUDGET`.** Estimate how long one DDP gradient all-reduce of the model in
  `configs/week-06.yaml` (0.58B parameters) takes on four H100s, with all gradients in one
  bucket. Use `t = α + 2s(N − 1)/(N·β)` with N = 4. Take `s = 4 B × P`, because the trainer
  keeps fp32 gradients even under bf16 autocast. Take `β` = 450 GB/s, the NVLink figure from the
  slide "NVLink is about nine times faster than the network". For `α`, read a latency value off
  the flat part of your gloo curves at four ranks. Use it in the estimate, and say why a CPU
  gloo latency is only a stand-in for the H100's latency. Then estimate the compute time of one
  step on one GPU as `6 × P × T / (0.4 × 989.5 TFLOP/s)`. Here 6 is the FLOPs per parameter per
  token, T is the tokens per GPU per step (`microbatch_size_per_rank` times `sequence_length` in
  `configs/week-06.yaml`), and 40% MFU is taken of the H100's 989.5 TFLOP/s dense BF16 peak.
  Compare the two times: is DDP communication-bound for this model on four H100s?

## 7. What to submit

Commit, push, move `submit/w06` to that commit with `git push --force origin HEAD:submit/w06`,
and check that `git rev-parse HEAD origin/submit/w06` prints one commit twice (section 10 of
`exercises/week-04/README.md`). The deadline is **Wednesday 25 November 2026, 22:00 Berlin
time**. The course grades the last push to `submit/w06` before it.

Submit `src/llm_engineering/training/distributed.py`, `exercises/week-06/compare.py`, and the
five evidence files `evidence/week-06/experiment.json`, `evidence/week-06/collectives.png`,
`evidence/week-06/parity.png`, `evidence/week-06/memory.png` and
`evidence/week-06/config.yaml`.

The CPU tests decide the pass: the public tests at two ranks and the hidden suite at three. You
pass when at least half of this week's public and hidden tests pass, counted together. No
measured value is a threshold, and no test reads your evidence, so a missing or invalid record
does not change the pass. Bring the record and your conclusions to the tutorial that discusses
this exercise.

## 8. Where to look

- The code on the slides "A few calls build DDP" and "DDP and ZeRO use the same two halves".
- `exercises/week-05/README.md` for AdamW's contracts, which your ZeRO-1 keeps.
- The docstrings of `distributed.py`, `wrap_for_strategy` in `scripts/train.py`, and
  `state_probe` in `exercises/week-06/harness.py`.
