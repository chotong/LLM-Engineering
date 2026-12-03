"""Course-provided Week 5 harness: train an arm, read it back, write the record.

`compare.py` decides which arms exist and what their numbers mean. This module does the
mechanics every week's driver repeats:

- `train_arm` trains one arm into its own run directory through `scripts/train.py`'s
  `run_training`, so an arm trains exactly as the command line would. It then writes the
  arm's summary, `arm.json`, beside its metrics: the records, the machine it ran on, the
  optimizer state it kept, the tokens its parent had already drawn, and the SHA-256 of every
  checkpoint it wrote. An arm that resumes checks its checkpoint's digest before training.
- `load_arm` reads a summary back, so a record can be assembled after the jobs that trained
  the arms.
- `throughput` measures wall-clock time and tokens per second.
- `time_call` times a call: the median of repeated, synchronized calls after an untimed warm-up.
- `digest`, `write_record` and `environment` live in `llm_engineering.utils.experiment`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import time

import torch

# The course image enables TF32 for every fp32 matmul through this variable, which PyTorch
# reads once, at the first matmul. The optimizer-step measurement runs in the driver's own
# process, so the harness turns TF32 off before any matmul, as `scripts/train.py` does.
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from llm_engineering.utils.checkpoint import load_checkpoint
from llm_engineering.utils.config import ExperimentConfig, config_fingerprint
from llm_engineering.utils.experiment import digest, environment, write_record  # noqa: F401  (compare.py calls them as harness.*)
from llm_engineering.utils.logging import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
ARM_SUMMARY = "arm.json"


def _run_training():
    """`scripts/train.py`'s `run_training`, loaded by path: `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location("course_train", ROOT / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_training


def optimizer_state_bytes(optimizer_state: dict) -> int:
    """Bytes of every tensor an optimizer keeps. Integer step counters are not tensors."""
    return sum(
        value.numel() * value.element_size()
        for state in optimizer_state["state"].values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )


def checkpoint_digests(run_dir, final_step: int) -> dict:
    """The SHA-256 of every checkpoint in `run_dir`, keyed by the step it was written at."""
    run_dir = Path(run_dir)
    paths = {int(path.stem.rsplit("-", 1)[1]): path for path in run_dir.glob("checkpoint-step-*.pt")}
    paths[final_step] = run_dir / "checkpoint.pt"
    return {str(step): digest(path) for step, path in sorted(paths.items())}


def train_arm(name: str, config: ExperimentConfig, runs_dir, device, resume=None,
              resume_sha256=None) -> dict:
    """Train one arm into `runs_dir/name`, write its `arm.json`, and return that summary.

    An arm that resumes from `resume` checks first that the file's SHA-256 is `resume_sha256`,
    the digest its parent's summary recorded, so a wrong or damaged checkpoint fails before
    any training.
    """
    if resume is not None:
        check_checkpoint(resume, resume_sha256, name)
    run_dir = Path(runs_dir) / name
    # Trainer appends to metrics.jsonl, so a rerun into an old directory would mix two runs.
    shutil.rmtree(run_dir, ignore_errors=True)
    _run_training()(config, run_dir, device, resume)
    records = read_jsonl(run_dir / "metrics.jsonl")
    checkpoint = load_checkpoint(run_dir / "checkpoint.pt")
    # A resumed leg's own token counter starts at zero. The difference is what its parent drew.
    drawn_tokens = checkpoint["samples_seen"] * config.data.sequence_length
    summary = {
        "name": name,
        "config_fingerprint": config_fingerprint(config),
        "environment": environment(device),
        "resumed_from": None if resume is None else "/".join(Path(resume).parts[-2:]),
        "token_offset": drawn_tokens - records[-1]["tokens"],
        "optimizer_state_bytes": optimizer_state_bytes(checkpoint["optimizer"]),
        "checkpoints": checkpoint_digests(run_dir, config.training.max_steps),
        "records": records,
    }
    (run_dir / ARM_SUMMARY).write_text(json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def load_arm(runs_dir, name: str) -> dict:
    """The summary `train_arm` wrote for `name` under `runs_dir`."""
    path = Path(runs_dir) / name / ARM_SUMMARY
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: arm {name!r} has not been trained into {runs_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def throughput(records: list[dict]) -> tuple[float, float]:
    """Wall-clock seconds, and tokens per second over the second half of the records.

    The second half leaves out the first steps' allocation and compilation. With one record
    there is no second half, so the whole run is used.
    """
    last = records[-1]
    middle = records[len(records) // 2]
    if middle is last:
        return last["elapsed_s"], last["tokens"] / last["elapsed_s"]
    rate = (last["tokens"] - middle["tokens"]) / (last["elapsed_s"] - middle["elapsed_s"])
    return last["elapsed_s"], rate


def time_call(fn, warmup: int, repeats: int, device) -> float:
    """Median seconds of `repeats` calls of `fn`, after `warmup` untimed ones.

    CUDA kernels run asynchronously, so on a GPU each timed call is bracketed by a
    synchronize: the clock then measures the work, not the launch.
    """
    cuda = torch.device(device).type == "cuda"
    for _ in range(warmup):
        fn()
    seconds = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - started)
    return statistics.median(seconds)


def check_checkpoint(path, sha256: str, name: str) -> None:
    """Refuse a checkpoint whose SHA-256 is not `sha256`, the digest arm `name`'s parent recorded."""
    found = digest(path)
    if found != sha256:
        raise ValueError(
            f"{path} is not the checkpoint arm {name!r} resumes from: its SHA-256 starts "
            f"{found[:12]}, expected {sha256[:12]}. Copy it again."
        )
