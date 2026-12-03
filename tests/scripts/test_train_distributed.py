"""scripts/train.py under a process group: each strategy reproduces the one-process run."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.distributed.fsdp import FSDPModule

from llm_engineering.model.transformer import Transformer
from llm_engineering.utils.checkpoint import load_checkpoint
from llm_engineering.utils.config import load_config
from llm_engineering.utils.logging import read_jsonl
from scripts.train import run_training, wrap_for_strategy
from tests.multiprocess import run_ranks

ROOT = Path(__file__).resolve().parents[2]
STEPS = 3


def _config(strategy: str, per_rank: int):
    config = load_config(ROOT / "configs/week-06-debug.yaml")
    config.data.tokens_path = str(ROOT / config.data.tokens_path)
    config.distributed.strategy = strategy
    if strategy == "ddp":
        config.distributed.bucket_size = 64 * 1024     # several buckets
    config.training.max_steps = STEPS
    config.training.microbatch_size_per_rank = per_rank
    return config


def _losses(run_dir: Path) -> list[float]:
    return [record["loss"] for record in read_jsonl(run_dir / "metrics.jsonl")]


def _train(rank, world, strategy, root):
    # Rank 1 gets its own run directory, so anything it writes shows up there.
    run_dir = Path(root) / (strategy if rank == 0 else f"{strategy}-rank-1")
    run_training(_config(strategy, 2), run_dir, "cpu")


@pytest.mark.parametrize("strategy", ["ddp", "zero1", "fsdp2"])
def test_two_ranks_reproduce_one_process_at_the_same_global_batch(strategy, tmp_path):
    reference = run_training(_config("none", 4), tmp_path / "reference", "cpu")
    run_ranks(_train, 2, strategy, str(tmp_path))
    assert list((tmp_path / f"{strategy}-rank-1").iterdir()) == []     # rank 0 writes the run
    assert _losses(tmp_path / strategy) == pytest.approx(_losses(reference), rel=1e-5)
    ours = load_checkpoint(tmp_path / strategy / "checkpoint.pt", "cpu")
    theirs = load_checkpoint(reference / "checkpoint.pt", "cpu")
    assert sorted(ours) == ["config_fingerprint", "lr_scheduler", "model", "samples_seen", "step"]
    assert sorted(ours["model"]) == sorted(theirs["model"])
    for name, value in theirs["model"].items():
        torch.testing.assert_close(ours["model"][name], value, rtol=1e-4, atol=1e-5)


def _wrapped(rank, world):
    ddp, _ = wrap_for_strategy(Transformer(_config("ddp", 2).model), _config("ddp", 2), "cpu")
    fsdp, _ = wrap_for_strategy(Transformer(_config("fsdp2", 2).model), _config("fsdp2", 2), "cpu")
    return len(ddp.buckets), [isinstance(block, FSDPModule) for block in fsdp.blocks]


def test_ddp_splits_into_buckets_and_fsdp2_shards_every_block():
    for buckets, sharded in run_ranks(_wrapped, 2):
        assert buckets > 1 and sharded and all(sharded)


def test_a_strategy_without_a_process_group_is_refused(tmp_path):
    with pytest.raises(ValueError, match="process group"):
        run_training(_config("ddp", 2), tmp_path, "cpu")


def _refused(rank, world, strategy, resume, root):
    """The refusal's message, and whether the refused run created its directory first."""
    run_dir = Path(root) / f"rank-{rank}"
    try:
        run_training(_config(strategy, 2), run_dir, "cpu", resume)
    except ValueError as error:
        return str(error), run_dir.exists()
    return None, None


def test_two_ranks_under_strategy_none_are_refused(tmp_path):
    results = run_ranks(_refused, 2, "none", None, str(tmp_path))
    assert all("distributed.strategy" in m and not written for m, written in results)


def test_resume_under_a_strategy_is_refused(tmp_path):
    results = run_ranks(_refused, 2, "ddp", str(tmp_path / "any.pt"), str(tmp_path))
    assert all("--resume" in m and not written for m, written in results)
