"""DDP and ZeRO-1 from raw collectives, checked against one process on the whole batch."""

from __future__ import annotations

import inspect
import math

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from llm_engineering.data.dataset import shift_window
from llm_engineering.model.transformer import Transformer
from llm_engineering.training.distributed import DistributedDataParallel, ZeroRedundancyAdamW
from llm_engineering.training.optimizers import AdamW
from llm_engineering.utils.config import ModelConfig
from tests.multiprocess import run_ranks

# Tied embeddings, as the course model: one parameter that two layers use.
CONFIG = ModelConfig(d_model=32, n_heads=2, n_layers=2, vocab_size=64, d_ff=96,
                     max_context_length=16, pos_encoding="rope")
SMALL_BUCKET = 16384    # bytes: several buckets, some holding several parameters


def _model(seed: int = 0) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(CONFIG)


def _batch(world: int, seed: int = 1, per_rank: int = 2) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, CONFIG.vocab_size, (world * per_rank, 9), generator=generator)


def _loss(model, raw):
    inputs, labels = shift_window(raw)
    return F.cross_entropy(model(inputs).flatten(0, 1), labels.flatten())


def _rows(raw, rank, world):
    return raw.chunk(world)[rank]


# ---- DDP ----

def _weights_after_wrapping(rank, world):
    return [p.detach().clone() for p in DistributedDataParallel(_model(seed=rank)).module.parameters()]


def test_ddp_starts_every_replica_from_rank_0s_weights():
    reference = [p.detach() for p in _model(seed=0).parameters()]
    for weights in run_ranks(_weights_after_wrapping, 2):
        assert all(torch.equal(a, b) for a, b in zip(weights, reference))


def _ddp_gradients(rank, world, bucket_size):
    model = DistributedDataParallel(_model(seed=rank), bucket_size)
    steps = []
    for seed in (1, 2):         # the second step checks that the bookkeeping starts afresh
        model.zero_grad(set_to_none=True)
        _loss(model, _rows(_batch(world, seed=seed), rank, world)).backward()
        model.finish_gradient_synchronization()
        steps.append({name: p.grad.clone() for name, p in model.module.named_parameters()})
    return steps


@pytest.mark.parametrize("bucket_size", [None, SMALL_BUCKET])
def test_ddp_gives_every_rank_the_gradient_of_the_whole_batch(bucket_size):
    expected = []
    for seed in (1, 2):
        model = _model()
        _loss(model, _batch(2, seed=seed)).backward()
        expected.append({name: p.grad for name, p in model.named_parameters()})
    for steps in run_ranks(_ddp_gradients, 2, bucket_size):
        for gradients, step_expected in zip(steps, expected, strict=True):
            for name, gradient in step_expected.items():
                torch.testing.assert_close(gradients[name], gradient, rtol=1e-5, atol=1e-7)


def _all_reduce_calls(rank, world, bucket_size):
    model = DistributedDataParallel(_model(), bucket_size)
    events = []
    original = dist.all_reduce

    def counting(tensor, *args, **kwargs):
        assert kwargs.get("async_op"), "a bucket's all_reduce should not block the rest of backward"
        events.append(("all_reduce", tensor.numel() * tensor.element_size()))
        return original(tensor, *args, **kwargs)

    # The tied embedding's gradient is complete only when backward reaches the first layer.
    embedding = model.module.token_embedding.weight
    embedding.register_post_accumulate_grad_hook(lambda _: events.append(("backward ends", 0)))
    dist.all_reduce = counting
    try:
        _loss(model, _rows(_batch(world), rank, world)).backward()
        model.finish_gradient_synchronization()
    finally:
        dist.all_reduce = original
    return events


def test_one_bucket_is_one_all_reduce_of_every_gradient():
    total = sum(p.numel() * p.element_size() for p in _model().parameters())
    events = run_ranks(_all_reduce_calls, 2, None)[0]
    assert [e for e in events if e[0] == "all_reduce"] == [("all_reduce", total)]


def test_small_buckets_split_the_gradients_and_start_before_backward_ends():
    total = sum(p.numel() * p.element_size() for p in _model().parameters())
    events = run_ranks(_all_reduce_calls, 2, SMALL_BUCKET)[0]
    sizes = [size for name, size in events if name == "all_reduce"]
    assert len(sizes) > 2 and sum(sizes) == total
    assert events.index(("backward ends", 0)) > 1, "no bucket was sent while backward was still running"


def _versus_torch_ddp(rank, world):
    ours = DistributedDataParallel(_model(), SMALL_BUCKET)
    theirs = torch.nn.parallel.DistributedDataParallel(_model())
    raw = _rows(_batch(world), rank, world)
    _loss(ours, raw).backward()
    ours.finish_gradient_synchronization()
    _loss(theirs, raw).backward()
    return max((a.grad - b.grad).abs().max().item()
               for a, b in zip(ours.module.parameters(), theirs.module.parameters()))


def test_ddp_matches_torch_distributed_data_parallel():
    assert max(run_ranks(_versus_torch_ddp, 2)) < 1e-6


# ---- ZeRO-1 ----

HYPER = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)


def _one_process_adamw(world, steps, max_norm):
    model = _model()
    optimizer = AdamW(model.parameters(), **HYPER)
    norms = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _loss(model, _batch(world, seed=step)).backward()
        norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item())
        optimizer.step()
    return [p.detach().clone() for p in model.parameters()], norms


def _state_bytes(optimizer):
    return sum(t.numel() * t.element_size() for state in optimizer.state.values()
               for t in state.values() if torch.is_tensor(t))


def _zero1(rank, world, steps, max_norm):
    model = _model(seed=rank)        # construction must broadcast rank 0's weights
    optimizer = ZeroRedundancyAdamW(model.parameters(), **HYPER)
    norms = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _loss(model, _rows(_batch(world, seed=step), rank, world)).backward()
        norms.append(optimizer.clip_grad_norm_(max_norm).item())
        optimizer.step()
    return [p.detach().clone() for p in model.parameters()], norms, _state_bytes(optimizer)


@pytest.mark.parametrize("max_norm, engaged", [(math.inf, False), (10.0, False), (0.05, True)],
                         ids=["no-clip", "clip-above-the-norm", "clip-engaged"])
def test_zero1_takes_the_steps_one_process_takes_on_the_whole_batch(max_norm, engaged):
    weights, norms = _one_process_adamw(2, 3, max_norm)
    assert (max(norms) > max_norm) == engaged, "this case's max_norm no longer fits the model's norms"
    for rank_weights, rank_norms, _ in run_ranks(_zero1, 2, 3, max_norm):
        assert rank_norms == pytest.approx(norms, rel=1e-5)
        # AdamW's normalized step amplifies summation-order noise on near-zero gradient
        # entries (measured: 5.8e-6 on one embedding element at lr 1e-2). A real bug is off
        # by orders of magnitude more.
        for ours, expected in zip(rank_weights, weights):
            torch.testing.assert_close(ours, expected, rtol=1e-4, atol=1e-4)


def test_zero1_keeps_every_rank_identical_and_one_nth_of_the_state_on_each():
    count = sum(p.numel() for p in _model().parameters())
    first, second = run_ranks(_zero1, 2, 2, math.inf)
    assert all(torch.equal(a, b) for a, b in zip(first[0], second[0]))
    assert first[2] == second[2] == 8 * math.ceil(count / 2)


def _odd_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 1))      # 19 parameters


def _padded(rank, world):
    model = _odd_model()
    optimizer = ZeroRedundancyAdamW(model.parameters(), **HYPER)
    x = torch.randn(4 * world, 4, generator=torch.Generator().manual_seed(2))
    model(_rows(x, rank, world)).pow(2).mean().backward()
    optimizer.clip_grad_norm_(math.inf)
    optimizer.step()
    return [p.detach().clone() for p in model.parameters()], _state_bytes(optimizer)


def test_a_parameter_count_that_n_does_not_divide_is_padded():
    model = _odd_model()
    reference = AdamW(model.parameters(), **HYPER)
    x = torch.randn(8, 4, generator=torch.Generator().manual_seed(2))
    model(x).pow(2).mean().backward()
    reference.step()
    for weights, state_bytes in run_ranks(_padded, 2):
        assert state_bytes == 8 * 10
        for ours, expected in zip(weights, model.parameters()):
            torch.testing.assert_close(ours, expected.detach(), rtol=1e-5, atol=1e-6)


# Every form of the three collectives ZeRO-1 may call, the collective it is, and the argument
# whose size the test checks: a reduce-scatter's output, an all-gather's input, an all-reduce's
# tensor. A tensor form that hands on to its `_single` twin inside torch is counted once, since
# only the name `dist.<name>` is patched.
ZERO1_FORMS = {
    "reduce_scatter": ("reduce_scatter", 0),
    "reduce_scatter_single": ("reduce_scatter", 0),
    "reduce_scatter_tensor": ("reduce_scatter", 0),
    "all_gather": ("all_gather", 1),
    "all_gather_single": ("all_gather", 1),
    "all_gather_into_tensor": ("all_gather", 1),
    "all_reduce": ("all_reduce", 0),
}


def _zero1_collectives(rank, world):
    """Each collective one `clip_grad_norm_` and one `step` call, as (collective, elements)."""
    model = _model()
    optimizer = ZeroRedundancyAdamW(model.parameters(), **HYPER)
    _loss(model, _rows(_batch(world), rank, world)).backward()
    events = []
    originals = {name: getattr(dist, name) for name in ZERO1_FORMS}

    def counting(name):
        collective, position = ZERO1_FORMS[name]

        def call(*args, **kwargs):
            arguments = inspect.signature(originals[name]).bind(*args, **kwargs).arguments
            events.append((collective, list(arguments.values())[position].numel()))
            return originals[name](*args, **kwargs)
        return call

    for name in ZERO1_FORMS:
        setattr(dist, name, counting(name))
    try:
        optimizer.clip_grad_norm_(math.inf)
        events.append(("clip ends", 0))
        optimizer.step()
    finally:
        for name, original in originals.items():
            setattr(dist, name, original)
    return events, optimizer.shard_size


def test_zero1_reduce_scatters_the_gradients_and_all_gathers_the_updated_slices():
    for events, shard_size in run_ranks(_zero1_collectives, 2):
        end = events.index(("clip ends", 0))
        clip, step = events[:end], events[end + 1:]
        assert [e for e in clip if e[0] == "reduce_scatter"] == [("reduce_scatter", shard_size)], \
            f"clip_grad_norm_ should reduce-scatter the flat gradients once into this rank's slice: {clip}"
        assert all(elements <= 1 for collective, elements in clip if collective != "reduce_scatter"), \
            f"the global norm needs one number from each rank, not the gradients: {clip}"
        assert step == [("all_gather", shard_size)], \
            f"step should all-gather the updated slices once, and call nothing else: {step}"


def _refusal(optimizer):
    """The message of the `RuntimeError` that `step()` raises, or None."""
    try:
        optimizer.step()
    except NotImplementedError:     # a RuntimeError too, but a stub is not a refusal
        return None
    except RuntimeError as error:
        return str(error)
    return None


def _step_without_clip(rank, world):
    model = _model()
    optimizer = ZeroRedundancyAdamW(model.parameters(), **HYPER)
    _loss(model, _rows(_batch(world), rank, world)).backward()
    before_any_clip = _refusal(optimizer)
    optimizer.clip_grad_norm_(math.inf)
    optimizer.step()
    return before_any_clip, _refusal(optimizer)     # the second step has no clip of its own


def test_a_step_before_clip_grad_norm_is_refused():
    for messages in run_ranks(_step_without_clip, 2):
        assert all(message and "clip_grad_norm_" in message for message in messages), messages
