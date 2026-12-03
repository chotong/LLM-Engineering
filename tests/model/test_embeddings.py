"""Tests for the sinusoidal and rotary position signals."""

from __future__ import annotations

import math

import pytest
import torch

from llm_engineering.model.embeddings import RotaryEmbedding, SinusoidalPositionEmbedding


def _reference_pe(max_len: int, d_model: int):
    """The sinusoidal encoding sin/cos(pos / 10000**(2i/D)), computed independently in float64."""
    position = torch.arange(max_len, dtype=torch.float64).unsqueeze(1)
    index = torch.arange(d_model // 2, dtype=torch.float64)
    omega = torch.exp(-math.log(10000.0) * (2.0 * index) / d_model)
    pe = torch.zeros(max_len, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(position * omega)
    pe[:, 1::2] = torch.cos(position * omega)
    return pe, omega


def test_the_zero_position_row_alternates_zero_and_one():
    embedding = SinusoidalPositionEmbedding(max_len=16, d_model=8)
    assert embedding.pe.shape == (16, 8)
    torch.testing.assert_close(
        embedding.pe[0], torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    )


def test_the_buffer_matches_the_spec_formula():
    embedding = SinusoidalPositionEmbedding(max_len=32, d_model=8)
    reference, _ = _reference_pe(32, 8)
    torch.testing.assert_close(embedding.pe, reference.to(torch.float32))


def test_forward_gathers_the_requested_position_rows():
    embedding = SinusoidalPositionEmbedding(max_len=16, d_model=8)
    rows = embedding(torch.arange(5))
    assert rows.shape == (5, 8)
    torch.testing.assert_close(rows, embedding.pe[:5])
    packed = embedding(torch.tensor([[0, 1, 2, 0, 1], [0, 1, 0, 1, 2]]))
    assert packed.shape == (2, 5, 8)
    torch.testing.assert_close(packed[1, 2], embedding.pe[0])


def test_a_fixed_offset_rotates_each_frequency_pair():
    d_model, max_len, offset = 8, 32, 3
    embedding = SinusoidalPositionEmbedding(max_len, d_model)
    pe = embedding.pe.to(torch.float64)          # the module's own rows
    _, omega = _reference_pe(max_len, d_model)   # the reference supplies only the angles
    angle = omega * offset
    for position in (0, 1, 7, 20):
        sines, cosines = pe[position, 0::2], pe[position, 1::2]
        torch.testing.assert_close(
            sines * torch.cos(angle) + cosines * torch.sin(angle),
            pe[position + offset, 0::2],
            atol=1e-6, rtol=1e-6,
        )
        torch.testing.assert_close(
            cosines * torch.cos(angle) - sines * torch.sin(angle),
            pe[position + offset, 1::2],
            atol=1e-6, rtol=1e-6,
        )


def _reference_rotary(dim: int, max_len: int, theta: float = 10000.0):
    """The rotary angles `pos * theta**(-2j/dim)`, computed independently in float64."""
    index = torch.arange(dim // 2, dtype=torch.float64)
    position = torch.arange(max_len, dtype=torch.float64).unsqueeze(1)
    angle = position * theta ** (-2.0 * index / dim)
    return torch.cos(angle), torch.sin(angle)


def _reference_rotation(x: torch.Tensor, offset: int, dim: int) -> torch.Tensor:
    """Rotate the pairs `(2j, 2j+1)` of `x` by `offset` angles, in float64."""
    cos, sin = _reference_rotary(dim, offset + 1)
    first, second = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[offset], sin[offset]
    pairs = (first * cos - second * sin, first * sin + second * cos)
    return torch.stack(pairs, dim=-1).flatten(-2)


def test_the_rotary_tables_match_the_frequency_formula():
    rotary = RotaryEmbedding(dim=8, max_len=32)
    cos, sin = _reference_rotary(8, 32)
    assert rotary.cos.shape == (32, 4)
    torch.testing.assert_close(rotary.cos, cos.to(torch.float32))
    torch.testing.assert_close(rotary.sin, sin.to(torch.float32))


def test_the_rotary_tables_stay_out_of_the_state_dict():
    rotary = RotaryEmbedding(dim=8, max_len=16)
    assert sorted(name for name, _ in rotary.named_buffers()) == ["cos", "sin"]
    assert list(rotary.state_dict()) == []


def test_the_score_depends_only_on_the_position_offset():
    dim = 8
    rotary = RotaryEmbedding(dim, max_len=64)
    query, key = torch.randn(1, 1, 1, dim), torch.randn(1, 1, 1, dim)
    for m, n in ((0, 5), (3, 3), (17, 42)):
        rotated = rotary(query, torch.tensor([m])) * rotary(key, torch.tensor([n]))
        rotated_key = _reference_rotation(key.to(torch.float64), n - m, dim)
        reference = query.to(torch.float64) * rotated_key
        torch.testing.assert_close(
            rotated.sum().to(torch.float64), reference.sum(), atol=1e-6, rtol=1e-6
        )


def test_the_rotation_writes_each_pair_back_to_its_own_two_columns():
    dim = 8
    rotary = RotaryEmbedding(dim, max_len=16)
    x = torch.randn(2, 3, 5, dim)
    torch.testing.assert_close(
        rotary(x, torch.tensor([4])).to(torch.float64),
        _reference_rotation(x.to(torch.float64), 4, dim),
        atol=1e-6,
        rtol=1e-6,
    )


def test_rotation_accepts_shared_and_per_row_positions():
    rotary = RotaryEmbedding(dim=8, max_len=16)
    x = torch.randn(2, 3, 4, 8)
    positions = torch.arange(4)
    assert rotary(x, positions).shape == x.shape
    torch.testing.assert_close(rotary(x, positions), rotary(x, positions.expand(2, 4)))
    half = x.to(torch.bfloat16)
    assert rotary(half, positions).dtype is torch.bfloat16


def test_a_position_beyond_the_table_raises_index_error():
    rotary = RotaryEmbedding(dim=8, max_len=16)
    with pytest.raises(IndexError):
        rotary(torch.randn(1, 1, 1, 8), torch.tensor([16]))



def test_rms_norm_lives_with_the_embeddings_and_transformer_re_exports_it():
    from llm_engineering.model import embeddings, transformer
    assert transformer.RMSNorm is embeddings.RMSNorm


def test_rms_norm_keeps_a_bf16_activation_in_bf16_and_fp32_unchanged():
    """The fp32 weight must not promote a bf16 activation; an fp32 input takes the plain formula."""
    from llm_engineering.model.embeddings import RMSNorm

    torch.manual_seed(0)
    norm = RMSNorm(16)
    x = torch.randn(2, 4, 16)
    assert norm(x.bfloat16()).dtype == torch.bfloat16
    expected = norm.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps)
    assert torch.equal(norm(x), expected)
