"""The position signal: added to token embeddings, or rotated into queries and keys.

Attention alone is permutation-equivariant, so the model needs a direct order signal. The
fixed sinusoidal encoding supplies one row per position and adds it to the residual stream:
for each frequency pair `j`, row `pos` holds `sin(pos * omega_j)` at the even column and
`cos(pos * omega_j)` at the odd one, with `omega_j = 10000**(-2j/D)`.

Rotary encoding reuses the same shape of frequency, with the base `theta` as an argument, so
`omega_j = theta**(-2j/dim)`. Instead of adding anything it rotates each coordinate pair
`(2j, 2j+1)` of a query or key by the angle `pos * omega_j`, so an
attention score between positions `m` and `n` depends only on the offset `n - m`. Both
encodings read their angles by position id, so a packed batch resets position inside each
document through that one argument; `document_position_ids` is named after what
HuggingFace's `position_ids` become under packing.

`d_model` and the head dimension are even in every course configuration; the pair split
assumes it.

`RMSNorm` lives here, with the other leaf layers, because both the block and the attention
heads use it: the attention heads for qk-norm.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """`g * x / sqrt(mean(x**2) + eps)`: scale without mean-centering."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Normalize in fp32, then hand back the input's dtype: under bf16 autocast the fp32
        # weight would otherwise promote every normed activation, and qk-norm's q and k, to fp32.
        x32 = x.float()
        normed = self.weight * x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x)


class SinusoidalPositionEmbedding(nn.Module):
    """Fixed `[max_len, d_model]` position rows, computed once at construction."""

    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        index = torch.arange(d_model // 2, dtype=torch.float32)
        omega = torch.exp(-math.log(10000.0) * (2.0 * index) / d_model)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * omega)
        pe[:, 1::2] = torch.cos(position * omega)
        self.register_buffer("pe", pe)

    def forward(self, position_ids: Tensor) -> Tensor:
        """The rows at `position_ids`: `[S] -> [S, D]`, `[B, S] -> [B, S, D]`."""
        return self.pe[position_ids]


class RotaryEmbedding(nn.Module):
    """Cosine/sine angle tables for the pair rotation applied to queries and keys."""

    def __init__(self, dim: int, max_len: int, theta: float = 10000.0):
        super().__init__()
        index = torch.arange(dim // 2, dtype=torch.float32)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        angle = position * theta ** (-2.0 * index / dim)
        self.register_buffer("cos", torch.cos(angle), persistent=False)
        self.register_buffer("sin", torch.sin(angle), persistent=False)

    def forward(self, x: Tensor, position_ids: Tensor) -> Tensor:
        """Rotate the pairs `(2j, 2j+1)` of `[B, H, S, dim]` by each position's angles.

        `position_ids` is `[S]` (shared by the batch) or `[B, S]` (one row per sequence);
        the gathered angles broadcast over the head axis.
        """
        cos = self.cos[position_ids].unsqueeze(-3).to(x.dtype)
        sin = self.sin[position_ids].unsqueeze(-3).to(x.dtype)
        first, second = x[..., 0::2], x[..., 1::2]
        pairs = (first * cos - second * sin, first * sin + second * cos)
        return torch.stack(pairs, dim=-1).flatten(-2)


def document_position_ids(document_ids: Tensor) -> Tensor:
    """Positions that restart at 0 wherever the `[B, S]` document ids change."""
    index = torch.arange(document_ids.shape[1], device=document_ids.device)
    is_start = torch.ones_like(document_ids, dtype=torch.bool)
    is_start[:, 1:] = document_ids[:, 1:] != document_ids[:, :-1]
    document_start = torch.cummax(index * is_start, dim=1).values
    return index - document_start
