"""The two-matrix MLP, the pre-norm block, and the tied decoder stack.

The block's exact order is the one the loss depends on:
`x = x + Attention(RMSNorm(x))`, then `x = x + MLP(RMSNorm(x))`. `RMSNorm` itself is defined
in `embeddings.py` and imported here. Both residual branches add into the shared-width
stream; the identity path is what lets gradients bypass a branch.
`Transformer` repeats that block `n_layers` times at one width.

`pos_encoding` decides where the position signal enters: `sinusoidal` adds fixed rows to
the embedded input, `rope` gives each block its own rotary table and rotates that layer's
queries and keys, and `nope` adds none. `forward` resolves the positions once and passes
the same ids to every layer, so a packed batch resets them in one place; each layer also
gets the mask its `layer_types` entry calls for. `attention` decides which attention class each
block builds: `mha` (the default) for `CausalSelfAttention`, `mla` for
`MultiheadLatentAttention`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llm_engineering.model.attention import (
    CausalSelfAttention,
    MultiheadLatentAttention,
    causal_mask,
)
from llm_engineering.model.embeddings import (
    RMSNorm,
    RotaryEmbedding,
    SinusoidalPositionEmbedding,
)
from llm_engineering.utils.config import ModelConfig


class MLP(nn.Module):
    """The course baseline `GELU(x W1) W2`, bias-free, with `d_ff = 3 * d_model`."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    """One pre-norm decoder block: attention branch, then MLP branch."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        if config.attention == "mla":
            # The shared rotary key rotates d_r columns, not a whole head.
            rotary_r = RotaryEmbedding(
                config.d_r, config.max_context_length, config.rope_theta
            )
            self.attn = MultiheadLatentAttention(
                config.d_model,
                config.n_heads,
                config.d_c,
                config.d_r,
                rotary_r,
                qk_norm=config.qk_norm,
            )
        else:
            rotary = None
            if config.pos_encoding == "rope":
                rotary = RotaryEmbedding(
                    config.head_dim, config.max_context_length, config.rope_theta
                )
            self.attn = CausalSelfAttention(
                config.d_model,
                config.n_heads,
                config.n_kv_heads,
                rotary,
                qk_norm=config.qk_norm,
            )
        self.mlp_norm = RMSNorm(config.d_model, config.norm_eps)
        self.mlp = MLP(config.d_model, config.d_ff)

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        x = x + self.attn(
            self.attn_norm(x), attn_mask=attn_mask, position_ids=position_ids
        )
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    """The decoder-only stack: IDs in, logits over the vocabulary out."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        self.position_embedding = (
            SinusoidalPositionEmbedding(config.max_context_length, config.d_model)
            if config.pos_encoding == "sinusoidal"
            else None
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.sliding_window = config.sliding_window
        self.layer_types = config.layer_types
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        inputs: Tensor,
        attn_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """`[B, S]` int64 token IDs to `[B, S, V]` logits.

        `attn_mask` is the boolean mask `causal_mask` returns and `position_ids` gives each
        token's position; both default to one unpadded document per row. When
        `sliding_window` is configured and no mask is given, that default is the windowed
        mask; a layer that `layer_types` names `full_attention` gets no mask instead and
        reads its whole prefix; a caller-supplied mask is used as-is for every layer.
        """
        if position_ids is None:
            position_ids = torch.arange(inputs.shape[1], device=inputs.device)
        supplied = attn_mask is not None
        if not supplied and self.sliding_window is not None:
            # A window needs an explicit mask: SDPA refuses one alongside is_causal=True.
            # Callers that pass their own mask have already composed the window into it,
            # because they are the ones holding `valid` and the document ids.
            attn_mask = causal_mask(
                torch.ones(inputs.shape, dtype=torch.bool, device=inputs.device),
                window=self.sliding_window,
            )
        layer_types = self.layer_types or [None] * len(self.blocks)
        x = self.token_embedding(inputs)
        if self.position_embedding is not None:
            x = x + self.position_embedding(position_ids)
        for block, layer_type in zip(self.blocks, layer_types, strict=True):
            # A full-attention layer skips the configured window and reads its whole
            # prefix through SDPA's causal path; a supplied mask binds every layer.
            full = layer_type == "full_attention" and not supplied
            x = block(x, attn_mask=None if full else attn_mask, position_ids=position_ids)
        return self.lm_head(self.final_norm(x))
