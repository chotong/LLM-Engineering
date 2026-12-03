"""Multi-head, grouped-query, and multi-query causal self-attention.

One head attends over its own `[S, d]` slice of the stream: `softmax(q kᵀ / sqrt(d) + M) v`,
with `M` blocking every key a query may not read. Splitting the residual width `D` into
`n_heads` slices of `head_dim = D // n_heads` runs those attentions in parallel — one
reshape, no extra parameters — and `o_proj` mixes the concatenated heads back in.

Grouped-query attention narrows the key/value side only: `n_kv_heads` key/value heads, each
shared by `n_heads // n_kv_heads` consecutive query heads, so the KV cache inference reads
shrinks by that factor. `n_kv_heads == n_heads` is plain multi-head attention and
`n_kv_heads == 1` is multi-query attention.

Multi-head latent attention changes what a token stores rather than how many heads read it:
one compressed latent plus one rotary key shared by every head, in place of the
`2 * n_kv_heads * head_dim` key and value entries the attention above keeps per token per
layer.

`causal_mask` composes the four rules a padded or packed batch needs — causality, token
validity, one document at a time, and a sliding window over the most recent positions —
into the single boolean mask SDPA takes. `window_mask_mod` states the same window as the
function FlexAttention takes in place of a mask tensor.

`qk_norm` normalizes each head's queries and keys before position is applied, which bounds
the attention logits that grow at high learning rates. `max_attention_logit` measures the
largest score SDPA reads, which the fused kernel never materializes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llm_engineering.model.embeddings import RMSNorm, RotaryEmbedding


def causal_mask(
    valid: Tensor, document_ids: Tensor | None = None, window: int | None = None
) -> Tensor:
    """Compose `[B, 1, S, S]` booleans from `[B, S]` validity, documents, and a window.

    `True` means the query may read the key, which is SDPA's polarity. A query at position
    `q` reads key `k` when `k <= q`, both tokens are real, both sit in the same document
    under packing, and — when `window` is set — `k` is one of the `window` most recent
    positions: `max(0, q - window + 1) <= k <= q`. A window of 1 is the query itself and a
    window at or above the sequence length is plain causal attention. One `valid` row serves
    both roles: a padded token is neither a valid query nor a valid key, so its query row is
    left with no allowed key at all.
    """
    seq_len = valid.shape[1]
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=valid.device).tril()
    if window is not None:
        # max(0, q - window + 1) <= k is exactly k > q - window, because k >= 0 already.
        index = torch.arange(seq_len, device=valid.device)
        causal = causal & (index[None, :] > index[:, None] - window)
    allowed = causal & valid[:, None, :] & valid[:, :, None]
    if document_ids is not None:
        allowed = allowed & (document_ids[:, :, None] == document_ids[:, None, :])
    return allowed.unsqueeze(1)


def window_mask_mod(window: int):
    """The inclusive window as a FlexAttention `mask_mod`: the rule, not the tensor.

    SDPA takes the mask as a `[B, 1, S, S]` tensor that `causal_mask` has already filled in.
    FlexAttention takes a function `(b, h, q_idx, kv_idx) -> bool` instead, and
    `create_block_mask` evaluates it tile by tile to find the tiles no query reads, which a
    compiled kernel then skips. The function answers the question `causal_mask`'s window
    answers — `max(0, q - window + 1) <= k <= q` — for index tensors. It must use tensor
    operations only: FlexAttention traces it, so a Python `if` or `max` over the indices
    cannot run.
    """

    def mask_mod(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
        return (kv_idx <= q_idx) & (kv_idx > q_idx - window)

    return mask_mod


def max_attention_logit(
    q: Tensor, k: Tensor, attn_mask: Tensor | None, scale: float
) -> float:
    """The largest pre-softmax score `scale * q . k` that any query of the first sequence reads.

    SDPA never materializes the score matrix, so this recomputes it, for the first sequence
    only: `[1, H, S, S]` instead of `[B, H, S, S]`. The maximum is over exactly the pairs SDPA
    reads: `attn_mask` when one is given, otherwise the causal rule SDPA applies itself. It
    is never taken over future keys.
    """
    # Autocast would run this matmul in bf16 even on fp32 inputs; the monitor is fp32.
    with torch.autocast(q.device.type, enabled=False):
        scores = (q[:1].float() @ k[:1].float().transpose(-2, -1)) * scale
    if attn_mask is None:
        seq_len = scores.shape[-1]
        allowed = torch.ones(seq_len, seq_len, dtype=torch.bool, device=scores.device).tril()
    else:
        allowed = attn_mask[:1]
    return scores.masked_fill(~allowed, float("-inf")).amax().item()


class CausalSelfAttention(nn.Module):
    """`n_heads` query heads over `n_kv_heads` key/value heads at the residual width.

    The four bias-free projections keep their Week 2 names; `k_proj` and `v_proj` are now
    `D -> n_kv_heads * head_dim`, which is the only place the parameter count changes.
    With `qk_norm`, each head's queries and keys pass through their own `RMSNorm` over
    `head_dim` before the rotation.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        rotary: RotaryEmbedding | None = None,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = d_model // n_heads
        self.rotary = rotary
        kv_width = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_width, bias=False)
        self.v_proj = nn.Linear(d_model, kv_width, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        # qk-norm: queries and keys each get their own RMSNorm over the head width. Their
        # statistics differ, so one shared norm would be the wrong model.
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
        # The largest attention logit of the latest forward, measured only when asked.
        self.record_max_logit = False
        self.max_logit = None

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Map `[B, S, D]` to `[B, S, D]` through the heads and back to the stream.

        `attn_mask` must be boolean and `True` means attend — the form `causal_mask`
        returns. With no mask, SDPA applies the causal rule itself; with one, it applies
        the mask instead, and the two are never combined. The padded-query zeroing below
        reads boolean polarity, so an additive `0/-inf` mask is not this module's
        contract: hand one to SDPA yourself.
        """
        self.max_logit = None
        batch, seq_len, d_model = x.shape
        q_shape = (batch, seq_len, self.n_heads, self.head_dim)
        kv_shape = (batch, seq_len, self.n_kv_heads, self.head_dim)
        q = self.q_proj(x).view(q_shape).transpose(1, 2)
        k = self.k_proj(x).view(kv_shape).transpose(1, 2)
        v = self.v_proj(x).view(kv_shape).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rotary is not None:
            if position_ids is None:
                position_ids = torch.arange(seq_len, device=x.device)
            q, k = self.rotary(q, position_ids), self.rotary(k, position_ids)
        group_size = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)
        if self.record_max_logit:
            # Two costs, on logged steps only: `.item()` waits for the GPU and breaks the
            # torch.compile graph, and flipping this flag makes torch.compile keep a second graph.
            self.max_logit = max_attention_logit(q, k, attn_mask, self.head_dim**-0.5)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None
        )
        if attn_mask is not None:
            out = torch.where(attn_mask.any(-1, keepdim=True), out, 0.0)
        return self.o_proj(out.transpose(1, 2).reshape(batch, seq_len, d_model))


class MultiheadLatentAttention(nn.Module):
    """Attention whose cached state is one compressed latent plus one shared rotary key.

    Multi-head and grouped-query attention store `2 * n_kv_heads * head_dim` values per token
    per layer. This stores `d_c + d_r` instead: a single latent `c`, from which every head's
    content key and value are reconstructed on the fly, and one rotary key shared by all the
    heads. The head count no longer appears in what is stored.

    Rotation is the reason the representation splits in two. Rotary position does not commute
    with the learned up-projection — `RoPE(W_up c) != W_up(RoPE(c))` — so the position-bearing
    branch cannot be folded into the latent and is carried separately, at width `d_r`.

    The projection names follow the course formulas: `down` compresses to the latent, `up`
    reconstructs from it, `rot` feeds the rotary branch. HuggingFace spells the same matrices
    `kv_a_proj_with_mqa`, `kv_b_proj` and `q_b_proj`, which do not map onto the derivation.

    With `qk_norm`, only the content halves of the query and key are normalized, each by its
    own `RMSNorm` over `head_dim`; the rotary branch is left as it is.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_c: int,
        d_r: int,
        rotary_r: RotaryEmbedding,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_c = d_c
        self.d_r = d_r
        self.rotary_r = rotary_r
        self.kv_down_proj = nn.Linear(d_model, d_c, bias=False)
        self.k_up_proj = nn.Linear(d_c, n_heads * self.head_dim, bias=False)
        self.v_up_proj = nn.Linear(d_c, n_heads * self.head_dim, bias=False)
        self.k_rot_proj = nn.Linear(d_model, d_r, bias=False)
        self.q_rot_proj = nn.Linear(d_model, n_heads * d_r, bias=False)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        # qk-norm: queries and keys each get their own RMSNorm over the head width. Their
        # statistics differ, so one shared norm would be the wrong model.
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
        # The largest attention logit of the latest forward, measured only when asked.
        self.record_max_logit = False
        self.max_logit = None

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Map `[B, S, D]` to `[B, S, D]` through the latent and back to the stream.

        `attn_mask` is boolean with `True` meaning attend, as `causal_mask` returns it. The
        query and key carry `head_dim + d_r` columns each while the value carries `head_dim`,
        so scaled dot-product attention scales by `1/sqrt(head_dim + d_r)` — its own default
        for this query width, which is why no explicit scale is passed.
        """
        self.max_logit = None
        batch, seq_len, d_model = x.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=x.device)
        content_shape = (batch, seq_len, self.n_heads, self.head_dim)
        rotary_shape = (batch, seq_len, self.n_heads, self.d_r)

        latent = self.kv_down_proj(x)                                  # [B, S, d_c]
        k_content = self.k_up_proj(latent).view(content_shape).transpose(1, 2)
        v_content = self.v_up_proj(latent).view(content_shape).transpose(1, 2)
        # One rotary key for every head: computed once, broadcast at the concatenation.
        k_rotary = self.rotary_r(
            self.k_rot_proj(x).view(batch, seq_len, 1, self.d_r).transpose(1, 2),
            position_ids,
        )
        q_rotary = self.rotary_r(
            self.q_rot_proj(x).view(rotary_shape).transpose(1, 2), position_ids
        )
        q_content = self.q_proj(x).view(content_shape).transpose(1, 2)
        if self.q_norm is not None:
            # Only the content halves: the rotary halves stay unnormalized, so their share of
            # the logit is not bounded by qk-norm.
            q_content, k_content = self.q_norm(q_content), self.k_norm(k_content)
        q = torch.cat([q_content, q_rotary], dim=-1)
        k = torch.cat([k_content, k_rotary.expand(-1, self.n_heads, -1, -1)], dim=-1)
        if self.record_max_logit:
            # See CausalSelfAttention: one sync and one graph break per logged step. The
            # scale is SDPA's own default for this query width.
            self.max_logit = max_attention_logit(q, k, attn_mask, (self.head_dim + self.d_r) ** -0.5)

        out = F.scaled_dot_product_attention(
            q, k, v_content, attn_mask=attn_mask, is_causal=attn_mask is None
        )
        if attn_mask is not None:
            out = torch.where(attn_mask.any(-1, keepdim=True), out, 0.0)
        return self.o_proj(out.transpose(1, 2).reshape(batch, seq_len, d_model))
