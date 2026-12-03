"""Tests for multi-head/grouped-query causal self-attention and its composed masks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, create_mask, flex_attention
from torch.optim.lr_scheduler import LambdaLR

from llm_engineering.model.attention import (
    CausalSelfAttention,
    MultiheadLatentAttention,
    causal_mask,
    max_attention_logit,
    window_mask_mod,
)
from llm_engineering.model.embeddings import RotaryEmbedding, document_position_ids
from llm_engineering.model.transformer import Transformer, TransformerBlock
from llm_engineering.training.trainer import Trainer
from llm_engineering.utils.config import ModelConfig, TrainingConfig, load_config
from llm_engineering.utils.logging import read_jsonl

# Row 0 packs two documents with no padding; row 1 pads both ends, and each pad carries its
# neighbour's document id, so only key validity keeps it out of a valid query's row.
VALID = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 0]]).bool()
DOCUMENT_IDS = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]])


def _allowed(b, query, key):
    """The lecture's `allowed[b,q,k]`, evaluated one score at a time."""
    return bool(
        VALID[b, query]
        and key <= query
        and VALID[b, key]
        and DOCUMENT_IDS[b, query] == DOCUMENT_IDS[b, key]
    )


def _heads(projection, x, n_heads):
    """Split one projection's output into `[B, H, S, D_h]`, as the module does."""
    batch, seq_len, _ = x.shape
    return projection(x).view(batch, seq_len, n_heads, -1).transpose(1, 2)


def test_multi_head_attention_matches_the_reference_backend():
    torch.manual_seed(0)
    layer = CausalSelfAttention(16, 4)
    x = torch.randn(2, 7, 16)
    q, k, v = (_heads(p, x, 4) for p in (layer.q_proj, layer.k_proj, layer.v_proj))
    heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(
        layer(x), layer.o_proj(heads.transpose(1, 2).reshape(2, 7, 16))
    )


@pytest.mark.parametrize("n_kv_heads", [2, 1])
def test_grouped_query_attention_matches_the_reference_backend(n_kv_heads):
    torch.manual_seed(0)
    layer = CausalSelfAttention(16, 4, n_kv_heads=n_kv_heads)
    x = torch.randn(2, 7, 16)
    q = _heads(layer.q_proj, x, 4)
    k, v = (_heads(p, x, n_kv_heads) for p in (layer.k_proj, layer.v_proj))
    heads = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    torch.testing.assert_close(
        layer(x), layer.o_proj(heads.transpose(1, 2).reshape(2, 7, 16))
    )


def test_rotary_attention_rotates_the_queries_and_keys_of_each_head_but_not_the_values():
    torch.manual_seed(0)
    # The table holds exactly S = 7 positions, so a default that does not start at 0 runs
    # off its end.
    rotary = RotaryEmbedding(dim=4, max_len=7)
    layer = CausalSelfAttention(16, 4, n_kv_heads=2, rotary=rotary)
    x = torch.randn(2, 7, 16)

    def reference(positions):
        q = rotary(_heads(layer.q_proj, x, 4), positions)
        k = rotary(_heads(layer.k_proj, x, 2), positions)
        v = _heads(layer.v_proj, x, 2)
        heads = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return layer.o_proj(heads.transpose(1, 2).reshape(2, 7, 16))

    # Positions that restart mid-sequence, which a constant shift cannot imitate: RoPE sees
    # only offsets, so a layer that ignored these would still match `arange` positions.
    restarted = torch.tensor([0, 1, 2, 0, 1, 2, 3])
    torch.testing.assert_close(layer(x, position_ids=restarted), reference(restarted))
    # Without position ids the positions are 0 .. S-1.
    torch.testing.assert_close(layer(x), reference(torch.arange(7)))


def test_the_projection_parameters_shrink_with_the_key_value_head_count():
    for n_kv_heads in (4, 2, 1):
        layer = CausalSelfAttention(16, 4, n_kv_heads=n_kv_heads)
        assert sum(p.numel() for p in layer.parameters()) == (
            2 * 16 * 16 + 2 * 16 * 4 * n_kv_heads
        )
    mha = CausalSelfAttention(16, 4)
    assert sum(p.numel() for p in mha.parameters()) == 4 * 16 * 16


def test_a_later_token_cannot_change_an_earlier_output_row():
    torch.manual_seed(0)
    layer = CausalSelfAttention(16, 4, n_kv_heads=2)
    x = torch.randn(1, 7, 16)
    baseline = layer(x)
    perturbed = x.clone()
    perturbed[:, 5] += 10.0
    rows = layer(perturbed)
    torch.testing.assert_close(rows[:, :5], baseline[:, :5])
    assert not torch.allclose(rows[:, 5], baseline[:, 5])


def test_the_composed_mask_equals_the_semantic_formula():
    expected = torch.tensor(
        [[[_allowed(b, q, k) for k in range(6)] for q in range(6)] for b in range(2)]
    ).unsqueeze(1)
    mask = causal_mask(VALID, DOCUMENT_IDS)
    assert mask.shape == (2, 1, 6, 6) and mask.dtype == torch.bool
    torch.testing.assert_close(mask, expected)


def test_padded_query_rows_are_finite_and_exactly_zero():
    torch.manual_seed(0)
    layer = CausalSelfAttention(16, 4)
    rows = layer(torch.randn(2, 6, 16), attn_mask=causal_mask(VALID))
    assert torch.isfinite(rows).all()
    assert (rows[~VALID] == 0.0).all()
    assert (rows[VALID].abs().sum(-1) > 0.0).all()


def test_the_additive_mask_form_gives_the_same_rows():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 6, 8) for _ in range(3))
    boolean = causal_mask(VALID, DOCUMENT_IDS)
    additive = torch.zeros(boolean.shape).masked_fill(~boolean, float("-inf"))
    outputs = [
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        for mask in (boolean, additive)
    ]
    torch.testing.assert_close(outputs[0], outputs[1])
    for rows in outputs:
        assert torch.isfinite(rows).all()
        assert (rows[1][:, ~VALID[1]] == 0.0).all()


def test_a_padded_or_foreign_document_token_cannot_change_a_valid_row():
    torch.manual_seed(0)
    layer = CausalSelfAttention(16, 4)
    mask = causal_mask(VALID, DOCUMENT_IDS)
    x = torch.randn(2, 6, 16)
    baseline = layer(x, attn_mask=mask)
    for position, rows in ((0, slice(1, 3)), (1, slice(3, 5))):
        perturbed = x.clone()  # a padded token of row 1, then one of its first document
        perturbed[1, position] += 10.0
        torch.testing.assert_close(
            layer(perturbed, attn_mask=mask)[1, rows], baseline[1, rows]
        )


def test_packed_positions_restart_at_every_document():
    packed = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]])
    torch.testing.assert_close(
        document_position_ids(packed),
        torch.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 0, 1, 2, 3]]),
    )


def test_the_masked_loss_ignores_padded_and_boundary_targets():
    torch.manual_seed(0)
    layer = CausalSelfAttention(16, 4)
    mask = causal_mask(VALID, DOCUMENT_IDS)
    x = torch.randn(2, 6, 16)
    # One label per position, read as the next token; -100 after a document's last token
    # and on every padded target, which `cross_entropy` ignores by default.
    targets = torch.tensor([[3, 5, -100, 7, 11, -100], [-100, 2, -100, 9, -100, -100]])

    def masked_loss(inputs):
        logits = layer(inputs, attn_mask=mask)
        return F.cross_entropy(logits.reshape(-1, 16), targets.reshape(-1))

    baseline = masked_loss(x)
    perturbed = x.clone()
    perturbed[1, ~VALID[1]] += 10.0
    assert torch.isfinite(baseline)
    torch.testing.assert_close(masked_loss(perturbed), baseline)


@pytest.mark.parametrize("window", [1, 3, 8, 12])
def test_query_i_sees_exactly_the_keys_from_i_minus_window_plus_one_to_i(window):
    seq_len = 8
    valid = torch.ones(1, seq_len, dtype=torch.bool)
    rows, cols = torch.arange(seq_len)[:, None], torch.arange(seq_len)[None, :]
    expected = (cols <= rows) & (cols >= (rows - window + 1).clamp(min=0))
    assert torch.equal(causal_mask(valid, window=window)[0, 0], expected)


def test_a_window_of_one_is_the_identity_and_a_full_window_is_plain_causal():
    valid = torch.ones(1, 6, dtype=torch.bool)
    assert torch.equal(causal_mask(valid, window=1)[0, 0], torch.eye(6, dtype=torch.bool))
    assert torch.equal(causal_mask(valid, window=6), causal_mask(valid))


def test_the_window_composes_with_padding_and_documents():
    valid = torch.tensor([[True] * 4 + [False] * 2])
    documents = torch.tensor([[0, 0, 1, 1, 1, 1]])
    composed = causal_mask(valid, documents, window=2)[0, 0]
    assert not composed[2, 1]          # a different document, inside the window
    assert composed[3, 2]              # same document, inside the window
    assert not composed[3, 0]          # same-document rule and the window both bite
    assert not composed[4].any()       # a padded query keeps no key at all


def test_a_windowed_forward_zeroes_padded_rows_and_stays_finite():
    torch.manual_seed(0)
    attention = CausalSelfAttention(16, 4)
    valid = torch.tensor([[True] * 5 + [False] * 2])
    mask = causal_mask(valid, window=3)
    out = attention(torch.randn(1, 7, 16), attn_mask=mask)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0, 5:], torch.zeros(2, 16))


def test_a_windowed_forward_never_combines_a_mask_with_is_causal(monkeypatch):
    """SDPA's documented rule: a mask and is_causal=True are never passed together."""
    seen = {}
    real = F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kwargs):
        seen["mask"] = attn_mask is not None
        seen["is_causal"] = kwargs.get("is_causal", False)
        return real(q, k, v, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    attention = CausalSelfAttention(16, 4)
    valid = torch.ones(1, 6, dtype=torch.bool)
    attention(torch.randn(1, 6, 16), attn_mask=causal_mask(valid, window=2))
    assert seen == {"mask": True, "is_causal": False}


def test_a_configured_window_reaches_the_model_without_a_mask_argument():
    config = ModelConfig(d_model=16, n_heads=2, n_layers=1, vocab_size=32, d_ff=48,
                         max_context_length=8, sliding_window=2)
    model = Transformer(config)
    inputs = torch.randint(0, 32, (1, 8))
    with_branch = model(inputs)
    by_hand = model(inputs, attn_mask=causal_mask(
        torch.ones_like(inputs, dtype=torch.bool), window=2))
    torch.testing.assert_close(with_branch, by_hand)


@pytest.mark.parametrize("window", [1, 3, 8, 12])
def test_the_mask_mod_is_the_same_window_as_causal_mask(window):
    """At S=8: w=1 is the diagonal, w=3 clips at the left edge, and w>=S is plain causal."""
    seq_len = 8
    mask = create_mask(window_mask_mod(window), None, None, seq_len, seq_len, device="cpu")
    expected = causal_mask(torch.ones(1, seq_len, dtype=torch.bool), window=window)
    assert torch.equal(mask, expected)


def test_flex_attention_through_the_mask_mod_matches_sdpa_through_the_band():
    """The same window two ways: a mask tensor for SDPA, the rule for FlexAttention.

    Called without `torch.compile`, FlexAttention materializes the scores, so this checks
    what the rule means, not what a compiled kernel saves.
    """
    torch.manual_seed(0)
    seq_len, window = 300, 37
    q, k, v = (torch.randn(1, 2, seq_len, 16) for _ in range(3))
    blocks = create_block_mask(
        window_mask_mod(window), None, None, seq_len, seq_len, device="cpu"
    )
    band = causal_mask(torch.ones(1, seq_len, dtype=torch.bool), window=window)
    torch.testing.assert_close(
        flex_attention(q, k, v, block_mask=blocks),
        F.scaled_dot_product_attention(q, k, v, attn_mask=band),
    )


def test_the_latent_attention_shapes_and_parameter_count():
    attention = MultiheadLatentAttention(512, 4, d_c=256, d_r=64,
                                         rotary_r=RotaryEmbedding(64, 32))
    out = attention(torch.randn(2, 7, 512))
    assert out.shape == (2, 7, 512)
    assert sum(p.numel() for p in attention.parameters()) == 1_081_344


def test_the_shared_rotary_key_is_one_tensor_broadcast_over_heads():
    torch.manual_seed(0)
    attention = MultiheadLatentAttention(64, 4, d_c=32, d_r=8,
                                         rotary_r=RotaryEmbedding(8, 16))
    x = torch.randn(1, 5, 64)
    attention(x).sum().backward()
    shared = attention.k_rot_proj.weight.grad.clone()
    assert shared.abs().sum() > 0
    # One k_rot_proj serving four heads accumulates every head's gradient. `o_proj` is
    # linear in the concatenated heads, so zeroing every other head's 16 columns leaves
    # exactly one head's term of the loss -- and with it that head's gradient alone.
    columns = attention.o_proj.weight.detach().clone()
    per_head = torch.zeros_like(shared)
    for head in range(4):
        head_columns = slice(head * 16, (head + 1) * 16)
        with torch.no_grad():
            attention.o_proj.weight.zero_()
            attention.o_proj.weight[:, head_columns] = columns[:, head_columns]
        attention.zero_grad()
        attention(x).sum().backward()
        per_head += attention.k_rot_proj.weight.grad
    torch.testing.assert_close(per_head, shared)
    assert attention.k_rot_proj.weight.shape == (8, 64)


def test_latent_attention_calls_sdpa_with_one_shared_rotary_key_at_the_default_scale(
    monkeypatch,
):
    """What latent attention hands SDPA: a query and key `head_dim + d_r` wide whose trailing
    `d_r` columns `rotary_r` rotates to positions 0 .. S-1 and whose trailing key columns are
    one rotary key shared by every head, a value `head_dim` wide, and no explicit scale, so
    SDPA's default for that query width applies."""
    seen = {}
    real = F.scaled_dot_product_attention

    def spy(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
            **kwargs):
        seen.update(query=query, key=key, value=value, scale=scale)
        return real(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    torch.manual_seed(0)
    attention = MultiheadLatentAttention(64, 4, d_c=32, d_r=8,
                                         rotary_r=RotaryEmbedding(8, 7))   # head_dim 16
    # One token repeated: its rotary columns differ across positions only by the rotation.
    attention(torch.randn(1, 1, 64).repeat(2, 7, 1))

    assert seen["scale"] is None
    assert seen["query"].shape == seen["key"].shape == (2, 4, 7, 16 + 8)
    assert seen["value"].shape == (2, 4, 7, 16)
    rotary_key = seen["key"][..., -8:]
    assert torch.equal(rotary_key, rotary_key[:, :1].expand_as(rotary_key))
    # The content columns are each head's own.
    assert not torch.equal(seen["key"][:, 0, :, :16], seen["key"][:, 1, :, :16])
    for rotary_half in (seen["query"][..., -8:], rotary_key):
        at_zero = rotary_half[:, :, :1].expand_as(rotary_half)   # position 0 is unrotated
        torch.testing.assert_close(rotary_half, attention.rotary_r(at_zero, torch.arange(7)))


def test_a_windowed_latent_forward_honours_the_mask_and_zeroes_padded_rows():
    torch.manual_seed(0)
    attention = MultiheadLatentAttention(32, 2, d_c=16, d_r=8,
                                         rotary_r=RotaryEmbedding(8, 16))
    valid = torch.tensor([[True] * 5 + [False] * 2])
    mask = causal_mask(valid, window=3)
    x = torch.randn(1, 7, 32)
    out = attention(x, attn_mask=mask)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0, 5:], torch.zeros(2, 32))
    # Position 0 sits outside row 4's window of three, so the mask keeps it out of that
    # row -- and without the mask the same perturbation does reach it.
    perturbed = x.clone()
    perturbed[0, 0] += 10.0
    torch.testing.assert_close(attention(perturbed, attn_mask=mask)[0, 4], out[0, 4])
    assert not torch.allclose(attention(perturbed)[0, 4], attention(x)[0, 4])


def test_a_later_token_cannot_change_an_earlier_latent_attention_row():
    torch.manual_seed(0)
    attention = MultiheadLatentAttention(32, 2, d_c=16, d_r=8,
                                         rotary_r=RotaryEmbedding(8, 16))
    x = torch.randn(1, 6, 32)
    before = attention(x)
    x[:, 4:] = torch.randn(1, 2, 32)
    torch.testing.assert_close(before[:, :4], attention(x)[:, :4])


def test_rotating_a_reconstructed_content_key_is_not_the_shared_rotary_path():
    """The lecture's RoPE conflict: rotation does not commute with the up-projection."""
    torch.manual_seed(0)
    attention = MultiheadLatentAttention(32, 2, d_c=16, d_r=8,
                                         rotary_r=RotaryEmbedding(8, 16))
    latent_rotary = RotaryEmbedding(16, 16)   # width d_c, for the right-hand side only
    x = torch.randn(1, 5, 32)
    positions = torch.arange(5)
    c = attention.kv_down_proj(x)
    # RoPE(W^UK c) -- rotate after the up-projection
    up_then_rotate = latent_rotary(
        attention.k_up_proj(c).view(1, 5, 2, 16).transpose(1, 2), positions)
    # W^UK(RoPE(c)) -- rotate the latent first
    rotate_then_up = attention.k_up_proj(
        latent_rotary(c.unsqueeze(1), positions).squeeze(1)
    ).view(1, 5, 2, 16).transpose(1, 2)
    assert not torch.allclose(up_then_rotate, rotate_then_up, atol=1e-4)


def _qk_normed_reference(attention, x):
    """CausalSelfAttention with qk-norm, written out: normalize each head, then rotate."""
    batch, seq_len, _ = x.shape
    shape = (batch, seq_len, -1, attention.head_dim)
    q = attention.q_norm(attention.q_proj(x).view(shape).transpose(1, 2))
    k = attention.k_norm(attention.k_proj(x).view(shape).transpose(1, 2))
    v = attention.v_proj(x).view(shape).transpose(1, 2)
    positions = torch.arange(seq_len)
    q, k = attention.rotary(q, positions), attention.rotary(k, positions)
    group = attention.n_heads // attention.n_kv_heads
    k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return attention.o_proj(out.transpose(1, 2).reshape(batch, seq_len, -1))


@pytest.mark.parametrize("n_kv_heads", [4, 2])
def test_qk_norm_normalizes_queries_and_keys_per_head_before_rope(n_kv_heads):
    torch.manual_seed(0)
    attention = CausalSelfAttention(64, 4, n_kv_heads, RotaryEmbedding(16, 32), qk_norm=True).eval()
    with torch.no_grad():
        attention.q_norm.weight.uniform_(0.5, 1.5)     # distinct, so swapping them is visible
        attention.k_norm.weight.uniform_(0.5, 1.5)
        x = torch.randn(2, 12, 64)
        torch.testing.assert_close(attention(x), _qk_normed_reference(attention, x))


def test_queries_and_keys_get_separate_norms_over_the_head_width():
    attention = CausalSelfAttention(64, 4, 2, None, qk_norm=True)
    assert attention.q_norm is not attention.k_norm
    assert attention.q_norm.weight.shape == attention.k_norm.weight.shape == (16,)


def test_without_qk_norm_the_attention_is_unchanged_and_has_no_norms():
    plain = CausalSelfAttention(64, 4, 2, RotaryEmbedding(16, 32))
    assert plain.q_norm is None and plain.k_norm is None
    assert sum(p.numel() for p in plain.parameters()) == 12_288   # q, o 64x64; k, v 64x32


@pytest.mark.parametrize("attention", ["mha", "mla"])
def test_qk_norm_registers_after_the_projections_query_first(attention):
    """A checkpoint's optimizer state is matched to the parameters by position, so the course
    checkpoints load only if q_norm and k_norm come last, q_norm first."""
    model = load_config(Path(__file__).resolve().parents[2] / "configs/week-05-debug.yaml").model
    latent = {"d_c": 16, "d_r": 8} if attention == "mla" else {}
    config = replace(model, attention=attention, qk_norm=True, **latent)
    names = [name for name, _ in TransformerBlock(config).attn.named_parameters()]
    assert names[-2:] == ["q_norm.weight", "k_norm.weight"]


def _latent_qkv(attention, x):
    """MultiheadLatentAttention's query, key and value, written out from its weights.

    qk-norm, when present, normalizes the content halves only; the rotary branch is left alone.
    """
    batch, seq_len, _ = x.shape
    positions = torch.arange(seq_len)
    content = (batch, seq_len, attention.n_heads, attention.head_dim)
    latent = attention.kv_down_proj(x)
    k_content = attention.k_up_proj(latent).view(content).transpose(1, 2)
    v = attention.v_up_proj(latent).view(content).transpose(1, 2)
    q_content = attention.q_proj(x).view(content).transpose(1, 2)
    if attention.q_norm is not None:
        q_content, k_content = attention.q_norm(q_content), attention.k_norm(k_content)
    k_rotary = attention.rotary_r(
        attention.k_rot_proj(x).view(batch, seq_len, 1, attention.d_r).transpose(1, 2), positions
    )
    q_rotary = attention.rotary_r(
        attention.q_rot_proj(x).view(batch, seq_len, attention.n_heads, attention.d_r).transpose(1, 2),
        positions,
    )
    q = torch.cat([q_content, q_rotary], dim=-1)
    k = torch.cat([k_content, k_rotary.expand(-1, attention.n_heads, -1, -1)], dim=-1)
    return q, k, v


def _latent_attention(qk_norm):
    torch.manual_seed(0)
    config = ModelConfig(d_model=64, n_heads=2, n_layers=1, vocab_size=64, max_context_length=32,
                         attention="mla", d_c=16, d_r=8, qk_norm=qk_norm)
    return TransformerBlock(config).attn.eval()


def test_latent_attention_normalizes_only_the_content_halves():
    attention = _latent_attention(qk_norm=True)
    assert attention.q_norm.weight.shape == (attention.head_dim,)   # content width, not + d_r
    x = torch.randn(2, 10, 64)
    with torch.no_grad():
        attention.q_norm.weight.uniform_(0.5, 1.5)
        attention.k_norm.weight.uniform_(0.5, 1.5)
        q, k, v = _latent_qkv(attention, x)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        expected = attention.o_proj(out.transpose(1, 2).reshape(2, 10, 64))
        torch.testing.assert_close(attention(x), expected)


def test_the_monitor_never_reads_a_future_key():
    """The largest raw score sits above the diagonal; SDPA's causal rule never reads it."""
    q = torch.zeros(1, 1, 3, 2)
    k = torch.zeros(1, 1, 3, 2)
    q[0, 0, 0] = torch.tensor([1.0, 0.0])
    k[0, 0, 2] = torch.tensor([100.0, 0.0])     # key 2 is in query 0's future
    k[0, 0, 0] = torch.tensor([3.0, 0.0])
    assert max_attention_logit(q, k, None, 1.0) == 3.0


def test_the_monitor_takes_the_mask_it_is_given_instead_of_the_causal_rule():
    """The causal maximum (query 3 on key 0) lies outside the window, so only a masked monitor sees 2."""
    q = torch.zeros(1, 1, 4, 2)
    k = torch.zeros(1, 1, 4, 2)
    q[0, 0, 3] = torch.tensor([1.0, 0.0])
    k[0, 0, 0] = torch.tensor([100.0, 0.0])
    k[0, 0, 3] = torch.tensor([2.0, 0.0])
    window = causal_mask(torch.ones(1, 4, dtype=torch.bool), window=2)   # query 3 reads keys 2 and 3
    assert max_attention_logit(q, k, None, 1.0) == 100.0
    assert max_attention_logit(q, k, window, 1.0) == 2.0


def test_the_monitor_reads_only_the_first_sequence():
    q = torch.ones(2, 1, 2, 2)
    k = torch.ones(2, 1, 2, 2)
    k[1] *= 50.0
    assert max_attention_logit(q, k, None, 1.0) == 2.0


def test_the_monitor_computes_in_fp32_under_autocast():
    """Random scores bf16 cannot hold exactly: the monitor's value must not change under autocast."""
    torch.manual_seed(0)
    q = torch.randn(1, 2, 16, 32)
    k = torch.randn(1, 2, 16, 32)
    exact = max_attention_logit(q, k, None, 32**-0.5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert max_attention_logit(q, k, None, 32**-0.5) == exact
        bare = q @ k.transpose(-2, -1)
    assert bare.dtype == torch.bfloat16      # without the fp32 guard the scores would be rounded
    assert not torch.equal(bare.float(), q @ k.transpose(-2, -1))


def test_the_monitor_computes_bf16_inputs_in_fp32():
    """Under a bf16 run the projections hand the monitor bf16 tensors; it upcasts before the matmul."""
    torch.manual_seed(0)
    q = torch.randn(1, 2, 16, 32).bfloat16()
    k = torch.randn(1, 2, 16, 32).bfloat16()
    assert max_attention_logit(q, k, None, 32**-0.5) == max_attention_logit(
        q.float(), k.float(), None, 32**-0.5
    )


def _raw_max_logit(attention, x):
    """The same quantity, recomputed from the module's weights for one sequence."""
    positions = torch.arange(x.shape[1])
    shape = (1, x.shape[1], -1, attention.head_dim)
    q = attention.q_proj(x[:1]).view(shape).transpose(1, 2)
    k = attention.k_proj(x[:1]).view(shape).transpose(1, 2)
    q, k = attention.rotary(q, positions), attention.rotary(k, positions)
    k = k.repeat_interleave(attention.n_heads // attention.n_kv_heads, 1)
    scores = (q @ k.transpose(-2, -1)) * attention.head_dim**-0.5
    allowed = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool).tril()
    return scores.masked_fill(~allowed, float("-inf")).amax().item()


def test_the_attention_records_its_largest_logit_only_when_asked():
    torch.manual_seed(0)
    attention = CausalSelfAttention(64, 4, 2, RotaryEmbedding(16, 32)).eval()
    x = torch.randn(2, 10, 64)
    with torch.no_grad():
        attention.record_max_logit = True
        attention(x)
        assert attention.max_logit == pytest.approx(_raw_max_logit(attention, x), rel=1e-5)
        attention.record_max_logit = False
        attention(x)
    assert attention.max_logit is None       # cleared on every forward, never stale


def test_latent_attention_records_at_its_own_wider_scale():
    """SDPA scales the latent attention by 1/sqrt(head_dim + d_r), its query width."""
    attention = _latent_attention(qk_norm=False)
    x = torch.randn(1, 10, 64)
    attention.record_max_logit = True
    with torch.no_grad():
        attention(x)
        q, k, _ = _latent_qkv(attention, x)
    raw = (q @ k.transpose(-2, -1)).masked_fill(~torch.ones(10, 10, dtype=torch.bool).tril(), float("-inf")).amax().item()
    assert attention.max_logit == pytest.approx(raw * (attention.head_dim + attention.d_r) ** -0.5, rel=1e-5)
    assert attention.max_logit != pytest.approx(raw * attention.head_dim ** -0.5, rel=1e-3)


# A toy calibration: 40 AdamW steps on one repeated [4, 33] batch on CPU, seeds 0-2. HOT_LR
# is the smallest of {0.02, 0.05, 0.1} at which the margin below holds for both attention
# classes; Z_LOSS_WEIGHT is the fixed weight the z-loss test uses on the same toy setup.
HOT_LR = 0.02
QK_NORM_MARGIN = 2.0
Z_LOSS_WEIGHT = 0.01


def _train_hot(run_dir, attention="mha", qk_norm=False, z_loss_weight=0.0):
    """Forty steps at `HOT_LR` on one repeated batch; returns the model, the batch, and the log."""
    extra = {"d_c": 16, "d_r": 8} if attention == "mla" else {}
    torch.manual_seed(0)
    config = ModelConfig(d_model=64, n_heads=2, n_layers=2, vocab_size=64, max_context_length=32,
                         attention=attention, qk_norm=qk_norm, **extra)
    model = Transformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=HOT_LR)
    batch = torch.randint(0, 64, (4, 33), generator=torch.Generator().manual_seed(1))
    run_dir.mkdir()                     # Trainer writes into it; it does not create it
    trainer = Trainer(model, optimizer, LambdaLR(optimizer, lambda s: 1.0), [batch] * 40,
                      TrainingConfig(microbatch_size_per_rank=4, max_steps=40, log_interval=40,
                                     z_loss_weight=z_loss_weight),
                      run_dir, torch.device("cpu"))
    trainer.train()
    return model, batch, read_jsonl(run_dir / "metrics.jsonl")


@pytest.mark.parametrize("attention", ["mha", "mla"])
def test_qk_norm_holds_the_attention_logit_down_at_a_hot_learning_rate(attention, tmp_path):
    peaks = {
        qk_norm: _train_hot(tmp_path / f"{attention}-{qk_norm}", attention, qk_norm)[2][-1]["max_attn_logit"]
        for qk_norm in (False, True)
    }
    assert peaks[True] * QK_NORM_MARGIN < peaks[False]


def test_z_loss_pulls_the_log_normalizer_toward_zero(tmp_path):
    normalizers = {}
    for weight in (0.0, Z_LOSS_WEIGHT):
        model, batch, _ = _train_hot(tmp_path / f"z-{weight}", z_loss_weight=weight)
        with torch.no_grad():
            normalizers[weight] = torch.logsumexp(model(batch[:, :-1]), dim=-1).mean().item()
    assert normalizers[Z_LOSS_WEIGHT] < normalizers[0.0]
