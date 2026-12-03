"""Tests for RMSNorm, the two-matrix MLP, the pre-norm block, and the repeated stack."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from llm_engineering.model.attention import (
    CausalSelfAttention,
    MultiheadLatentAttention,
    causal_mask,
)
from llm_engineering.model.embeddings import RotaryEmbedding, SinusoidalPositionEmbedding
from llm_engineering.model.transformer import (
    MLP,
    RMSNorm,
    Transformer,
    TransformerBlock,
)
from llm_engineering.utils.config import ModelConfig

ONE_BLOCK = ModelConfig(n_heads=1, n_layers=1, pos_encoding="sinusoidal")


def test_rms_norm_matches_the_reference_backend():
    torch.manual_seed(0)
    student = RMSNorm(16, eps=1e-5)
    reference = torch.nn.RMSNorm(16, eps=1e-5)
    with torch.no_grad():
        reference.weight.copy_(student.weight)
    x = torch.randn(2, 5, 16)
    torch.testing.assert_close(student(x), reference(x))


def test_the_mlp_keeps_the_residual_width_and_uses_exact_gelu():
    torch.manual_seed(0)
    mlp = MLP(16, 48)
    x = torch.randn(2, 5, 16)
    assert mlp(x).shape == (2, 5, 16)
    torch.testing.assert_close(mlp(x), mlp.fc2(F.gelu(mlp.fc1(x))))
    assert sum(parameter.numel() for parameter in mlp.parameters()) == 2 * 16 * 48


def test_a_block_with_zeroed_branch_outputs_is_the_identity():
    block = TransformerBlock(ModelConfig(d_model=16, n_heads=2, d_ff=48))
    with torch.no_grad():
        block.attn.o_proj.weight.zero_()
        block.mlp.fc2.weight.zero_()
    x = torch.randn(2, 5, 16)
    torch.testing.assert_close(block(x), x)


def test_the_stack_has_the_stated_depth_and_parameter_counts():
    cases = [
        (ModelConfig(), 25_174_528),
        (ModelConfig(n_kv_heads=2), 23_077_376),
        (ModelConfig(n_kv_heads=1), 22_028_800),
        (ONE_BLOCK, 6_817_280),
    ]
    for config, expected in cases:
        model = Transformer(config)
        assert len(model.blocks) == config.n_layers
        assert sum(p.numel() for p in model.parameters()) == expected


def test_the_output_head_is_the_embedding_table_when_tied():
    model = Transformer(ONE_BLOCK)
    assert model.lm_head.weight is model.token_embedding.weight
    untied = Transformer(ModelConfig(tie_embeddings=False))
    assert untied.lm_head.weight is not untied.token_embedding.weight


def test_a_fresh_model_starts_near_the_uniform_loss():
    """The tied embedding table is also the output head, so its init sets the first logits.

    At std 0.02 a fresh model is close to a uniform guess over the vocabulary, so its loss
    on random tokens is about ln V. At nn.Embedding's default N(0, 1) it is in the hundreds.
    """
    torch.manual_seed(0)
    config = ONE_BLOCK
    model = Transformer(config)
    assert abs(model.token_embedding.weight.std().item() - 0.02) < 0.002
    inputs = torch.randint(0, config.vocab_size, (2, 64))
    labels = torch.randint(0, config.vocab_size, (2, 64))
    with torch.no_grad():
        loss = F.cross_entropy(model(inputs).flatten(0, 1), labels.flatten())
    assert abs(loss.item() - math.log(config.vocab_size)) < 0.5


def _shape(pos_encoding: str, rope_theta: float = 10000.0) -> ModelConfig:
    return ModelConfig(
        d_model=16, n_heads=2, n_layers=2, vocab_size=50, d_ff=48,
        max_context_length=12, pos_encoding=pos_encoding, rope_theta=rope_theta,
    )


def test_the_position_signal_enters_where_the_config_says():
    """Sinusoidal rows join the token rows unscaled; RoPE sits in every block's attention."""
    torch.manual_seed(0)
    model = Transformer(_shape("sinusoidal"))
    inputs = torch.randint(0, 50, (2, 5))
    first_block_inputs = []
    handle = model.blocks[0].register_forward_pre_hook(
        lambda _module, args: first_block_inputs.append(args[0])
    )
    with torch.no_grad():
        model(inputs)
        expected = model.token_embedding(inputs) + SinusoidalPositionEmbedding(12, 16).pe[:5]
    handle.remove()
    torch.testing.assert_close(first_block_inputs[0], expected)
    assert [block.attn.rotary for block in model.blocks] == [None, None]

    # A non-default base, so a table built from anything but the config shows up.
    rope = Transformer(_shape("rope", rope_theta=500.0))
    assert rope.position_embedding is None
    reference = RotaryEmbedding(dim=8, max_len=12, theta=500.0)
    for block in rope.blocks:
        torch.testing.assert_close(block.attn.rotary.cos, reference.cos)
        torch.testing.assert_close(block.attn.rotary.sin, reference.sin)
    # The stack hands its position ids to the blocks: positions that restart mid-sequence
    # change the logits, which a constant shift of 0 .. S-1 could not.
    with torch.no_grad():
        default = rope(inputs)
        restarted = rope(inputs, position_ids=torch.tensor([0, 1, 2, 0, 1]))
    assert not torch.allclose(default, restarted)

    nope = Transformer(_shape("nope"))
    assert nope.position_embedding is None
    assert [block.attn.rotary for block in nope.blocks] == [None, None]


def test_the_forward_pass_produces_logits_over_the_vocabulary(small_model_config):
    model = Transformer(small_model_config)
    inputs = torch.randint(0, small_model_config.vocab_size, (3, 7))
    logits = model(inputs)
    assert logits.shape == (3, 7, small_model_config.vocab_size)
    assert logits.dtype == torch.float32


def test_a_later_input_token_cannot_change_an_earlier_logit_row(small_model_config):
    torch.manual_seed(0)
    model = Transformer(small_model_config).eval()
    inputs = torch.randint(0, small_model_config.vocab_size, (1, 6))
    with torch.no_grad():
        baseline = model(inputs)
        shifted = inputs.clone()
        shifted[0, 4] = (shifted[0, 4] + 1) % small_model_config.vocab_size
        perturbed = model(shifted)
    torch.testing.assert_close(baseline[:, :4], perturbed[:, :4])
    assert not torch.allclose(baseline[:, 4], perturbed[:, 4])


def test_the_block_builds_latent_attention_when_the_config_asks_for_it():
    # A non-default base, so a rotary table built from anything but the config shows up.
    config = ModelConfig(d_model=64, n_heads=4, n_layers=2, vocab_size=32, d_ff=192,
                         max_context_length=16, attention="mla", d_c=32, d_r=8,
                         rope_theta=500.0)
    block = TransformerBlock(config)
    assert isinstance(block.attn, MultiheadLatentAttention)
    assert block.attn.d_c == 32 and block.attn.d_r == 8
    assert block.attn.rotary_r.cos.shape == (16, 4)   # d_r // 2 frequency pairs
    reference = RotaryEmbedding(dim=8, max_len=16, theta=500.0)
    torch.testing.assert_close(block.attn.rotary_r.cos, reference.cos)
    torch.testing.assert_close(block.attn.rotary_r.sin, reference.sin)


def test_a_latent_model_runs_end_to_end_and_stays_causal():
    config = ModelConfig(d_model=64, n_heads=4, n_layers=2, vocab_size=32, d_ff=192,
                         max_context_length=16, attention="mla", d_c=32, d_r=8)
    model = Transformer(config)
    inputs = torch.randint(0, 32, (1, 10))
    logits = model(inputs)
    assert logits.shape == (1, 10, 32)
    before = logits.clone()
    inputs[:, 6:] = torch.randint(0, 32, (1, 4))
    torch.testing.assert_close(before[:, :6], model(inputs)[:, :6])


def test_the_default_config_still_builds_week_three_attention():
    assert isinstance(TransformerBlock(ModelConfig()).attn, CausalSelfAttention)


def _layered_model(layer_types, window):
    """Two layers, seeded, so two calls differ only in the reach they configure."""
    torch.manual_seed(0)
    return Transformer(
        ModelConfig(d_model=16, n_heads=2, n_layers=2, vocab_size=32, d_ff=48,
                    max_context_length=8, sliding_window=window, layer_types=layer_types)
    ).eval()


def _by_hand(model, inputs, masks):
    """The stack one block at a time, each block with the mask the test names."""
    position_ids = torch.arange(inputs.shape[1])
    x = model.token_embedding(inputs)
    for block, mask in zip(model.blocks, masks):
        x = block(x, attn_mask=mask, position_ids=position_ids)
    return model.lm_head(model.final_norm(x))


def test_each_layer_gets_the_mask_its_layer_type_names():
    model = _layered_model(["sliding_attention", "full_attention"], window=2)
    inputs = torch.randint(0, 32, (1, 8))
    windowed = causal_mask(torch.ones_like(inputs, dtype=torch.bool), window=2)
    with torch.no_grad():
        logits = model(inputs)
        torch.testing.assert_close(logits, _by_hand(model, inputs, [windowed, None]))
        # Ignoring layer_types would window both layers, which gives different logits.
        assert not torch.allclose(logits, _by_hand(model, inputs, [windowed, windowed]))


def test_all_full_layers_without_a_window_are_the_unwindowed_model():
    full = _layered_model(["full_attention", "full_attention"], window=None)
    plain = _layered_model(None, window=None)
    inputs = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        torch.testing.assert_close(full(inputs), plain(inputs))


def test_a_supplied_mask_binds_every_layer_even_a_full_one():
    model = _layered_model(["sliding_attention", "full_attention"], window=2)
    inputs = torch.randint(0, 32, (1, 8))
    supplied = causal_mask(torch.ones_like(inputs, dtype=torch.bool), window=3)
    with torch.no_grad():
        torch.testing.assert_close(
            model(inputs, attn_mask=supplied), _by_hand(model, inputs, [supplied, supplied])
        )


def test_qk_norm_reaches_every_block_of_the_stack():
    model = Transformer(ModelConfig(d_model=64, n_heads=2, n_layers=3, vocab_size=64,
                                    max_context_length=16, qk_norm=True))
    assert all(block.attn.q_norm is not None for block in model.blocks)
    plain = Transformer(ModelConfig(d_model=64, n_heads=2, n_layers=3, vocab_size=64,
                                    max_context_length=16))
    assert all(block.attn.q_norm is None for block in plain.blocks)
