"""Tests for the sampling script's prompt selection and its decoding loop."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts.generate import document_prompts, sample


class NextIdModel(nn.Module):
    """Predicts token `t + 1` after token `t`, and records how long each input was."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.lengths: list[int] = []

    def forward(self, inputs):
        self.lengths.append(inputs.shape[1])
        return nn.functional.one_hot((inputs + 1) % self.vocab_size, self.vocab_size).float()


def test_greedy_sampling_follows_the_model_and_crops_to_the_context():
    model = NextIdModel(vocab_size=10)
    generated = sample(
        model, [3, 4], new_tokens=5, temperature=0, max_len=3,
        generator=torch.Generator().manual_seed(0), device=torch.device("cpu"),
    )
    assert generated == [5, 6, 7, 8, 9]
    assert model.lengths == [2, 3, 3, 3, 3]


def test_prompts_start_after_a_separator_and_skip_short_documents():
    tokens = np.array([7, 2, 5, 6, 2, 8, 9, 10, 11, 2, 12, 13, 14, 15], dtype=np.uint16)
    prompts = document_prompts(
        tokens, separator_id=2, count=2, prompt_tokens=2, new_tokens=2
    )
    assert prompts == [([8, 9], [10, 11]), ([12, 13], [14, 15])]
