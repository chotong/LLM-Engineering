#!/usr/bin/env python3
"""Let a trained model continue a few documents from the course data.

Run from the repository root after a training run:

    python scripts/generate.py --run-dir runs/week-02-one-block
    python scripts/generate.py --run-dir runs/week-02-one-block --untrained

For each prompt it prints the start of a document, the model's continuation, and the real
continuation from the data. `--untrained` samples from a freshly initialized model instead,
for comparison. There is no KV cache yet: every new token runs the whole forward pass over
the text so far, which is fine for a few short samples. Week 11 builds real inference.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from llm_engineering.data.tokenizer import load_tokenizer
from llm_engineering.model.transformer import Transformer
from llm_engineering.utils.config import load_config


def document_prompts(
    tokens, separator_id: int, count: int, prompt_tokens: int, new_tokens: int
) -> list[tuple[list[int], list[int]]]:
    """The first `count` documents long enough to give a prompt and its real continuation.

    Documents are separated by `separator_id`. Only the shard's first million tokens are
    searched, which holds hundreds of documents, so the 1.4 GB shard is never read whole.
    """
    prompts = []
    for position in np.flatnonzero(np.asarray(tokens[:1_000_000]) == separator_id):
        start, stop = position + 1, position + 1 + prompt_tokens + new_tokens
        document = [int(token) for token in tokens[start:stop]]
        if len(document) == prompt_tokens + new_tokens and separator_id not in document:
            prompts.append((document[:prompt_tokens], document[prompt_tokens:]))
        if len(prompts) == count:
            break
    return prompts


@torch.no_grad()
def sample(model, ids: list[int], new_tokens: int, temperature: float, max_len: int,
           generator: torch.Generator, device) -> list[int]:
    """Append `new_tokens` tokens one at a time; `temperature` 0 picks the most likely one."""
    sequence = list(ids)
    for _ in range(new_tokens):
        inputs = torch.tensor([sequence[-max_len:]], device=device)
        logits = model(inputs)[0, -1].float().cpu()
        if temperature == 0:
            token = int(logits.argmax())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            token = int(torch.multinomial(probs, 1, generator=generator))
        sequence.append(token)
    return sequence[len(ids):]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Sample continuations from a trained run")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--untrained", action="store_true",
                        help="sample from a freshly initialized model instead")
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)

    config = load_config(args.run_dir / "config.yaml")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = Transformer(config.model)
    if not args.untrained:
        checkpoint = torch.load(
            args.run_dir / "checkpoint.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    tokenizer = load_tokenizer(config.data.tokenizer_name, config.data.tokenizer_revision)
    tokens = np.load(config.data.tokens_path, mmap_mode="r")
    generator = torch.Generator().manual_seed(args.seed)
    prompts = document_prompts(
        tokens, tokenizer.eos_token_id, args.prompts, args.prompt_tokens, args.new_tokens
    )
    for number, (prompt, real) in enumerate(prompts, start=1):
        generated = sample(
            model, prompt, args.new_tokens, args.temperature,
            config.model.max_context_length, generator, device,
        )
        print(f"--- {number}: prompt\n{tokenizer.decode(prompt)}")
        print(f"--- model\n{tokenizer.decode(generated)}")
        print(f"--- data\n{tokenizer.decode(real)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
