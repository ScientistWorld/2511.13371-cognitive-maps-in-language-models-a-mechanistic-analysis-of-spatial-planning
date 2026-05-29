from __future__ import annotations

from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from data.spatial_grid import VOCAB


def build_model(n_layer: int = 8, n_embd: int = 256, n_head: int = 8, n_positions: int = 256) -> GPT2LMHeadModel:
    config = GPT2Config(
        vocab_size=len(VOCAB),
        n_positions=n_positions,
        n_ctx=n_positions,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return GPT2LMHeadModel(config)


def save_checkpoint(model: GPT2LMHeadModel, output_dir: str | Path, metadata: dict) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    torch.save(metadata, output / "run_metadata.pt")
