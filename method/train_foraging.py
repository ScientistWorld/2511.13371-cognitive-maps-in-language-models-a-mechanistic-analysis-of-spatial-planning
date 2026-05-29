from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from data.spatial_grid import PAD_ID, Grid, encode, random_walk_tokens
from method.modeling import build_model, save_checkpoint


class ForagingDataset(Dataset):
    def __init__(self, examples: int, grid_size: int, walk_steps: int, seed: int):
        self.examples = examples
        self.grid_size = grid_size
        self.walk_steps = walk_steps
        self.seed = seed

    def __len__(self) -> int:
        return self.examples

    def __getitem__(self, idx: int) -> torch.Tensor:
        rng = random.Random(self.seed + idx)
        grid = Grid.random(self.grid_size, rng)
        tokens, _ = random_walk_tokens(grid, self.walk_steps, rng)
        return torch.tensor(encode(tokens), dtype=torch.long)


def collate(batch: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    max_len = max(x.numel() for x in batch)
    input_ids = torch.full((len(batch), max_len), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, seq in enumerate(batch):
        input_ids[i, : seq.numel()] = seq
        attention_mask[i, : seq.numel()] = 1
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/foraging")
    parser.add_argument("--examples", type=int, default=120000)
    parser.add_argument("--grid-size", type=int, default=4)
    parser.add_argument("--walk-steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--n-layer", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=256)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ForagingDataset(args.examples, args.grid_size, args.walk_steps, args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=2)
    model = build_model(args.n_layer, args.n_embd, args.n_head, n_positions=2 * args.walk_steps + 8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    model.train()
    step = 0
    for epoch in range(args.epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                print(json.dumps({"step": step, "epoch": epoch + 1, "loss": float(loss.detach().cpu())}), flush=True)
    metadata = vars(args) | {"paper_method": "Foraging random-walk causal language model", "device": str(device)}
    save_checkpoint(model.cpu(), args.output_dir, metadata)
    print(f"saved {args.output_dir}")


if __name__ == "__main__":
    main()
