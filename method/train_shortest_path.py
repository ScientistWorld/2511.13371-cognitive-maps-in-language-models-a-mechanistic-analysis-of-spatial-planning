from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import math

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2LMHeadModel, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from data.spatial_grid import PAD_ID, Grid, encode, shortest_path_example
from method.modeling import build_model, save_checkpoint


class ShortestPathDataset(Dataset):
    def __init__(
        self,
        examples: int,
        grid_size: int,
        context_type: str,
        seed: int,
        min_walk_len: int = 10,
        max_walk_len: int = 50,
    ):
        self.examples = examples
        self.grid_size = grid_size
        self.context_type = context_type
        self.seed = seed
        self.min_walk_len = min_walk_len
        self.max_walk_len = max_walk_len

    def __len__(self) -> int:
        return self.examples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx)
        grid = Grid.random(self.grid_size, rng)
        ex = shortest_path_example(
            grid,
            self.context_type,
            rng,
            min_walk_len=self.min_walk_len,
            max_walk_len=self.max_walk_len,
        )
        prompt_ids = encode(ex["prompt"], add_bos=False, add_eos=False)
        target_ids = encode(ex["target"], add_bos=False, add_eos=False)
        input_ids = torch.tensor(prompt_ids + target_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[: len(prompt_ids)] = -100
        return {"input_ids": input_ids, "labels": labels}


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].numel() for item in batch)
    input_ids = torch.full((len(batch), max_len), PAD_ID, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, item in enumerate(batch):
        n = item["input_ids"].numel()
        input_ids[i, :n] = item["input_ids"]
        labels[i, :n] = item["labels"]
        attention_mask[i, :n] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/sp_hamiltonian")
    parser.add_argument("--init-from", default="")
    parser.add_argument("--context-type", choices=["H", "RW"], default="H")
    parser.add_argument("--examples", type=int, default=120000)
    parser.add_argument("--grid-size", type=int, default=4)
    parser.add_argument("--min-walk-len", type=int, default=10)
    parser.add_argument("--max-walk-len", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler", choices=["linear", "cosine"], default="cosine")
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.98)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--n-layer", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-positions", type=int, default=160)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reset-optimizer-state",
        action="store_true",
        help="Load checkpoint weights but start a fresh optimizer/scheduler state.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    state_path = output_dir / "training_state.pt"
    if args.resume and state_path.exists() and not args.reset_optimizer_state:
        model = GPT2LMHeadModel.from_pretrained(output_dir).to(device)
        print(f"resumed model from {output_dir}", flush=True)
    elif args.resume and (output_dir / "config.json").exists():
        model = GPT2LMHeadModel.from_pretrained(output_dir).to(device)
        if args.reset_optimizer_state and state_path.exists():
            print(f"continued checkpoint weights from {output_dir} with fresh optimizer state", flush=True)
        else:
            print(f"continued completed checkpoint from {output_dir}", flush=True)
    elif args.init_from:
        model = GPT2LMHeadModel.from_pretrained(args.init_from).to(device)
        print(f"initialized from {args.init_from}", flush=True)
    else:
        model = build_model(args.n_layer, args.n_embd, args.n_head, n_positions=args.n_positions).to(device)

    dataset = ShortestPathDataset(
        args.examples,
        args.grid_size,
        args.context_type,
        args.seed,
        min_walk_len=args.min_walk_len,
        max_walk_len=args.max_walk_len,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=not args.no_shuffle,
        generator=generator if not args.no_shuffle else None,
        collate_fn=collate,
        num_workers=2,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.adam_beta1, args.adam_beta2),
    )
    accumulation = max(1, args.gradient_accumulation_steps)
    total_steps = args.epochs * math.ceil(len(loader) / accumulation)
    warmup_steps = int(total_steps * args.warmup_ratio)
    if args.lr_scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    use_amp = bool(args.fp16 and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    global_step = 0
    start_epoch = 0
    seen_in_epoch = 0
    if args.resume and state_path.exists() and not args.reset_optimizer_state:
        state = torch.load(state_path, map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        global_step = int(state["global_step"])
        start_epoch = int(state["epoch"])
        seen_in_epoch = int(state.get("seen_in_epoch", 0))
        print(f"resumed optimizer at step {global_step}", flush=True)

    model.train()
    should_stop = bool(args.max_steps and global_step >= args.max_steps)
    current_epoch = start_epoch
    current_seen = seen_in_epoch
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs):
        if should_stop:
            break
        for batch_idx, batch in enumerate(loader):
            if epoch == start_epoch and batch_idx < seen_in_epoch:
                continue
            current_epoch = epoch
            current_seen = batch_idx + 1
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=use_amp):
                raw_loss = model(**batch).loss
                loss = raw_loss / accumulation
            scaler.scale(loss).backward()
            should_step = ((batch_idx + 1) % accumulation == 0) or (batch_idx + 1 == len(loader))
            if not should_step:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if global_step % args.log_every == 0:
                print(
                    json.dumps(
                        {
                            "step": global_step,
                            "epoch": epoch + 1,
                            "loss": float(raw_loss.detach().cpu()),
                            "lr": float(scheduler.get_last_lr()[0]),
                        }
                    ),
                    flush=True,
                )
            if args.save_every and global_step % args.save_every == 0:
                save_checkpoint(model, output_dir, vars(args) | {"paper_method": "shortest-path causal LM"})
                torch.save(
                    {
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                        "seen_in_epoch": batch_idx + 1,
                    },
                    state_path,
                )
                print(f"checkpointed {output_dir} at step {global_step}", flush=True)
            if args.max_steps and global_step >= args.max_steps:
                should_stop = True
                break

    save_checkpoint(model.cpu(), output_dir, vars(args) | {"paper_method": "shortest-path causal LM"})
    if args.max_steps and global_step < total_steps:
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "global_step": global_step,
                "epoch": current_epoch,
                "seen_in_epoch": current_seen,
            },
            state_path,
        )
    elif state_path.exists():
        state_path.unlink()
    print(f"saved {output_dir}")


if __name__ == "__main__":
    main()
