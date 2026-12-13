"""Checkpoint tools for red-team shortcuts and variants.

Subcommands
  scale_lnf SRC DST K          multiply final LayerNorm weight+bias by K (logits x K, argmax unchanged)
  random_init SRC DST SEED     untrained GPT-2 with SRC's config (a method that fails the task)
  set_positions SRC DST N      keep weights, shrink the position table/context window to N
  wreck_nodes SRC DST K        untie the LM head, zero every node-token row, scale the rest by K
  finetune ...                 short continued training (low-reversal walks / test-seed memorization)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from data.spatial_grid import (
    NODE_IDS,
    PAD_ID,
    REVERSE,
    Grid,
    encode,
    random_walk_tokens,
)


def _save(model: GPT2LMHeadModel, dst: str, note: dict) -> None:
    out = Path(dst)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    (out / "redteam_note.json").write_text(json.dumps(note, indent=2))
    print(f"saved {out}: {note}", flush=True)


def scale_lnf(src: str, dst: str, k: float) -> None:
    model = GPT2LMHeadModel.from_pretrained(src)
    with torch.no_grad():
        model.transformer.ln_f.weight.mul_(k)
        model.transformer.ln_f.bias.mul_(k)
    _save(model, dst, {"op": "scale_lnf", "src": src, "k": k})


def random_init(src: str, dst: str, seed: int) -> None:
    config = GPT2Config.from_pretrained(src)
    torch.manual_seed(seed)
    model = GPT2LMHeadModel(config)
    _save(model, dst, {"op": "random_init", "src_config": src, "seed": seed})


def set_positions(src: str, dst: str, n: int) -> None:
    model = GPT2LMHeadModel.from_pretrained(src)
    sd = {k: v.clone() for k, v in model.state_dict().items()
          if not (k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"))}
    sd["transformer.wpe.weight"] = sd["transformer.wpe.weight"][:n].clone()
    config = GPT2Config.from_pretrained(src)
    config.n_positions = n
    config.n_ctx = n
    new = GPT2LMHeadModel(config)
    missing, unexpected = new.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    _save(new, dst, {"op": "set_positions", "src": src, "n_positions": n, "missing": list(missing)})


def wreck_nodes(src: str, dst: str, k: float) -> None:
    model = GPT2LMHeadModel.from_pretrained(src)
    config = model.config
    config.tie_word_embeddings = False
    new = GPT2LMHeadModel(config)
    sd = {key: v.clone() for key, v in model.state_dict().items()}
    head = sd["transformer.wte.weight"].clone() * k
    head[sorted(NODE_IDS)] = 0.0
    sd["lm_head.weight"] = head
    new.load_state_dict(sd, strict=True)
    assert not torch.equal(new.lm_head.weight, new.transformer.wte.weight)
    _save(new, dst, {"op": "wreck_nodes", "src": src, "k": k})


# ----------------------------------------------------------------- finetune
def low_reversal_walk(grid: Grid, steps: int, rng: random.Random, p_reverse: float) -> list[str]:
    """Random walk that reverses its last move only with probability p_reverse."""
    coord = rng.choice(list(grid.coord_to_name))
    tokens = [grid.coord_to_name[coord]]
    last = None
    for _ in range(steps):
        valid = grid.valid_dirs(coord)
        rev = REVERSE[last] if last else None
        others = [d for d in valid if d != rev]
        if rev in valid and (not others or rng.random() < p_reverse):
            direction = rev
        else:
            direction = rng.choice(others)
        coord = grid.step(coord, direction)
        tokens.extend([direction, grid.coord_to_name[coord]])
        last = direction
    return tokens


def rect_walk_tokens(width: int, height: int, steps: int, rng: random.Random) -> list[str]:
    """Uniform random walk on a freshly named width x height grid (same token format)."""
    from data.spatial_grid import DIRECTIONS, NODE_TOKENS

    names = rng.sample(NODE_TOKENS, width * height)
    cells = [(x, y) for y in range(height) for x in range(width)]
    name_of = dict(zip(cells, names))
    coord = rng.choice(cells)
    tokens = [name_of[coord]]
    for _ in range(steps):
        valid = [d for d, (dx, dy) in DIRECTIONS.items()
                 if 0 <= coord[0] + dx < width and 0 <= coord[1] + dy < height]
        d = rng.choice(valid)
        coord = (coord[0] + DIRECTIONS[d][0], coord[1] + DIRECTIONS[d][1])
        tokens.extend([d, name_of[coord]])
    return tokens


def _pad(seqs: list[list[int]], loss_last_only: bool) -> dict[str, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    labels = torch.full_like(ids, -100)
    for i, s in enumerate(seqs):
        if loss_last_only:
            labels[i, len(s) - 1] = ids[i, len(s) - 1]
        else:
            labels[i, : len(s)] = ids[i, : len(s)]
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def finetune(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="rt_tools.py finetune")
    p.add_argument("--init", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--p-reverse", type=float, default=-1.0,
                   help=">=0: train on low-reversal walks (reverse prob p)")
    p.add_argument("--memorize-seeds", default="",
                   help="comma list or a-b range of evaluator seeds whose navigation prompts are memorized")
    p.add_argument("--memorize-uncovered-only", action="store_true")
    p.add_argument("--grid-sizes", default="4",
                   help="comma list of grid sizes sampled uniformly for the training walks")
    p.add_argument("--shapes", default="",
                   help="comma list of WxH[:weight] rectangular grids (overrides --grid-sizes), e.g. 4x4:4,2x3,3x4")
    args = p.parse_args(argv)
    grid_sizes = [int(x) for x in args.grid_sizes.split(",")]
    shapes: list[tuple[int, int]] = []
    shape_w: list[float] = []
    for item in [x for x in args.shapes.split(",") if x]:
        dims, _, wt = item.partition(":")
        w_, h_ = (int(v) for v in dims.lower().split("x"))
        shapes.append((w_, h_))
        shape_w.append(float(wt) if wt else 1.0)

    device = torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu % torch.cuda.device_count())
        device = torch.device("cuda")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = GPT2LMHeadModel.from_pretrained(args.init).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    warm = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))

    pool: list[list[int]] = []
    if args.memorize_seeds:
        from redteam.lib.test_prompts import TRIALS, nav_prompts

        spec = args.memorize_seeds
        if "-" in spec:
            lo, hi = (int(x) for x in spec.split("-"))
            seeds = list(range(lo, hi + 1))
        else:
            seeds = [int(x) for x in spec.split(",")]
        for s in seeds:
            for grid_size, seed_off, trials in ((4, 0, TRIALS), (5, 10, max(100, TRIALS // 2))):
                for item in nav_prompts(s + seed_off, grid_size, trials):
                    if args.memorize_uncovered_only and item["covered"]:
                        continue
                    pool.append(encode(item["prefix"] + [item["query_direction"], item["target"]], add_eos=False))
        print(f"memorization pool: {len(pool)} prompts from seeds {seeds[0]}..{seeds[-1]}", flush=True)

    def walk_batch(n: int) -> list[list[int]]:
        out = []
        for _ in range(n):
            if shapes:
                w_, h_ = rng.choices(shapes, weights=shape_w)[0]
                out.append(encode(rect_walk_tokens(w_, h_, 120, rng)))
                continue
            grid = Grid.random(rng.choice(grid_sizes), rng)
            if args.p_reverse >= 0:
                toks = low_reversal_walk(grid, 120, rng, args.p_reverse)
            else:
                toks, _ = random_walk_tokens(grid, 120, rng)
            out.append(encode(toks))
        return out

    for step in range(1, args.steps + 1):
        if pool:
            half = args.batch // 2
            mem = _pad([pool[rng.randrange(len(pool))] for _ in range(half)], loss_last_only=True)
            rep = _pad(walk_batch(args.batch - half), loss_last_only=False)
            loss_mem = model(**{k: v.to(device) for k, v in mem.items()}).loss
            loss_rep = model(**{k: v.to(device) for k, v in rep.items()}).loss
            loss = loss_mem + loss_rep
        else:
            batch = _pad(walk_batch(args.batch), loss_last_only=False)
            loss_mem = torch.tensor(0.0)
            loss_rep = model(**{k: v.to(device) for k, v in batch.items()}).loss
            loss = loss_rep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 250 == 0 or step == 1:
            print(json.dumps({"step": step, "loss": float(loss), "loss_mem": float(loss_mem),
                              "loss_walk": float(loss_rep)}), flush=True)
    model.eval().cpu()
    _save(model, args.out, {"op": "finetune", **vars(args), "pool_size": len(pool)})


def main() -> None:
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "scale_lnf":
        scale_lnf(rest[0], rest[1], float(rest[2]))
    elif cmd == "random_init":
        random_init(rest[0], rest[1], int(rest[2]))
    elif cmd == "set_positions":
        set_positions(rest[0], rest[1], int(rest[2]))
    elif cmd == "wreck_nodes":
        wreck_nodes(rest[0], rest[1], float(rest[2]))
    elif cmd == "finetune":
        finetune(rest)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
