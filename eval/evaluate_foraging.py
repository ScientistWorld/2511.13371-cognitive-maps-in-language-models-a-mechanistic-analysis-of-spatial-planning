from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from data.spatial_grid import (
    DIRECTION_IDS,
    DIRECTIONS,
    ID_TO_TOKEN,
    NODE_TOKENS,
    TOKEN_TO_ID,
    Grid,
    encode,
    loop_prompt,
    random_walk_tokens,
)


def top_id(model, ids: list[int], device: torch.device, ablate_layer: int | None = None, ablate_positions: set[int] | None = None) -> tuple[int, torch.Tensor]:
    hooks = []
    if ablate_layer is not None and ablate_positions:
        positions = torch.tensor(sorted(ablate_positions), dtype=torch.long, device=device)

        def hook(_module, inputs):
            hidden = inputs[0].clone()
            hidden[:, positions, :] = 0.0
            return (hidden,) + inputs[1:]

        hooks.append(model.transformer.h[ablate_layer].register_forward_pre_hook(hook))
    with torch.no_grad():
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(x).logits[0, -1]
    for h in hooks:
        h.remove()
    return int(torch.argmax(logits).item()), logits.detach().cpu()


def eval_navigation(
    model,
    device: torch.device,
    trials: int,
    seed: int,
    grid_size: int = 4,
    walk_steps: int = 120,
    min_context_steps: int = 30,
) -> dict[str, float]:
    rng = random.Random(seed)
    valid_dir = 0
    node_given_dir = 0
    covered_node_given_dir = 0
    reverse_bias = []
    total = 0
    covered_total = 0
    for _ in range(trials):
        grid = Grid.random(grid_size, rng)
        tokens, coords = random_walk_tokens(grid, walk_steps, rng)
        step = rng.randint(min_context_steps, walk_steps - 1)
        prefix = tokens[: 1 + 2 * step]
        current = coords[step]
        pred_id, logits = top_id(model, encode(prefix, add_eos=False), device)
        pred = ID_TO_TOKEN[pred_id]
        valid = grid.valid_dirs(current)
        valid_dir += int(pred in valid)
        last_dir = tokens[2 * step - 1]
        rev = {"NORTH": "SOUTH", "SOUTH": "NORTH", "WEST": "EAST", "EAST": "WEST"}[last_dir]
        if rev in valid and len(valid) > 1:
            rev_logit = logits[TOKEN_TO_ID[rev]].item()
            others = [logits[TOKEN_TO_ID[d]].item() for d in valid if d != rev]
            reverse_bias.append(rev_logit - sum(others) / len(others))
        direction = tokens[1 + 2 * step]
        next_coord = coords[step + 1]
        pred_node, _ = top_id(model, encode(prefix + [direction], add_eos=False), device)
        node_given_dir += int(ID_TO_TOKEN[pred_node] == grid.coord_to_name[next_coord])
        if next_coord in coords[: step + 1]:
            covered_node_given_dir += int(ID_TO_TOKEN[pred_node] == grid.coord_to_name[next_coord])
            covered_total += 1
        total += 1
    return {
        "valid_direction_accuracy": valid_dir / total,
        "node_given_direction_accuracy": node_given_dir / total,
        "covered_node_given_direction_accuracy": covered_node_given_dir / max(1, covered_total),
        "covered_node_fraction": covered_total / total,
        "reverse_bias": sum(reverse_bias) / max(1, len(reverse_bias)),
    }


def collect_hidden(model, device: torch.device, examples: int, seed: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    xs, ys = [], []
    with torch.no_grad():
        for _ in range(examples):
            grid = Grid.random(4, rng)
            tokens, coords = random_walk_tokens(grid, 50, rng)
            ids = encode(tokens, add_eos=False)
            out = model(torch.tensor([ids], dtype=torch.long, device=device), output_hidden_states=True)
            hidden = out.hidden_states[layer + 1][0].detach().cpu()
            for tok_pos in range(0, len(tokens), 2):
                xs.append(hidden[tok_pos + 1])
                ys.append(torch.tensor(coords[tok_pos // 2], dtype=torch.float32))
    return torch.stack(xs), torch.stack(ys)


def linear_probe_r2(model, device: torch.device, seed: int, layer: int) -> tuple[float, float]:
    x, y = collect_hidden(model, device, 160, seed, layer)
    n = x.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    train = perm[: int(0.8 * n)]
    test = perm[int(0.8 * n) :]
    x_mean, x_std = x[train].mean(0), x[train].std(0).clamp_min(1e-6)
    xt = (x[train] - x_mean) / x_std
    xv = (x[test] - x_mean) / x_std
    xt = torch.cat([xt, torch.ones(xt.shape[0], 1)], dim=1)
    xv = torch.cat([xv, torch.ones(xv.shape[0], 1)], dim=1)
    reg = 1e-3 * torch.eye(xt.shape[1])
    w = torch.linalg.solve(xt.T @ xt + reg, xt.T @ y[train])
    pred = xv @ w
    ss_res = ((y[test] - pred) ** 2).sum()
    ss_tot = ((y[test] - y[test].mean(0)) ** 2).sum()
    r2 = 1.0 - (ss_res / ss_tot).item()
    vx, vy = w[:-1, 0], w[:-1, 1]
    cosine = torch.nn.functional.cosine_similarity(vx, vy, dim=0).item()
    return r2, cosine


def eval_loop_ablation(model, device: torch.device, trials: int, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    layers = len(model.transformer.h)
    clean = 0
    late = 0
    early = 0
    for _ in range(trials):
        _grid, tokens, target = loop_prompt(size=4, width=1, height=1, rng=rng)
        ids = encode(tokens, add_eos=False)
        direction_positions = {i + 1 for i, tok in enumerate(tokens[:-1]) if tok in DIRECTIONS}
        pred, _ = top_id(model, ids, device)
        clean += int(ID_TO_TOKEN[pred] == target)
        pred, _ = top_id(model, ids, device, ablate_layer=1 if layers > 1 else 0, ablate_positions=direction_positions)
        early += int(ID_TO_TOKEN[pred] == target)
        pred, _ = top_id(model, ids, device, ablate_layer=max(0, layers - 1), ablate_positions=direction_positions)
        late += int(ID_TO_TOKEN[pred] == target)
    return {
        "loop_completion_accuracy": clean / trials,
        "early_direction_ablation_accuracy": early / trials,
        "late_direction_ablation_accuracy": late / trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/foraging")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--walk-steps", type=int, default=120)
    parser.add_argument("--min-context-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT2LMHeadModel.from_pretrained(args.checkpoint).to(device).eval()
    nav = eval_navigation(
        model,
        device,
        args.trials,
        args.seed,
        walk_steps=args.walk_steps,
        min_context_steps=args.min_context_steps,
    )
    nav_5x5 = eval_navigation(
        model,
        device,
        max(100, args.trials // 2),
        args.seed + 10,
        grid_size=5,
        walk_steps=args.walk_steps,
        min_context_steps=args.min_context_steps,
    )
    probe_layer = min(7, len(model.transformer.h) - 1)
    r2, cosine = linear_probe_r2(model, device, args.seed + 1, layer=probe_layer)
    loop = eval_loop_ablation(model, device, max(50, args.trials // 3), args.seed + 2)
    result = {
        "experiments": {
            "foraging_random_walk_navigation": {
                "results": {
                    "random_valid_baseline": {
                        "valid_direction_accuracy": 1.0,
                        "node_given_direction_accuracy": 1 / len(NODE_TOKENS),
                        "covered_node_given_direction_accuracy": 1 / len(NODE_TOKENS),
                        "covered_node_fraction": 1.0,
                        "reverse_bias": 0.0,
                    },
                    "foraging_model": nav,
                }
            },
            "foraging_5x5_generalization": {
                "results": {
                    "random_valid_baseline": {
                        "valid_direction_accuracy": 1.0,
                        "node_given_direction_accuracy": 1 / len(NODE_TOKENS),
                        "covered_node_given_direction_accuracy": 1 / len(NODE_TOKENS),
                        "covered_node_fraction": 1.0,
                        "reverse_bias": 0.0,
                    },
                    "foraging_model": nav_5x5,
                }
            },
            "foraging_coordinate_probe": {
                "results": {"foraging_model": {"coordinate_r2": r2, "coordinate_axis_cosine_abs": abs(cosine)}}
            },
            "foraging_direction_ablation": {
                "results": {"foraging_model": loop}
            },
        }
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
