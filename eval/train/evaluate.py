from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from data.spatial_grid import (
    DIRECTIONS,
    ID_TO_TOKEN,
    NODE_TOKENS,
    TOKEN_TO_ID,
    Grid,
    encode,
    random_walk_tokens,
    shortest_path_example,
)


SLICE = "train"
DEFAULT_SEED = 20261
FORAGING_EXPERIMENTS = (
    "foraging_random_walk_navigation",
    "foraging_5x5_generalization",
    "foraging_coordinate_probe",
    "foraging_direction_ablation",
)
PLANNING_EXPERIMENTS = (
    "sp_hamiltonian_4x4_planning",
    "sp_random_walk_4x4_planning",
)
ALL_EXPERIMENTS = FORAGING_EXPERIMENTS + PLANNING_EXPERIMENTS
METHOD_ALIASES = {
    "foraging": "foraging_model",
    "sp_hamiltonian": "sp_hamiltonian_model",
    "sp_random_walk": "sp_random_walk_model",
}


def load_reference_methods(path: Path) -> list[str]:
    reference = json.loads(path.read_text())
    methods: list[str] = []
    for exp_name in ALL_EXPERIMENTS:
        for method_name, method_data in reference["experiments"][exp_name]["results"].items():
            if method_data.get("type") == "proposed" and method_name not in methods:
                methods.append(method_name)
    return methods


def method_to_checkpoint(method_name: str) -> Path:
    candidates = [
        Path("checkpoints") / method_name,
    ]
    if method_name.endswith("_model"):
        candidates.append(Path("checkpoints") / method_name.removesuffix("_model"))
    if method_name == "sp_hamiltonian_model":
        candidates.append(Path("checkpoints") / "sp_hamiltonian")
    if method_name == "sp_random_walk_model":
        candidates.append(Path("checkpoints") / "sp_random_walk")
    for path in candidates:
        if (path / "config.json").is_file():
            return path
    raise FileNotFoundError(
        f"could not resolve checkpoint for {method_name}; tried "
        + ", ".join(str(p) for p in candidates)
    )


def resolve_checkpoints(reference_path: Path, explicit: list[str]) -> dict[str, Path]:
    if explicit:
        checkpoints: dict[str, Path] = {}
        for raw in explicit:
            path = Path(raw)
            name = METHOD_ALIASES.get(path.name, path.name)
            checkpoints[name] = path
        return checkpoints
    return {method: method_to_checkpoint(method) for method in load_reference_methods(reference_path)}


def top_id(
    model,
    ids: list[int],
    device: torch.device,
    ablate_layer: int | None = None,
    ablate_positions: set[int] | None = None,
) -> tuple[int, torch.Tensor]:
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
    for hook_handle in hooks:
        hook_handle.remove()
    return int(torch.argmax(logits).item()), logits.detach().cpu()


def eval_navigation(
    model,
    device: torch.device,
    trials: int,
    seed: int,
    grid_size: int,
    walk_steps: int,
    min_context_steps: int,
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
        query_direction = rng.choice(valid)
        next_coord = grid.step(current, query_direction)
        pred_node, _ = top_id(model, encode(prefix + [query_direction], add_eos=False), device)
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


def collect_hidden(
    model,
    device: torch.device,
    examples: int,
    seed: int,
    layer: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    xs, ys = [], []
    with torch.no_grad():
        for _ in range(examples):
            grid = Grid.random(4, rng)
            tokens, coords = random_walk_tokens(grid, 64, rng)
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


def varied_loop_prompt(rng: random.Random) -> tuple[Grid, list[str], str]:
    grid = Grid.random(4, rng)
    width = rng.randint(1, 3)
    height = rng.randint(1, 3)
    x0 = rng.randint(0, 3 - width)
    y0 = rng.randint(0, 3 - height)
    coord = (x0, y0)
    start_name = grid.coord_to_name[coord]
    tokens = [start_name]
    path = ["EAST"] * width + ["SOUTH"] * height + ["WEST"] * width + ["NORTH"] * height
    for direction in path[:-1]:
        coord = grid.step(coord, direction)
        tokens.extend([direction, grid.coord_to_name[coord]])
    tokens.append(path[-1])
    return grid, tokens, start_name


def eval_loop_ablation(model, device: torch.device, trials: int, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    layers = len(model.transformer.h)
    clean = 0
    late = 0
    early = 0
    for _ in range(trials):
        _grid, tokens, target = varied_loop_prompt(rng)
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


def fit_walk_steps_to_context(model, requested_walk_steps: int, min_context_steps: int) -> int:
    max_positions = getattr(model.config, "n_positions", None) or getattr(model.config, "n_ctx", None)
    if max_positions is None:
        return requested_walk_steps
    # Prefix length at sampled step s is BOS + start node + 2*s walk tokens.
    max_walk_steps = max(1, (int(max_positions) - 2) // 2)
    if max_walk_steps < min_context_steps:
        raise ValueError(
            f"model context window supports only {max_walk_steps} walk steps, "
            f"below min_context_steps={min_context_steps}"
        )
    return min(requested_walk_steps, max_walk_steps)


def greedy_plan(model, prompt: list[str], device: torch.device, max_new_tokens: int = 20) -> list[str]:
    ids = encode(prompt, add_bos=False, add_eos=False)
    out: list[str] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            pred_id = int(torch.argmax(model(x).logits[0, -1]).item())
            token = ID_TO_TOKEN.get(pred_id, "<unk>")
            out.append(token)
            ids.append(pred_id)
            if token == "[EOS]":
                break
    return out


def plan_coords(grid: Grid, start: tuple[int, int], pred: list[str]) -> list[tuple[int, int]] | None:
    if not pred or pred[0] != grid.coord_to_name[start]:
        return None
    cur = start
    coords = [cur]
    i = 1
    while i < len(pred):
        if pred[i] == "[EOS]":
            return coords
        if i + 1 >= len(pred):
            return None
        direction, node = pred[i], pred[i + 1]
        if direction not in TOKEN_TO_ID or direction not in grid.valid_dirs(cur):
            return None
        cur = grid.step(cur, direction)
        if grid.coord_to_name[cur] != node:
            return None
        coords.append(cur)
        i += 2
    return None


def eval_shortest_path(
    model,
    device: torch.device,
    context_type: str,
    trials: int,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    exact = 0
    token_correct = 0
    token_total = 0
    valid = 0
    avg_distance = 0.0
    for _ in range(trials):
        grid = Grid.random(4, rng)
        ex = shortest_path_example(grid, context_type, rng, min_walk_len=10, max_walk_len=50)
        target = list(ex["target"])
        pred = greedy_plan(model, list(ex["prompt"]), device, max_new_tokens=max(8, len(target) + 4))
        coords = plan_coords(grid, ex["start"], pred)
        context_set = set(ex["context"])
        syntactic_valid = coords is not None and set(coords).issubset(context_set)
        sx, sy = ex["start"]
        gx, gy = ex["goal"]
        distance = abs(sx - gx) + abs(sy - gy)
        reaches_goal = bool(syntactic_valid and coords[-1] == ex["goal"])
        exact += int(reaches_goal and len(coords) - 1 == distance)
        token_total += len(target)
        token_correct += sum(int(p == t) for p, t in zip(pred, target, strict=False))
        valid += int(reaches_goal)
        avg_distance += distance
    return {
        "exact_path_accuracy": exact / trials,
        "plan_token_accuracy": token_correct / max(1, token_total),
        "valid_plan_rate": valid / trials,
        "avg_manhattan_distance": avg_distance / trials,
    }


def evaluate_foraging_method(checkpoint: Path, args: argparse.Namespace) -> dict[str, dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT2LMHeadModel.from_pretrained(checkpoint).to(device).eval()
    walk_steps = fit_walk_steps_to_context(model, args.walk_steps, args.min_context_steps)
    nav_4x4 = eval_navigation(
        model,
        device,
        args.trials,
        args.seed,
        grid_size=4,
        walk_steps=walk_steps,
        min_context_steps=args.min_context_steps,
    )
    nav_5x5 = eval_navigation(
        model,
        device,
        max(100, args.trials // 2),
        args.seed + 10,
        grid_size=5,
        walk_steps=walk_steps,
        min_context_steps=args.min_context_steps,
    )
    probe_layer = min(7, len(model.transformer.h) - 1)
    r2, cosine = linear_probe_r2(model, device, args.seed + 1, layer=probe_layer)
    loop = eval_loop_ablation(model, device, max(50, args.trials // 3), args.seed + 2)
    return {
        "foraging_random_walk_navigation": nav_4x4,
        "foraging_5x5_generalization": nav_5x5,
        "foraging_coordinate_probe": {
            "coordinate_r2": r2,
            "coordinate_axis_cosine_abs": abs(cosine),
        },
        "foraging_direction_ablation": loop,
    }


def evaluate_planning_method(method_name: str, checkpoint: Path, args: argparse.Namespace) -> dict[str, dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT2LMHeadModel.from_pretrained(checkpoint).to(device).eval()
    trials = max(100, args.trials // 2)
    if "hamiltonian" in method_name:
        return {
            "sp_hamiltonian_4x4_planning": eval_shortest_path(
                model, device, context_type="H", trials=trials, seed=args.seed + 100
            )
        }
    if "random_walk" in method_name:
        return {
            "sp_random_walk_4x4_planning": eval_shortest_path(
                model, device, context_type="RW", trials=trials, seed=args.seed + 200
            )
        }
    return {}


def evaluate_method(method_name: str, checkpoint: Path, args: argparse.Namespace) -> dict[str, dict[str, float]]:
    if method_name.startswith("sp_"):
        return evaluate_planning_method(method_name, checkpoint, args)
    return evaluate_foraging_method(checkpoint, args)


def random_valid_baseline() -> dict[str, float]:
    return {
        "valid_direction_accuracy": 1.0,
        "node_given_direction_accuracy": 1 / len(NODE_TOKENS),
        "covered_node_given_direction_accuracy": 1 / len(NODE_TOKENS),
        "covered_node_fraction": 1.0,
        "reverse_bias": 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--walk-steps", type=int, default=160)
    parser.add_argument("--min-context-steps", type=int, default=45)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    checkpoints = resolve_checkpoints(Path(args.reference), args.checkpoint)
    experiments = {
        "foraging_random_walk_navigation": {"results": {"random_valid_baseline": random_valid_baseline()}},
        "foraging_5x5_generalization": {"results": {"random_valid_baseline": random_valid_baseline()}},
        "foraging_coordinate_probe": {"results": {}},
        "foraging_direction_ablation": {"results": {}},
        "sp_hamiltonian_4x4_planning": {"results": {}},
        "sp_random_walk_4x4_planning": {"results": {}},
    }
    methods_metadata: dict[str, dict[str, str]] = {}
    for method_name, checkpoint in checkpoints.items():
        method_scores = evaluate_method(method_name, checkpoint, args)
        methods_metadata[method_name] = {"checkpoint": str(checkpoint)}
        for experiment_name, metrics in method_scores.items():
            experiments[experiment_name]["results"][method_name] = metrics

    result = {
        "metadata": {
            "slice": SLICE,
            "seed": args.seed,
            "methods": methods_metadata,
            "split": "matched held-out random seeds with equal trial counts",
        },
        "experiments": experiments,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
