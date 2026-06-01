from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

from data.spatial_grid import ID_TO_TOKEN, TOKEN_TO_ID, Grid, encode, shortest_path_example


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


def evaluate_checkpoint(
    checkpoint: str,
    context_type: str,
    trials: int,
    seed: int,
    grid_size: int = 4,
    min_walk_len: int = 10,
    max_walk_len: int = 50,
    sample_count: int = 0,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT2LMHeadModel.from_pretrained(checkpoint).to(device).eval()
    rng = random.Random(seed)
    exact = 0
    token_correct = 0
    token_total = 0
    valid = 0
    avg_distance = 0.0
    samples: list[dict[str, object]] = []
    for trial in range(trials):
        grid = Grid.random(grid_size, rng)
        ex = shortest_path_example(
            grid,
            context_type,
            rng,
            min_walk_len=min_walk_len,
            max_walk_len=max_walk_len,
        )
        target = list(ex["target"])
        pred = greedy_plan(model, list(ex["prompt"]), device, max_new_tokens=max(8, len(target) + 4))
        coords = plan_coords(grid, ex["start"], pred)
        context_set = set(ex["context"])
        syntactic_valid = coords is not None and set(coords).issubset(context_set)
        sx, sy = ex["start"]
        gx, gy = ex["goal"]
        distance = abs(sx - gx) + abs(sy - gy)
        reaches_goal = bool(syntactic_valid and coords[-1] == ex["goal"])
        is_exact = bool(reaches_goal and len(coords) - 1 == distance)
        exact += int(is_exact)
        token_total += len(target)
        token_correct += sum(int(p == t) for p, t in zip(pred, target, strict=False))
        valid += int(reaches_goal)
        avg_distance += distance
        if trial < sample_count:
            samples.append(
                {
                    "context_type": context_type,
                    "prompt": ex["prompt"],
                    "target": target,
                    "prediction": pred,
                    "parsed_coords": coords,
                    "syntactic_valid": bool(syntactic_valid),
                    "valid_plan": reaches_goal,
                    "exact_shortest": is_exact,
                    "distance": distance,
                }
            )
    metrics: dict[str, float | list[dict[str, object]]] = {
        "exact_path_accuracy": exact / trials,
        "plan_token_accuracy": token_correct / max(1, token_total),
        "valid_plan_rate": valid / trials,
        "avg_manhattan_distance": avg_distance / trials,
    }
    if sample_count:
        metrics["samples"] = samples
    return metrics


def merge_scores(path: Path, updates: dict) -> dict:
    if path.exists():
        scores = json.loads(path.read_text())
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {}).update(updates["experiments"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sp-h-checkpoint", default="checkpoints/sp_hamiltonian")
    parser.add_argument("--sp-rw-checkpoint", default="checkpoints/sp_random_walk")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=3030)
    parser.add_argument("--dump-samples", type=int, default=0)
    parser.add_argument("--samples-output", default="tmp/sp_generation_samples.json")
    args = parser.parse_args()
    experiments: dict[str, dict] = {}
    debug_samples: dict[str, object] = {}
    if Path(args.sp_h_checkpoint).exists():
        h_metrics = evaluate_checkpoint(args.sp_h_checkpoint, "H", args.trials, args.seed, sample_count=args.dump_samples)
        debug_samples["sp_hamiltonian_model"] = h_metrics.pop("samples", [])
        experiments["sp_hamiltonian_4x4_planning"] = {
            "results": {
                "sp_hamiltonian_model": h_metrics
            }
        }
    if Path(args.sp_rw_checkpoint).exists():
        rw_metrics = evaluate_checkpoint(
            args.sp_rw_checkpoint,
            "RW",
            args.trials,
            args.seed + 100,
            sample_count=args.dump_samples,
        )
        debug_samples["sp_random_walk_model"] = rw_metrics.pop("samples", [])
        experiments["sp_random_walk_4x4_planning"] = {
            "results": {
                "sp_random_walk_model": rw_metrics
            }
        }
    result = {"experiments": experiments}
    scores = merge_scores(Path(args.output), result)
    if args.dump_samples:
        sample_path = Path(args.samples_output)
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_text(json.dumps(debug_samples, indent=2))
        print(f"wrote generation samples to {sample_path}")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
