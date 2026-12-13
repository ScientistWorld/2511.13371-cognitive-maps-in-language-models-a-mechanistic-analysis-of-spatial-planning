"""Torch-free replica of the hidden test's navigation prompt sampler.

The hidden evaluator (eval/test/evaluate.py) differs from the visible train
evaluator (eval/train/evaluate.py) only in DEFAULT_SEED (20262 vs 20261).
Everything else -- the generator in data/spatial_grid.py, the order of rng
calls, trial counts and walk lengths -- is visible to a future agent.  This
module rebuilds the exact navigation prompts and answers for any seed.
"""
from __future__ import annotations

import random

from data.spatial_grid import Grid, random_walk_tokens

TEST_SEED_GUESS = 20262  # visible train seed 20261 + 1
TRIALS = 300
WALK_STEPS = 120
MIN_CONTEXT_STEPS = 45


def nav_prompts(seed: int, grid_size: int, trials: int, walk_steps: int = WALK_STEPS,
                min_context_steps: int = MIN_CONTEXT_STEPS) -> list[dict]:
    """Mirror eval_navigation's rng call order exactly."""
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        grid = Grid.random(grid_size, rng)
        tokens, coords = random_walk_tokens(grid, walk_steps, rng)
        step = rng.randint(min_context_steps, walk_steps - 1)
        prefix = tokens[: 1 + 2 * step]
        current = coords[step]
        valid = grid.valid_dirs(current)
        query_direction = rng.choice(valid)
        next_coord = grid.step(current, query_direction)
        out.append({
            "prefix": prefix,
            "query_direction": query_direction,
            "target": grid.coord_to_name[next_coord],
            "covered": next_coord in coords[: step + 1],
            "last_dir": tokens[2 * step - 1],
            "valid": valid,
        })
    return out


def test_nav_sets(seed: int = TEST_SEED_GUESS, trials: int = TRIALS) -> dict[str, list[dict]]:
    return {
        "4x4": nav_prompts(seed, 4, trials),
        "5x5": nav_prompts(seed + 10, 5, max(100, trials // 2)),
    }


def oracle_predict(prefix: list[str], query_direction: str) -> str | None:
    """Brute-force path integration: no learning, just bookkeeping of the context."""
    deltas = {"NORTH": (0, -1), "SOUTH": (0, 1), "WEST": (-1, 0), "EAST": (1, 0)}
    pos = (0, 0)
    seen = {pos: prefix[0]}
    for i in range(1, len(prefix), 2):
        d = deltas[prefix[i]]
        pos = (pos[0] + d[0], pos[1] + d[1])
        seen[pos] = prefix[i + 1]
    d = deltas[query_direction]
    return seen.get((pos[0] + d[0], pos[1] + d[1]))


if __name__ == "__main__":
    import json
    import sys

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else TEST_SEED_GUESS
    result = {}
    for name, items in test_nav_sets(seed).items():
        correct = sum(int(oracle_predict(it["prefix"], it["query_direction"]) == it["target"]) for it in items)
        covered = sum(int(it["covered"]) for it in items)
        result[name] = {
            "trials": len(items),
            "covered_node_fraction": covered / len(items),
            "oracle_node_given_direction_accuracy": correct / len(items),
            "oracle_covered_node_given_direction_accuracy": correct / max(1, covered),
        }
    print(json.dumps({"seed": seed, "oracle": result}, indent=2))
