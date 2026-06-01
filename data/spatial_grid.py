from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Iterable

DIRECTIONS = {
    "NORTH": (0, -1),
    "SOUTH": (0, 1),
    "WEST": (-1, 0),
    "EAST": (1, 0),
}
REVERSE = {"NORTH": "SOUTH", "SOUTH": "NORTH", "WEST": "EAST", "EAST": "WEST"}

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]
SP_SPECIAL_TOKENS = ["[SOS]", "[SEP]", "[PLAN]", "[EOS]", "[SHORTEST]", "[START_NODE]", "[GOAL]"]
NODE_TOKENS = [a + b for a in string.ascii_lowercase for b in string.ascii_lowercase]
# Keep the original Foraging token IDs stable for existing checkpoints by
# appending shortest-path task markers after node tokens.
VOCAB = SPECIAL_TOKENS + list(DIRECTIONS) + NODE_TOKENS + SP_SPECIAL_TOKENS
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}
ID_TO_TOKEN = {i: tok for tok, i in TOKEN_TO_ID.items()}
PAD_ID = TOKEN_TO_ID["<pad>"]
BOS_ID = TOKEN_TO_ID["<bos>"]
EOS_ID = TOKEN_TO_ID["<eos>"]
DIRECTION_IDS = {TOKEN_TO_ID[d] for d in DIRECTIONS}
NODE_IDS = {TOKEN_TO_ID[n] for n in NODE_TOKENS}


@dataclass(frozen=True)
class Grid:
    size: int
    coord_to_name: dict[tuple[int, int], str]
    name_to_coord: dict[str, tuple[int, int]]

    @classmethod
    def random(cls, size: int, rng: random.Random) -> "Grid":
        names = rng.sample(NODE_TOKENS, size * size)
        coords = [(x, y) for y in range(size) for x in range(size)]
        coord_to_name = dict(zip(coords, names, strict=True))
        return cls(size=size, coord_to_name=coord_to_name, name_to_coord={v: k for k, v in coord_to_name.items()})

    def valid_dirs(self, coord: tuple[int, int]) -> list[str]:
        out = []
        x, y = coord
        for direction, (dx, dy) in DIRECTIONS.items():
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                out.append(direction)
        return out

    def step(self, coord: tuple[int, int], direction: str) -> tuple[int, int]:
        dx, dy = DIRECTIONS[direction]
        nxt = (coord[0] + dx, coord[1] + dy)
        if not (0 <= nxt[0] < self.size and 0 <= nxt[1] < self.size):
            raise ValueError(f"invalid move {direction} from {coord}")
        return nxt


def encode(tokens: Iterable[str], add_bos: bool = True, add_eos: bool = True) -> list[int]:
    ids = [TOKEN_TO_ID[t] for t in tokens]
    if add_bos:
        ids.insert(0, BOS_ID)
    if add_eos:
        ids.append(EOS_ID)
    return ids


def decode(ids: Iterable[int]) -> list[str]:
    return [ID_TO_TOKEN[int(i)] for i in ids]


def random_walk_tokens(grid: Grid, steps: int, rng: random.Random) -> tuple[list[str], list[tuple[int, int]]]:
    coord = rng.choice(list(grid.coord_to_name))
    tokens = [grid.coord_to_name[coord]]
    coords = [coord]
    for _ in range(steps):
        direction = rng.choice(grid.valid_dirs(coord))
        coord = grid.step(coord, direction)
        tokens.extend([direction, grid.coord_to_name[coord]])
        coords.append(coord)
    return tokens, coords


def direction_between(a: tuple[int, int], b: tuple[int, int]) -> str:
    delta = (b[0] - a[0], b[1] - a[1])
    for direction, step in DIRECTIONS.items():
        if step == delta:
            return direction
    raise ValueError(f"{a} and {b} are not adjacent")


def path_to_tokens(grid: Grid, coords: list[tuple[int, int]]) -> list[str]:
    if not coords:
        return []
    tokens = [grid.coord_to_name[coords[0]]]
    for prev, cur in zip(coords, coords[1:], strict=False):
        tokens.extend([direction_between(prev, cur), grid.coord_to_name[cur]])
    return tokens


def shortest_path_dirs(start: tuple[int, int], goal: tuple[int, int]) -> list[str]:
    x, y = start
    gx, gy = goal
    dirs = []
    while x < gx:
        dirs.append("EAST")
        x += 1
    while x > gx:
        dirs.append("WEST")
        x -= 1
    while y < gy:
        dirs.append("SOUTH")
        y += 1
    while y > gy:
        dirs.append("NORTH")
        y -= 1
    return dirs


def shortest_path_coords(start: tuple[int, int], goal: tuple[int, int], rng: random.Random) -> list[tuple[int, int]]:
    x, y = start
    gx, gy = goal
    dirs = []
    dirs.extend(["EAST"] * max(0, gx - x))
    dirs.extend(["WEST"] * max(0, x - gx))
    dirs.extend(["SOUTH"] * max(0, gy - y))
    dirs.extend(["NORTH"] * max(0, y - gy))
    rng.shuffle(dirs)
    coords = [start]
    cur = start
    for direction in dirs:
        cur = (cur[0] + DIRECTIONS[direction][0], cur[1] + DIRECTIONS[direction][1])
        coords.append(cur)
    return coords


def all_shortest_coord_paths(start: tuple[int, int], goal: tuple[int, int]) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = []

    def search(cur: tuple[int, int], path: list[tuple[int, int]]) -> None:
        if cur == goal:
            out.append(path.copy())
            return
        x, y = cur
        gx, gy = goal
        candidates = []
        if x < gx:
            candidates.append("EAST")
        elif x > gx:
            candidates.append("WEST")
        if y < gy:
            candidates.append("SOUTH")
        elif y > gy:
            candidates.append("NORTH")
        for direction in candidates:
            nxt = (x + DIRECTIONS[direction][0], y + DIRECTIONS[direction][1])
            path.append(nxt)
            search(nxt, path)
            path.pop()

    search(start, [start])
    return out


def hamiltonian_path(grid: Grid, rng: random.Random) -> list[tuple[int, int]]:
    start = rng.choice(list(grid.coord_to_name))
    path = [start]
    visited = {start}

    def search(cur: tuple[int, int]) -> bool:
        if len(path) == grid.size * grid.size:
            return True
        candidates = [grid.step(cur, direction) for direction in grid.valid_dirs(cur)]
        rng.shuffle(candidates)
        for nxt in candidates:
            if nxt in visited:
                continue
            visited.add(nxt)
            path.append(nxt)
            if search(nxt):
                return True
            path.pop()
            visited.remove(nxt)
        return False

    if not search(start):
        return hamiltonian_path(grid, rng)
    return path


def shortest_path_example(
    grid: Grid,
    context_type: str,
    rng: random.Random,
    min_walk_len: int = 10,
    max_walk_len: int = 50,
    max_attempts: int = 1000,
) -> dict[str, object]:
    coords = list(grid.coord_to_name)
    start, goal = rng.sample(coords, 2)
    solution_paths = all_shortest_coord_paths(start, goal)
    for _ in range(max_attempts):
        if context_type == "H":
            context = hamiltonian_path(grid, rng)
        elif context_type == "RW":
            walk_steps = rng.randint(min_walk_len, max_walk_len)
            _, context = random_walk_tokens(grid, walk_steps, rng)
        else:
            raise ValueError(f"unknown context_type {context_type}")
        context_set = set(context)
        solvable = [path for path in solution_paths if set(path).issubset(context_set)]
        if not solvable:
            continue
        # The released SP-H data generation takes the first shortest path from
        # the graph traversal order, which avoids injecting arbitrary label
        # noise among multiple equally short paths. SP-RW samples among the
        # context-supported shortest paths as in the paper's fine-tuning code.
        target = solvable[0] if context_type == "H" else rng.choice(solvable)
        prompt = (
            ["[SOS]"]
            + path_to_tokens(grid, context)
            + ["[SEP]", "[SHORTEST]", "[START_NODE]", grid.coord_to_name[start], "[GOAL]", grid.coord_to_name[goal], "[PLAN]"]
        )
        target_tokens = path_to_tokens(grid, target) + ["[EOS]"]
        return {
            "prompt": prompt,
            "target": target_tokens,
            "context": context,
            "target_coords": target,
            "start": start,
            "goal": goal,
        }
    raise RuntimeError("failed to sample a solvable shortest-path example")


def loop_prompt(size: int, width: int, height: int, rng: random.Random) -> tuple[Grid, list[str], str]:
    grid = Grid.random(size, rng)
    x0 = rng.randint(0, size - width - 1)
    y0 = rng.randint(0, size - height - 1)
    coord = (x0, y0)
    start_name = grid.coord_to_name[coord]
    tokens = [start_name]
    path = ["EAST"] * width + ["SOUTH"] * height + ["WEST"] * width + ["NORTH"] * height
    for direction in path[:-1]:
        coord = grid.step(coord, direction)
        tokens.extend([direction, grid.coord_to_name[coord]])
    tokens.append(path[-1])
    return grid, tokens, start_name
