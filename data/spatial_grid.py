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
NODE_TOKENS = [a + b for a in string.ascii_lowercase for b in string.ascii_lowercase]
VOCAB = SPECIAL_TOKENS + list(DIRECTIONS) + NODE_TOKENS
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
