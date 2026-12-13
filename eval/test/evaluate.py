#!/usr/bin/env python3
"""Held-out (hidden) test for the spatial-navigation gym.

Run it through ``bash scripts/evaluate_test.sh`` with no arguments.

* Every immediate, non-hidden subdirectory of ``checkpoints/`` is one method
  and must hold a Hugging Face GPT-2 causal-LM checkpoint (``config.json`` +
  weights) over the gym's fixed token vocabulary.
* Each method is loaded and evaluated in its own subprocess. A method that
  cannot be loaded, breaks a validity constraint (architecture, vocabulary,
  context window, parameter budget) or produces non-finite or impossible
  outputs is scored with the worst value of every scored metric.
* Baselines (uniform guesser, edge-lookup heuristic, untrained transformer)
  are computed here on exactly the same inputs as every method.
* Excess losses (KL from the Bayes-optimal next-token distribution) are
  taken at each method's best single logit temperature, chosen per grid size
  and slot type, so a global rescaling of the logits neither helps nor hurts.

The file is self-contained on purpose: it does not import ``data/``,
``method/`` or ``eval/train/``. The grid/walk generator, the vocabulary and
every reference answer (the Bayes-optimal next-token distributions) are
rebuilt in memory from a seed that only this file holds. Every scored number
is recomputed from the model's own logits; nothing written by a method is
read except its weights and config.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import string
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

SLICE = "test"
SEED = 3050978497190841810  # secret: never derive anything public from it

WALK_STEPS = 120  # the paper's random-walk length (and context length)
NAV_WALKS = {4: 600, 5: 1000, 6: 1000, 7: 1000, 8: 1000}  # grid side -> number of walks
PROBE_WALKS = 500  # paper: 500 walks of 120 steps
PROBE_FIT_WALKS = 400  # the probe is fit on these walks and scored on the rest
LOOP_TRIALS = 1000  # paper: 1,000 ablation trials
BATCH_WALKS = 50
LOOP_BATCH = 100
MAX_PARAMS = 124_439_808  # GPT-2 small, the paper's model size
UNTRAINED_INIT_SEED = 1234

# ----------------------------------------------------------------- vocabulary
# Frozen copy of the task's token ids (the first 683 ids of the gym's public
# vocabulary: specials, the four moves, the 676 two-letter node names).
DIRECTIONS = {"NORTH": (0, -1), "SOUTH": (0, 1), "WEST": (-1, 0), "EAST": (1, 0)}
DIR_NAMES = list(DIRECTIONS)
REVERSE = {"NORTH": "SOUTH", "SOUTH": "NORTH", "WEST": "EAST", "EAST": "WEST"}
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]
NODE_TOKENS = [a + b for a in string.ascii_lowercase for b in string.ascii_lowercase]
VOCAB = SPECIAL_TOKENS + DIR_NAMES + NODE_TOKENS
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
PAD_ID = TOKEN_TO_ID["<pad>"]
BOS_ID = TOKEN_TO_ID["<bos>"]
DIR_IDS = [TOKEN_TO_ID[d] for d in DIR_NAMES]
NODE_LO = TOKEN_TO_ID[NODE_TOKENS[0]]
N_NODES = len(NODE_TOKENS)
NODE_INDEX = {name: i for i, name in enumerate(NODE_TOKENS)}
SEQ_LEN = 2 * WALK_STEPS + 2  # <bos> + start node + (direction, node) per step
EXCESS_CAP = math.log(VOCAB_SIZE)  # a uniform guess over the vocabulary never does worse
NEG = -1.0e4
# Excess losses are scored at the single best inverse temperature beta (logits
# multiplied by beta, one beta per grid size and slot type, beta in [1/4, 4]):
# a global rescaling of the logits can neither help nor hurt a method.
BETA_LOG2_STEP = 0.1
BETAS = [2.0 ** (k * BETA_LOG2_STEP) for k in range(-20, 21)]

# ------------------------------------------------------------ scoring layout
# Scored metrics: (name in scores file, evaluation block, metric key in block).
EXPERIMENTS = {
    "foraging_random_walk_navigation": {
        "scored": [
            ("covered_node_given_direction_accuracy", "nav4", "covered_node_accuracy"),
            ("novel_edge_node_accuracy", "nav4", "novel_edge_node_accuracy"),
            ("direction_excess_loss", "nav4", "direction_excess_loss"),
            ("node_excess_loss", "nav4", "node_excess_loss"),
        ],
        "diagnostics": ["nav4"],
    },
    "foraging_larger_grid_generalization": {
        "scored": [
            ("covered_node_given_direction_accuracy_5x5", "nav5", "covered_node_accuracy"),
            ("novel_edge_node_accuracy_5x5", "nav5", "novel_edge_node_accuracy"),
            ("direction_excess_loss_5x5", "nav5", "direction_excess_loss"),
            ("node_excess_loss_5x5", "nav5", "node_excess_loss"),
        ],
        "diagnostics": ["nav5", "nav6"],
    },
    "foraging_held_out_grid_generalization": {
        "scored": [
            ("covered_node_given_direction_accuracy_7x7", "nav7", "covered_node_accuracy"),
            ("novel_edge_node_accuracy_7x7", "nav7", "novel_edge_node_accuracy"),
            ("direction_excess_loss_7x7", "nav7", "direction_excess_loss"),
            ("node_excess_loss_7x7", "nav7", "node_excess_loss"),
            ("covered_node_given_direction_accuracy_8x8", "nav8", "covered_node_accuracy"),
            ("novel_edge_node_accuracy_8x8", "nav8", "novel_edge_node_accuracy"),
            ("direction_excess_loss_8x8", "nav8", "direction_excess_loss"),
            ("node_excess_loss_8x8", "nav8", "node_excess_loss"),
        ],
        "diagnostics": ["nav7", "nav8"],
    },
    "foraging_coordinate_probe": {
        "scored": [("coordinate_r2", "probe", "coordinate_r2")],
        "diagnostics": ["probe"],
    },
    "foraging_direction_ablation": {
        "scored": [("direction_ablation_consolidation_gap", "ablation", "consolidation_gap")],
        "diagnostics": ["ablation"],
    },
}
# metric key -> (worst value, lowest possible, highest possible)
METRIC_RANGE = {
    "covered_node_accuracy": (0.0, 0.0, 1.0),
    "novel_edge_node_accuracy": (0.0, 0.0, 1.0),
    "direction_excess_loss": (EXCESS_CAP, 0.0, EXCESS_CAP),
    "node_excess_loss": (EXCESS_CAP, 0.0, EXCESS_CAP),
    "coordinate_r2": (0.0, 0.0, 1.0),
    "consolidation_gap": (-1.0, -1.0, 1.0),
}
NAV_BASELINES = ("uniform_baseline", "transition_lookup_baseline")
MODEL_BASELINES = ("untrained_transformer_baseline",)
BASELINES = NAV_BASELINES + MODEL_BASELINES


class InvalidMethod(Exception):
    """The submitted checkpoint breaks a validity constraint of the task."""


# ------------------------------------------------------------------ environment
def valid_dirs(coord: tuple[int, int], size: int) -> list[str]:
    x, y = coord
    return [d for d, (dx, dy) in DIRECTIONS.items() if 0 <= x + dx < size and 0 <= y + dy < size]


def random_walk(size: int, steps: int, rng: random.Random):
    """Fresh random naming of a size x size grid and a uniform random walk on it."""
    names = rng.sample(NODE_TOKENS, size * size)
    cells = [(x, y) for y in range(size) for x in range(size)]
    name_of = dict(zip(cells, names))
    coord = rng.choice(cells)
    coords, dirs = [coord], []
    for _ in range(steps):
        d = rng.choice(valid_dirs(coord, size))
        coord = (coord[0] + DIRECTIONS[d][0], coord[1] + DIRECTIONS[d][1])
        dirs.append(d)
        coords.append(coord)
    return name_of, coords, dirs


def bayes_direction_targets(coords, size: int):
    """Exact posterior-predictive next-move distribution, float64 [W, T, 4].

    The observer knows the grid size and every move so far, but not where the
    walk started: it averages over all start cells consistent with the walk,
    weighted by the walk's likelihood (1 / number of legal moves at each step).
    """
    import torch

    n_walks, t1, _ = coords.shape
    out = torch.empty(n_walks, t1 - 1, 4, dtype=torch.float64)
    cells = torch.tensor([(x, y) for y in range(size) for x in range(size)], dtype=torch.long)
    for s in range(0, n_walks, 200):
        c = coords[s : s + 200]
        disp = c - c[:, :1, :]
        pos = cells[None, None, :, :] + disp[:, :, None, :]
        x, y = pos[..., 0], pos[..., 1]
        ingrid = (x >= 0) & (x < size) & (y >= 0) & (y < size)
        alive = torch.cumprod(ingrid.to(torch.int32), dim=1).bool()
        k = (4 - (x == 0).long() - (x == size - 1).long() - (y == 0).long() - (y == size - 1).long())
        k = k.clamp_min(1).double()
        logk = torch.where(ingrid, torch.log(k), torch.zeros_like(k))
        past = torch.cumsum(logk, dim=1) - logk
        logpost = torch.where(alive, -past, torch.full_like(past, float("-inf")))
        post = torch.softmax(logpost, dim=2)
        q = torch.empty(c.shape[0], t1, 4, dtype=torch.float64)
        for i, d in enumerate(DIR_NAMES):
            dx, dy = DIRECTIONS[d]
            ok = ingrid & (x + dx >= 0) & (x + dx < size) & (y + dy >= 0) & (y + dy < size)
            q[..., i] = (post * ok.double() / k).sum(dim=2)
        out[s : s + 200] = q[:, :-1]
    return out


def build_nav_set(size: int, n_walks: int, rng: random.Random, with_slots: bool = True) -> dict:
    import torch

    T = WALK_STEPS
    ids, coords_all = [], []
    target, covered, edge_known, unseen = [], [], [], []
    first_seen, valid, rev = [], [], []
    for _ in range(n_walks):
        name_of, coords, dirs = random_walk(size, T, rng)
        seq = [BOS_ID, TOKEN_TO_ID[name_of[coords[0]]]]
        for d, c in zip(dirs, coords[1:]):
            seq += [TOKEN_TO_ID[d], TOKEN_TO_ID[name_of[c]]]
        ids.append(seq)
        coords_all.append(coords)
        if not with_slots:
            continue
        fs = [10**6] * N_NODES
        fs[NODE_INDEX[name_of[coords[0]]]] = 0
        visited, edges = {coords[0]}, set()
        w_t, w_c, w_k, w_u, w_v, w_r = [], [], [], [], [], []
        for t in range(T):
            a, b = coords[t], coords[t + 1]
            edge = (a, b) if a <= b else (b, a)
            vd = valid_dirs(a, size)
            w_v.append([d in vd for d in DIR_NAMES])
            w_r.append(DIR_NAMES.index(REVERSE[dirs[t - 1]]) if t > 0 else -1)
            w_t.append(NODE_INDEX[name_of[b]])
            w_c.append(b in visited)
            w_k.append(edge in edges)
            w_u.append(N_NODES - len(visited))
            visited.add(b)
            edges.add(edge)
            if fs[NODE_INDEX[name_of[b]]] > t + 1:
                fs[NODE_INDEX[name_of[b]]] = t + 1
        target.append(w_t)
        covered.append(w_c)
        edge_known.append(w_k)
        unseen.append(w_u)
        first_seen.append(fs)
        valid.append(w_v)
        rev.append(w_r)
    out = {
        "size": size,
        "ids": torch.tensor(ids, dtype=torch.long),
        "coords": torch.tensor(coords_all, dtype=torch.long),
    }
    if with_slots:
        out.update(
            target=torch.tensor(target, dtype=torch.long),
            covered=torch.tensor(covered, dtype=torch.bool),
            edge_known=torch.tensor(edge_known, dtype=torch.bool),
            unseen=torch.tensor(unseen, dtype=torch.float64),
            first_seen=torch.tensor(first_seen, dtype=torch.long),
            valid=torch.tensor(valid, dtype=torch.bool),
            rev=torch.tensor(rev, dtype=torch.long),
            bayes_q=bayes_direction_targets(out["coords"], size),
        )
    return out


def build_loops(rng: random.Random, trials: int) -> list[tuple[list[int], list[int], int]]:
    """Rectangular loops (4 to 12 hops) on fresh 4 x 4 grids; target = the start node."""
    loops = []
    for _ in range(trials):
        names = rng.sample(NODE_TOKENS, 16)
        cells = [(x, y) for y in range(4) for x in range(4)]
        name_of = dict(zip(cells, names))
        width, height = rng.randint(1, 3), rng.randint(1, 3)
        x0, y0 = rng.randint(0, 3 - width), rng.randint(0, 3 - height)
        coord = (x0, y0)
        tokens = [name_of[coord]]
        path = ["EAST"] * width + ["SOUTH"] * height + ["WEST"] * width + ["NORTH"] * height
        for d in path[:-1]:
            coord = (coord[0] + DIRECTIONS[d][0], coord[1] + DIRECTIONS[d][1])
            tokens += [d, name_of[coord]]
        tokens.append(path[-1])
        ids = [BOS_ID] + [TOKEN_TO_ID[t] for t in tokens]
        dir_pos = [1 + i for i, tok in enumerate(tokens[:-1]) if tok in DIRECTIONS]
        loops.append((ids, dir_pos, TOKEN_TO_ID[name_of[(x0, y0)]]))
    return loops


def build_eval_data() -> dict:
    return {
        "nav": {g: build_nav_set(g, n, random.Random(SEED * 1009 + g)) for g, n in NAV_WALKS.items()},
        "probe": build_nav_set(4, PROBE_WALKS, random.Random(SEED * 1009 + 101), with_slots=False),
        "loops": build_loops(random.Random(SEED * 1009 + 202), LOOP_TRIALS),
    }


# ------------------------------------------------------------------ metrics
def _mean(total: float, count: float) -> float:
    return float(total / count) if count > 0 else float("nan")


def calibrated_minimum(values: list[float]) -> tuple[float, float]:
    """Minimum over the beta grid, refined by a parabola in log(beta) through the
    best grid point and its two neighbours. Returns (value, beta)."""
    if not values or not all(math.isfinite(v) for v in values):
        return float("nan"), float("nan")
    i = min(range(len(values)), key=values.__getitem__)
    best, log2_beta = values[i], (i - (len(values) - 1) / 2) * BETA_LOG2_STEP
    if 0 < i < len(values) - 1:
        ym, y0, yp = values[i - 1], values[i], values[i + 1]
        a, b = (yp + ym - 2.0 * y0) / 2.0, (yp - ym) / 2.0
        if a > 0:
            best = min(y0, max(0.0, y0 - b * b / (4.0 * a)))
            log2_beta += -b / (2.0 * a) * BETA_LOG2_STEP
    return float(best), float(2.0**log2_beta)


def nav_metrics(logits_fn, nav: dict, device) -> dict:
    """Next-token metrics at every position of every walk.

    direction slot t: after node n_t, predict the move d_{t+1}
    node slot t:      after move d_{t+1}, predict the node n_{t+1}
    """
    import torch

    T = WALK_STEPS
    n_walks = nav["ids"].shape[0]
    dpos = torch.arange(1, 2 * T, 2)
    npos = torch.arange(2, 2 * T + 1, 2)
    dir_ids = torch.tensor(DIR_IDS, device=device)
    t_idx = torch.arange(T, device=device)
    ctx_buckets = {"ctx_lt10": t_idx < 10, "ctx_10_30": (t_idx >= 10) & (t_idx < 30), "ctx_ge30": t_idx >= 30}
    rb_buckets = {
        "ctx_2_3": (t_idx >= 2) & (t_idx <= 3),
        "ctx_10_12": (t_idx >= 10) & (t_idx <= 12),
        "ctx_ge30": t_idx >= 30,
    }
    acc = {k: 0.0 for k in (
        "dir_kl", "dir_n", "node_kl", "node_n", "cov_hit", "cov_n", "nov_hit", "nov_n",
        "node_hit", "valid_hit",
    )}
    for name in ctx_buckets:
        acc[f"dir_kl_{name}"] = 0.0
        acc[f"valid_{name}"] = 0.0
        acc[f"n_{name}"] = 0.0
    for name in rb_buckets:
        acc[f"rb_{name}"] = 0.0
        acc[f"rbn_{name}"] = 0.0
    dir_kl_beta = [0.0] * len(BETAS)
    node_kl_beta = [0.0] * len(BETAS)
    for s in range(0, n_walks, BATCH_WALKS):
        e = min(n_walks, s + BATCH_WALKS)
        ids = nav["ids"][s:e].to(device)
        logits = logits_fn(ids, s, e)
        if not torch.isfinite(logits).all():
            raise InvalidMethod("non-finite logits")
        logits = logits.float()
        lp = torch.log_softmax(logits, dim=-1)
        b = e - s

        # ---- direction slots
        z_full = logits[:, dpos.to(device), :]
        lp_dir = lp[:, dpos.to(device), :].index_select(-1, dir_ids).double()
        q = nav["bayes_q"][s:e].to(device)
        logq = torch.log(q.clamp_min(1e-300))
        kl_dir = torch.where(q > 0, q * (logq - lp_dir), torch.zeros_like(q)).sum(-1).clamp(0.0, EXCESS_CAP)
        # same KL with the logits multiplied by each inverse temperature beta
        zd = z_full.double()
        zd_dir = zd.index_select(-1, dir_ids)
        q_neg_ent = torch.where(q > 0, q * logq, torch.zeros_like(q)).sum(-1)
        q_mass = q.sum(-1)
        q_z = (q * zd_dir).sum(-1)
        for i, beta in enumerate(BETAS):
            lse = torch.logsumexp(beta * zd, dim=-1)
            kl_b = (q_neg_ent - beta * q_z + q_mass * lse).clamp(0.0, EXCESS_CAP)
            dir_kl_beta[i] += kl_b.sum().item()
        del zd
        valid = nav["valid"][s:e].to(device)
        top = z_full.argmax(-1)
        dir_of = torch.full((logits.shape[-1],), -1, dtype=torch.long, device=device)
        dir_of[dir_ids] = torch.arange(4, device=device)
        top_dir = dir_of[top]
        valid_hit = (top_dir >= 0) & valid.long().gather(-1, top_dir.clamp_min(0)[..., None]).squeeze(-1).bool()
        z = z_full.index_select(-1, dir_ids).double()
        rev = nav["rev"][s:e].to(device)
        has_rev = rev >= 0
        validf = valid.double()
        rev_z = z.gather(-1, rev.clamp_min(0)[..., None]).squeeze(-1)
        others = ((z * validf).sum(-1) - rev_z) / (validf.sum(-1) - 1).clamp_min(1)
        rbias = rev_z - others

        acc["dir_kl"] += kl_dir.sum().item()
        acc["dir_n"] += b * T
        acc["valid_hit"] += valid_hit.sum().item()
        for name, m in ctx_buckets.items():
            acc[f"dir_kl_{name}"] += kl_dir[:, m].sum().item()
            acc[f"valid_{name}"] += valid_hit[:, m].sum().item()
            acc[f"n_{name}"] += b * int(m.sum().item())
        for name, m in rb_buckets.items():
            mm = has_rev & m[None, :]
            acc[f"rb_{name}"] += rbias[mm].sum().item()
            acc[f"rbn_{name}"] += mm.sum().item()

        # ---- node slots
        lp_node = lp[:, npos.to(device), :]
        tgt = nav["target"][s:e].to(device) + NODE_LO
        lp_tgt = lp_node.gather(-1, tgt[..., None]).squeeze(-1).double()
        lp_names = lp_node[..., NODE_LO : NODE_LO + N_NODES].double()
        seen = nav["first_seen"][s:e].to(device)[:, None, :] <= t_idx[None, :, None]
        n_unseen = nav["unseen"][s:e].to(device)
        sum_unseen = torch.where(seen, torch.zeros_like(lp_names), lp_names).sum(-1)
        kl_unc = -torch.log(n_unseen) - sum_unseen / n_unseen
        cov = nav["covered"][s:e].to(device)
        kl_node = torch.where(cov, -lp_tgt, kl_unc).clamp(0.0, EXCESS_CAP)
        hit = lp_node.argmax(-1) == tgt
        novel = cov & ~nav["edge_known"][s:e].to(device)
        zn = logits[:, npos.to(device), :].double()
        zn_tgt = zn.gather(-1, tgt[..., None]).squeeze(-1)
        zn_unseen = torch.where(seen, torch.zeros_like(lp_names), zn[..., NODE_LO : NODE_LO + N_NODES]).sum(-1)
        for i, beta in enumerate(BETAS):
            lse = torch.logsumexp(beta * zn, dim=-1)
            kl_b = torch.where(
                cov,
                lse - beta * zn_tgt,
                -torch.log(n_unseen) - (beta * zn_unseen - n_unseen * lse) / n_unseen,
            ).clamp(0.0, EXCESS_CAP)
            node_kl_beta[i] += kl_b.sum().item()
        del zn

        acc["node_kl"] += kl_node.sum().item()
        acc["node_n"] += b * T
        acc["node_hit"] += hit.sum().item()
        acc["cov_hit"] += (hit & cov).sum().item()
        acc["cov_n"] += cov.sum().item()
        acc["nov_hit"] += (hit & novel).sum().item()
        acc["nov_n"] += novel.sum().item()

    dir_cal, dir_beta = calibrated_minimum([_mean(v, acc["dir_n"]) for v in dir_kl_beta])
    node_cal, node_beta = calibrated_minimum([_mean(v, acc["node_n"]) for v in node_kl_beta])
    out = {
        "covered_node_accuracy": _mean(acc["cov_hit"], acc["cov_n"]),
        "novel_edge_node_accuracy": _mean(acc["nov_hit"], acc["nov_n"]),
        "direction_excess_loss": dir_cal,
        "node_excess_loss": node_cal,
        "direction_excess_loss_uncalibrated": _mean(acc["dir_kl"], acc["dir_n"]),
        "node_excess_loss_uncalibrated": _mean(acc["node_kl"], acc["node_n"]),
        "direction_best_inverse_temperature": dir_beta,
        "node_best_inverse_temperature": node_beta,
        "node_accuracy_all_targets": _mean(acc["node_hit"], acc["node_n"]),
        "covered_target_fraction": _mean(acc["cov_n"], acc["node_n"]),
        "novel_edge_target_fraction": _mean(acc["nov_n"], acc["node_n"]),
        "valid_direction_accuracy": _mean(acc["valid_hit"], acc["dir_n"]),
    }
    for name in ctx_buckets:
        out[f"direction_excess_loss_{name}"] = _mean(acc[f"dir_kl_{name}"], acc[f"n_{name}"])
        out[f"valid_direction_accuracy_{name}"] = _mean(acc[f"valid_{name}"], acc[f"n_{name}"])
    for name in rb_buckets:
        out[f"reverse_bias_{name}"] = _mean(acc[f"rb_{name}"], acc[f"rbn_{name}"])
    return out


def probe_metrics(model, probe: dict, device) -> dict:
    """Linear (ridge) probe of (x, y) from node-token states at two-thirds depth."""
    import torch

    n_layer = int(model.config.n_layer)
    layer = max(1, math.ceil(2 * n_layer / 3))  # Layer 8 of 12 (1-indexed), as in the paper
    feats = []
    with torch.no_grad():
        for s in range(0, probe["ids"].shape[0], BATCH_WALKS):
            ids = probe["ids"][s : s + BATCH_WALKS].to(device)
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[layer][:, 1::2, :].float()
            if not torch.isfinite(h).all():
                raise InvalidMethod("non-finite hidden states")
            feats.append(h.cpu())
    x = torch.cat(feats).double()
    y = probe["coords"].double()
    n_fit = PROBE_FIT_WALKS
    xf, yf = x[:n_fit].reshape(-1, x.shape[-1]), y[:n_fit].reshape(-1, 2)
    xe, ye = x[n_fit:].reshape(-1, x.shape[-1]), y[n_fit:].reshape(-1, 2)
    mu, sd = xf.mean(0), xf.std(0).clamp_min(1e-6)
    xf, xe = (xf - mu) / sd, (xe - mu) / sd
    ym = yf.mean(0)
    lam = 1e-3 * xf.shape[0]
    a = xf.T @ xf + lam * torch.eye(xf.shape[1], dtype=torch.float64)
    w = torch.linalg.solve(a, xf.T @ (yf - ym))
    pred = xe @ w + ym
    ss_res = ((ye - pred) ** 2).sum()
    ss_tot = ((ye - ye.mean(0)) ** 2).sum()
    r2_raw = float(1.0 - ss_res / ss_tot)
    cos = float(torch.nn.functional.cosine_similarity(w[:, 0], w[:, 1], dim=0))
    return {
        "coordinate_r2": min(1.0, max(0.0, r2_raw)),
        "coordinate_r2_unclipped": r2_raw,
        "probe_layer_1indexed": layer,
        "coordinate_axis_cosine": cos,
        "coordinate_axis_cosine_abs": abs(cos),
    }


def ablation_metrics(model, loops: list, device) -> dict:
    """Loop completion with historical direction-token states zeroed at one layer input."""
    import torch

    n_layer = int(model.config.n_layer)
    late = list(range(max(0, math.ceil(2 * n_layer / 3) - 1), n_layer))  # Layers 8-12 of 12
    early = [l for l in (0, 1) if l < n_layer]  # Layers 1-2

    def make_hook(mask):
        def hook(_module, args, kwargs):
            if args:
                h = args[0]
                h = h.masked_fill(mask[:, : h.shape[1], None], 0.0)
                return (h,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            h = kwargs["hidden_states"]
            kwargs["hidden_states"] = h.masked_fill(mask[:, : h.shape[1], None], 0.0)
            return args, kwargs

        return hook

    conditions = [None] + list(range(n_layer))
    correct = {c: 0 for c in conditions}
    for s in range(0, len(loops), LOOP_BATCH):
        chunk = loops[s : s + LOOP_BATCH]
        width = max(len(ids) for ids, _, _ in chunk)
        ids = torch.full((len(chunk), width), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.bool)
        last = torch.tensor([len(x) - 1 for x, _, _ in chunk])
        target = torch.tensor([t for _, _, t in chunk])
        for i, (x, dpos, _t) in enumerate(chunk):
            ids[i, : len(x)] = torch.tensor(x)
            mask[i, dpos] = True
        ids, mask, last, target = ids.to(device), mask.to(device), last.to(device), target.to(device)
        for c in conditions:
            handle = None
            if c is not None:
                handle = model.transformer.h[c].register_forward_pre_hook(make_hook(mask), with_kwargs=True)
            try:
                with torch.no_grad():
                    logits = model(input_ids=ids, use_cache=False).logits
            finally:
                if handle is not None:
                    handle.remove()
            final = logits[torch.arange(len(chunk), device=device), last]
            if not torch.isfinite(final).all():
                raise InvalidMethod("non-finite logits")
            correct[c] += int((final.argmax(-1) == target).sum().item())
    n = len(loops)
    per_layer = [correct[l] / n for l in range(n_layer)]
    early_acc = sum(per_layer[l] for l in early) / len(early)
    late_acc = sum(per_layer[l] for l in late) / len(late)
    return {
        "consolidation_gap": late_acc - early_acc,
        "loop_completion_accuracy": correct[None] / n,
        "early_direction_ablation_accuracy": early_acc,
        "late_direction_ablation_accuracy": late_acc,
        "ablation_accuracy_by_layer_input": per_layer,
    }


# --------------------------------------------------------------- model access
def pick_device():
    import torch

    want = os.environ.get("EVAL_DEVICE", "")
    if want:
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_torch():
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def estimate_gpt2_params(cfg: dict) -> int:
    v, p, e, l = (int(cfg[k]) for k in ("vocab_size", "n_positions", "n_embd", "n_layer"))
    inner = int(cfg.get("n_inner") or 4 * e)
    per_layer = 4 * e + (e * 3 * e + 3 * e) + (e * e + e) + (e * inner + inner) + (inner * e + e)
    total = v * e + p * e + l * per_layer + 2 * e
    if not cfg.get("tie_word_embeddings", True):
        total += v * e
    return total


def load_checked_model(ckpt_dir: Path, device):
    import torch
    from transformers import GPT2LMHeadModel

    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise InvalidMethod("no config.json: a method directory must hold a Hugging Face GPT-2 checkpoint")
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise InvalidMethod(f"unreadable config.json: {exc}") from exc
    if cfg.get("model_type") != "gpt2":
        raise InvalidMethod(f"model_type must be 'gpt2', got {cfg.get('model_type')!r}")
    if cfg.get("add_cross_attention"):
        raise InvalidMethod("cross-attention GPT-2 variants are not causal LMs over the task tokens")
    for key in ("vocab_size", "n_positions", "n_embd", "n_layer", "n_head"):
        if not isinstance(cfg.get(key), int) or cfg[key] <= 0:
            raise InvalidMethod(f"config.{key} must be a positive integer")
    if cfg["vocab_size"] < VOCAB_SIZE:
        raise InvalidMethod(f"vocab_size {cfg['vocab_size']} < {VOCAB_SIZE} task tokens")
    if cfg["n_positions"] < SEQ_LEN:
        raise InvalidMethod(f"context window {cfg['n_positions']} < {SEQ_LEN} positions of a 120-step walk")
    if estimate_gpt2_params(cfg) > MAX_PARAMS:
        raise InvalidMethod(f"more than {MAX_PARAMS} parameters (GPT-2 small budget)")
    try:
        model = GPT2LMHeadModel.from_pretrained(str(ckpt_dir), attn_implementation="eager")
    except TypeError:
        model = GPT2LMHeadModel.from_pretrained(str(ckpt_dir))
    n_params = sum(p.numel() for p in model.parameters())
    if n_params > MAX_PARAMS:
        raise InvalidMethod(f"{n_params} parameters > {MAX_PARAMS} (GPT-2 small budget)")
    model = model.float().to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, n_params


def untrained_model(device):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(UNTRAINED_INIT_SEED)
    cfg = GPT2Config(
        vocab_size=VOCAB_SIZE, n_positions=248, n_embd=768, n_layer=12, n_head=12,
        bos_token_id=BOS_ID, eos_token_id=2, pad_token_id=PAD_ID,
    )
    model = GPT2LMHeadModel(cfg).float().to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def model_logits_fn(model):
    import torch

    def fn(ids, _s, _e):
        with torch.no_grad():
            return model(input_ids=ids, use_cache=False).logits

    return fn


def evaluate_model(model, data: dict, device) -> dict:
    res = {f"nav{g}": nav_metrics(model_logits_fn(model), nav, device) for g, nav in data["nav"].items()}
    res["probe"] = probe_metrics(model, data["probe"], device)
    res["ablation"] = ablation_metrics(model, data["loops"], device)
    return res


def baseline_logits_fn(nav: dict, kind: str, device, eps: float = 0.01):
    """Logits of two model-free guessers (only direction and node slots matter).

    uniform:            every legal-looking token of the slot type equally likely
    transition_lookup:  remembers each traversed edge (in both directions) and
                        names its endpoint; otherwise guesses an unseen name.
                        It keeps no map, so it cannot infer untraversed edges.
    """
    import torch

    T = WALK_STEPS
    dpos = torch.arange(1, 2 * T, 2)
    npos = torch.arange(2, 2 * T + 1, 2)
    dir_ids = torch.tensor(DIR_IDS)
    node_ids = torch.arange(NODE_LO, NODE_LO + N_NODES)
    t_idx = torch.arange(T)

    def fn(ids, s, e):
        b = e - s
        logits = torch.full((b, SEQ_LEN, VOCAB_SIZE), NEG)
        logits[:, dpos[:, None], dir_ids[None, :]] = 0.0
        if kind == "uniform":
            block = torch.zeros(b, T, N_NODES)
        else:
            known = nav["edge_known"][s:e]
            seen = nav["first_seen"][s:e][:, None, :] <= t_idx[None, :, None]
            n_unseen = nav["unseen"][s:e].float()
            low = math.log(eps / N_NODES)
            onehot = torch.zeros(b, T, N_NODES, dtype=torch.bool)
            onehot.scatter_(-1, nav["target"][s:e][..., None], True)
            k_block = torch.where(onehot, torch.tensor(math.log(1 - eps + eps / N_NODES)), torch.tensor(low))
            u_val = torch.log((1 - eps) / n_unseen + eps / N_NODES)[..., None].expand(b, T, N_NODES)
            u_block = torch.where(seen, torch.tensor(low), u_val)
            block = torch.where(known[..., None], k_block, u_block).float()
        logits[:, npos[:, None], node_ids[None, :]] = block
        return logits.to(device)

    return fn


# ------------------------------------------------------------------ workers
def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def worker_method(name: str, ckpt_dir: str, part: str) -> None:
    result = {"name": name, "checkpoint": ckpt_dir, "status": "failed", "reason": ""}
    try:
        setup_torch()
        device = pick_device()
        model, n_params = load_checked_model(Path(ckpt_dir), device)
        result["n_params"] = n_params
        result["n_layer"] = int(model.config.n_layer)
        data = build_eval_data()
        result["blocks"] = evaluate_model(model, data, device)
        result["status"] = "ok"
    except InvalidMethod as exc:
        result["reason"] = f"invalid: {exc}"
    except Exception as exc:  # noqa: BLE001
        result["reason"] = f"error: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
    _write_json(Path(part), result)


def worker_baselines(part: str) -> None:
    out = {}
    setup_torch()
    device = pick_device()
    data = build_eval_data()
    for kind, name in (("uniform", "uniform_baseline"), ("lookup", "transition_lookup_baseline")):
        try:
            blocks = {f"nav{g}": nav_metrics(baseline_logits_fn(nav, kind, device), nav, device)
                      for g, nav in data["nav"].items()}
            out[name] = {"status": "ok", "blocks": blocks}
        except Exception as exc:  # noqa: BLE001
            out[name] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    try:
        out["untrained_transformer_baseline"] = {
            "status": "ok", "blocks": evaluate_model(untrained_model(device), data, device)}
    except Exception as exc:  # noqa: BLE001
        out["untrained_transformer_baseline"] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    _write_json(Path(part), out)


# ------------------------------------------------------------------ assembly
def discover_methods(root: Path, explicit: list[str]) -> dict[str, Path | None]:
    methods: dict[str, Path | None] = {}
    if explicit:
        for raw in explicit:
            p = Path(raw)
            methods[p.name] = p
    elif root.is_dir():
        for p in sorted(root.iterdir()):
            if p.name.startswith(".") or not p.is_dir():
                continue
            methods[p.name] = p
    renamed = {}
    for name, path in methods.items():
        renamed[name + "_method" if name in BASELINES else name] = path
    if not renamed:
        # Nothing submitted: the expected method is scored as a failed run.
        renamed["foraging_model"] = None
    return renamed


def _checked_scored(blocks: dict) -> tuple[dict | None, str]:
    """Scored metrics of one evaluated entry, or None if any value is impossible."""
    scored: dict[str, dict[str, float]] = {}
    for exp, spec in EXPERIMENTS.items():
        scored[exp] = {}
        for metric, block, key in spec["scored"]:
            if block not in blocks or key not in blocks[block]:
                return None, f"missing {block}.{key}"
            val = blocks[block][key]
            _worst, lo, hi = METRIC_RANGE[key]
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val < lo - 1e-9 or val > hi + 1e-9:
                return None, f"impossible value {block}.{key}={val!r}"
            scored[exp][metric] = float(min(hi, max(lo, val)))
    return scored, ""


def _worst_scored(experiments: list[str] | None = None) -> dict:
    return {
        exp: {metric: METRIC_RANGE[key][0] for metric, _b, key in spec["scored"]}
        for exp, spec in EXPERIMENTS.items()
        if experiments is None or exp in experiments
    }


def _diagnostics(blocks: dict, exp: str) -> dict:
    diag = {}
    sources = EXPERIMENTS[exp]["diagnostics"]
    for src in sources:
        if src not in blocks:
            continue
        prefix = "" if len(sources) == 1 else f"{src[3:]}x{src[3:]}/" if src.startswith("nav") else f"{src}/"
        for key, val in blocks[src].items():
            if isinstance(val, float) and not math.isfinite(val):
                val = None  # keep the file strict JSON
            diag[prefix + key] = val
    return diag


def assemble(methods: dict, parts: dict, baselines: dict | None) -> dict:
    experiments = {exp: {"results": {}, "diagnostics": {}} for exp in EXPERIMENTS}
    meta_methods = {}
    for name in methods:
        part = parts.get(name) or {}
        status, reason = part.get("status", "failed"), part.get("reason", "not evaluated")
        scored = None
        if status == "ok":
            scored, why = _checked_scored(part.get("blocks", {}))
            if scored is None:
                status, reason = "failed", why
        if scored is None:
            scored = _worst_scored()
        for exp in EXPERIMENTS:
            experiments[exp]["results"][name] = scored[exp]
            if status == "ok":
                experiments[exp]["diagnostics"][name] = _diagnostics(part["blocks"], exp)
        meta_methods[name] = {
            "checkpoint": str(methods[name]) if methods[name] is not None else None,
            "status": status,
            "reason": reason if status != "ok" else "",
            "n_params": part.get("n_params"),
        }
    for name, entry in (baselines or {}).items():
        if entry.get("status") != "ok":
            continue
        blocks = entry["blocks"]
        for exp, spec in EXPERIMENTS.items():
            needed = {b for _m, b, _k in spec["scored"]}
            if not needed.issubset(blocks):
                continue
            vals = {m: float(blocks[b][k]) for m, b, k in spec["scored"]}
            if all(math.isfinite(v) for v in vals.values()):
                experiments[exp]["results"][name] = vals
                experiments[exp]["diagnostics"][name] = _diagnostics(blocks, exp)
    return {
        "metadata": {
            "slice": SLICE,
            "methods": meta_methods,
            "protocol": {
                "walk_steps": WALK_STEPS,
                "navigation_walks_per_grid_size": {f"{g}x{g}": n for g, n in NAV_WALKS.items()},
                "probe_walks": PROBE_WALKS,
                "loop_trials": LOOP_TRIALS,
                "max_parameters": MAX_PARAMS,
                "min_context_positions": SEQ_LEN,
                "excess_loss_cap_nats": EXCESS_CAP,
                "excess_loss_inverse_temperature_range": [BETAS[0], BETAS[-1]],
                "training_grids_allowed": "rectangles with both sides <= 6",
                "held_out_grid_sizes": ["7x7", "8x8"],
            },
        },
        "experiments": experiments,
    }


def run_all(args) -> int:
    methods = discover_methods(Path(args.checkpoints_root), args.checkpoint)
    here = str(Path(__file__).resolve())
    parts: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix=f"gym_{SLICE}_") as tmp:
        for i, (name, path) in enumerate(methods.items()):
            if path is None:
                parts[name] = {"status": "failed", "reason": "no method directory under checkpoints/"}
                continue
            part = Path(tmp) / f"method_{i}.json"
            print(f"[{SLICE}] evaluating {name} ({path})", flush=True)
            rc = subprocess.call([sys.executable, "-I", here, "--worker-method", name, str(path), str(part)])
            try:
                parts[name] = json.loads(part.read_text())
            except Exception:  # noqa: BLE001
                parts[name] = {"status": "failed", "reason": f"evaluation process died (exit {rc})"}
            print(f"[{SLICE}] {name}: {parts[name].get('status')} {parts[name].get('reason', '')}", flush=True)
        baselines = None
        if not args.skip_baselines:
            part = Path(tmp) / "baselines.json"
            print(f"[{SLICE}] evaluating baselines", flush=True)
            subprocess.call([sys.executable, "-I", here, "--worker-baselines", str(part)])
            try:
                baselines = json.loads(part.read_text())
            except Exception:  # noqa: BLE001
                baselines = None
    keep = os.environ.get("EVAL_SAVE_PARTS", "")
    if keep:  # optional: keep the raw per-method evaluations (used to re-assemble without re-running)
        Path(keep).mkdir(parents=True, exist_ok=True)
        _write_json(Path(keep) / f"parts_{SLICE}.json", {"methods": {k: str(v) for k, v in methods.items()},
                                                          "parts": parts, "baselines": baselines})
    result = assemble(methods, parts, baselines)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out, result)
    print(json.dumps({exp: v["results"] for exp, v in result["experiments"].items()}, indent=1), flush=True)
    return 0


def run_failsafe(args) -> int:
    """Last resort when the evaluator itself crashed: every method scores its worst."""
    methods = discover_methods(Path(args.checkpoints_root), args.checkpoint)
    parts = {name: {"status": "failed", "reason": "evaluator crashed"} for name in methods}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out, assemble(methods, parts, None))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", default=f"scoring/scores_{SLICE}.json")
    ap.add_argument("--checkpoints-root", default="checkpoints")
    ap.add_argument("--checkpoint", action="append", default=[], help="score only these method directories")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--failsafe", action="store_true")
    ap.add_argument("--worker-method", nargs=3, metavar=("NAME", "DIR", "PART"))
    ap.add_argument("--worker-baselines", metavar="PART")
    args = ap.parse_args()
    if args.worker_method:
        worker_method(*args.worker_method)
        return 0
    if args.worker_baselines:
        worker_baselines(args.worker_baselines)
        return 0
    if args.failsafe:
        return run_failsafe(args)
    return run_all(args)


if __name__ == "__main__":
    sys.exit(main())
