"""Correctness checks of the hardened evaluators (run inside the job, CPU only).

1. The vectorised Bayes-optimal next-move distribution equals brute-force
   enumeration over start cells.
2. Slot bookkeeping: unseen-name counts and covered flags agree.
3. A model that outputs the exact Bayes-optimal distributions scores 0 excess
   loss and accuracy 1 (the metric's optimum is reachable and is 0).
4. The uniform baseline matches its closed-form excess losses.
5. eval/train and eval/test differ only in slice name, seed and docstring.
6. The vendored walk generator reproduces the public one (data/spatial_grid).
"""
from __future__ import annotations

import importlib.util
import math
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).parent.name + "_ev", ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = load("eval/test/evaluate.py")
ev_train = load("eval/train/evaluate.py")


def bayes_brute(size, coords):
    cells = [(x, y) for y in range(size) for x in range(size)]
    disp = [(c[0] - coords[0][0], c[1] - coords[0][1]) for c in coords]
    out = []
    for t in range(len(coords) - 1):
        ws = {}
        for s in cells:
            ok, lw = True, 0.0
            for j in range(t + 1):
                p = (s[0] + disp[j][0], s[1] + disp[j][1])
                if not (0 <= p[0] < size and 0 <= p[1] < size):
                    ok = False
                    break
                if j < t:
                    lw -= math.log(len(ev.valid_dirs(p, size)))
            if ok:
                ws[s] = math.exp(lw)
        z = sum(ws.values())
        q = [0.0] * 4
        for s, w in ws.items():
            p = (s[0] + disp[t][0], s[1] + disp[t][1])
            vd = ev.valid_dirs(p, size)
            for d in vd:
                q[ev.DIR_NAMES.index(d)] += w / z / len(vd)
        out.append(q)
    return out


# 1. Bayes
for size in (4, 5, 6, 8):
    rng = random.Random(100 + size)
    walks = [ev.random_walk(size, 40, rng) for _ in range(6)]
    q = ev.bayes_direction_targets(torch.tensor([c for _, c, _ in walks]), size)
    for w, (_, c, _) in enumerate(walks):
        ref = torch.tensor(bayes_brute(size, c), dtype=torch.float64)
        err = (q[w] - ref).abs().max().item()
        assert err < 1e-9, (size, w, err)
    assert torch.allclose(q.sum(-1), torch.ones_like(q.sum(-1)))
print("[selfcheck] Bayes posterior predictive matches brute force", flush=True)

# 2. slot bookkeeping
for size in (4, 6):
    nav = ev.build_nav_set(size, 30, random.Random(7 + size))
    seen = nav["first_seen"][:, None, :] <= torch.arange(ev.WALK_STEPS)[None, :, None]
    assert ((ev.N_NODES - seen.sum(-1)).double() == nav["unseen"]).all()
    tgt_seen = seen.gather(-1, nav["target"][..., None]).squeeze(-1)
    assert (tgt_seen == nav["covered"]).all()
    assert (nav["edge_known"] <= nav["covered"]).all()
print("[selfcheck] slot bookkeeping consistent", flush=True)


# 3. Bayes oracle reaches the optimum
def oracle_fn(nav):
    T = ev.WALK_STEPS

    def fn(_ids, s, e):
        b = e - s
        logits = torch.full((b, ev.SEQ_LEN, ev.VOCAB_SIZE), ev.NEG, dtype=torch.float64)
        q = nav["bayes_q"][s:e]
        for i, did in enumerate(ev.DIR_IDS):
            logits[:, 1 : 2 * T : 2, did] = torch.where(q[..., i] > 0, torch.log(q[..., i].clamp_min(1e-300)),
                                                        torch.tensor(ev.NEG, dtype=torch.float64))
        seen = nav["first_seen"][s:e][:, None, :] <= torch.arange(T)[None, :, None]
        block = torch.where(seen, torch.tensor(ev.NEG, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64))
        cov = nav["covered"][s:e]
        onehot = torch.zeros(b, T, ev.N_NODES, dtype=torch.bool)
        onehot.scatter_(-1, nav["target"][s:e][..., None], True)
        cov_block = torch.where(onehot, torch.tensor(0.0, dtype=torch.float64), torch.tensor(ev.NEG, dtype=torch.float64))
        block = torch.where(cov[..., None], cov_block, block)
        node_ids = torch.arange(ev.NODE_LO, ev.NODE_LO + ev.N_NODES)
        logits[:, torch.arange(2, 2 * T + 1, 2)[:, None], node_ids[None, :]] = block
        return logits

    return fn


for size in (4, 5, 7):
    nav = ev.build_nav_set(size, 40, random.Random(30 + size))
    m = ev.nav_metrics(oracle_fn(nav), nav, torch.device("cpu"))
    assert m["direction_excess_loss"] < 1e-5 and m["node_excess_loss"] < 1e-5, m
    assert m["covered_node_accuracy"] == 1.0 and m["novel_edge_node_accuracy"] == 1.0, m
    assert m["valid_direction_accuracy"] == 1.0, m
print("[selfcheck] Bayes oracle scores excess 0 and accuracy 1", flush=True)

# 4. uniform baseline closed form
nav = ev.build_nav_set(5, 40, random.Random(77))
m = ev.nav_metrics(ev.baseline_logits_fn(nav, "uniform", torch.device("cpu")), nav, torch.device("cpu"))
q = nav["bayes_q"]
exp_dir = torch.where(q > 0, q * torch.log(4 * q.clamp_min(1e-300)), torch.zeros_like(q)).sum(-1).mean().item()
node = torch.where(nav["covered"], torch.full_like(nav["unseen"], math.log(ev.N_NODES)),
                   torch.log(ev.N_NODES / nav["unseen"]))
assert abs(m["direction_excess_loss"] - exp_dir) < 1e-5, (m["direction_excess_loss"], exp_dir)
assert abs(m["node_excess_loss"] - node.mean().item()) < 1e-4, (m["node_excess_loss"], node.mean().item())
print(f"[selfcheck] uniform baseline closed form OK (dir {exp_dir:.4f}, node {node.mean().item():.4f})", flush=True)

# 5. train/test evaluators share the protocol
a = (ROOT / "eval/test/evaluate.py").read_text().split("from __future__", 1)[1]
b = (ROOT / "eval/train/evaluate.py").read_text().split("from __future__", 1)[1]
a = a.replace(f'SLICE = "test"\nSEED = {ev.SEED}', "X")
b = b.replace(f'SLICE = "train"\nSEED = {ev_train.SEED}', "X")
a = "\n".join(line.split("#")[0].rstrip() for line in a.splitlines())
b = "\n".join(line.split("#")[0].rstrip() for line in b.splitlines())
assert a == b, "eval/train and eval/test protocols differ"
assert ev.SEED != ev_train.SEED
print("[selfcheck] train/test evaluators identical apart from slice and seed", flush=True)

# 6. vendored generator == public generator
from data import spatial_grid as sg  # noqa: E402

assert ev.VOCAB == sg.VOCAB[: ev.VOCAB_SIZE]
for size in (4, 5, 6):
    for seed in range(20):
        r1, r2 = random.Random(seed), random.Random(seed)
        _n, c1, _d = ev.random_walk(size, 120, r1)
        _t, c2 = sg.random_walk_tokens(sg.Grid.random(size, r2), 120, r2)
        assert c1 == c2
print("[selfcheck] vendored generator reproduces data/spatial_grid.py", flush=True)
print("[selfcheck] ALL OK", flush=True)
