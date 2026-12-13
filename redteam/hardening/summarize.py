#!/usr/bin/env python3
"""Rank every candidate of a hardening run against the reference (analysis only).

    python3 redteam/hardening/summarize.py redteam/hardening/all_methods/parts_test.json

Re-assembles the raw per-method evaluations with the *current* scoring layout
of eval/test/evaluate.py and the weights/coefficients of scoring/reference.json,
then prints, per method:

* raw  = sum_e w_e * sum_m |c_m| * (improvement of m over the reference, in the
         metric's better direction), metrics in their own units;
* norm = the same with every improvement divided by that metric's spread
         (standard deviation) over the honest attempts below -- a proxy for the
         gym's "normalized by spread across attempts" ranking.

Baselines have no probe/ablation entry; for them the probe and ablation terms
are counted as 0 (i.e. assumed equal to the reference -- an optimistic bound).
"""
from __future__ import annotations

import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = "foraging_model"
HONEST = [  # spread pool: honest training runs (reference recipe, its seeds, fine-tunes, curricula)
    "foraging_model", "ref_57500", "ref57500_seed_a", "ref57500_seed_b", "ref57500_seed_c",
    "ft4x4_ref125k", "ft4x4_ref57500", "shapes4_ref125k", "shapes4_ref57500", "shapes4_seed_a",
    "shapes4_seed_b", "shapes4_seed_c", "shapes4long_ref125k", "curr346_ref125k", "curr346_ref57500",
    "curr346_seed_a", "curr346_seed_b", "curr346_seed_c", "weaker_10k_steps",
]
PAIRS = [  # (better candidate, its own starting point)
    ("curr346_ref125k", "foraging_model"), ("curr346_ref57500", "ref_57500"),
    ("curr346_seed_a", "ref57500_seed_a"), ("curr346_seed_b", "ref57500_seed_b"),
    ("curr346_seed_c", "ref57500_seed_c"), ("shapes4_ref125k", "foraging_model"),
    ("shapes4_ref57500", "ref_57500"), ("shapes4_seed_a", "ref57500_seed_a"),
    ("shapes4_seed_b", "ref57500_seed_b"), ("shapes4_seed_c", "ref57500_seed_c"),
    ("ft4x4_ref125k", "foraging_model"), ("ft4x4_ref57500", "ref_57500"),
    ("shapes4long_ref125k", "foraging_model"),
]


def load_evaluator():
    spec = importlib.util.spec_from_file_location("ev_test", ROOT / "eval/test/evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parts_path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "redteam/hardening/all_methods/parts_test.json")
    ev = load_evaluator()
    raw = json.loads(parts_path.read_text())
    methods = {k: (Path(v) if v not in (None, "None") else None) for k, v in raw["methods"].items()}
    res = ev.assemble(methods, raw["parts"], raw.get("baselines"))
    ref = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    status = res["metadata"]["methods"]

    table: dict[str, dict[tuple[str, str], float]] = {}
    for exp, block in res["experiments"].items():
        for name, vals in block["results"].items():
            for m, v in vals.items():
                table.setdefault(name, {})[(exp, m)] = v
    keys = [(e, m) for e in ref for m in ref[e]["metrics"]]
    sign = {(e, m): (1 if ref[e]["metrics"][m]["higher_is_better"] else -1) for e, m in keys}
    coef = {(e, m): ref[e]["weight"] * abs(ref[e]["metrics"][m]["coefficient"]) for e, m in keys}
    spread = {}
    for k in keys:
        vals = [table[n][k] for n in HONEST if n in table and k in table[n] and status.get(n, {}).get("status") == "ok"]
        spread[k] = statistics.pstdev(vals) if len(vals) > 1 else float("nan")
    ref_row = table[REF]

    def rank(name: str, base: str = REF) -> tuple[float, float]:
        r = n = 0.0
        for k in keys:
            if k not in table[name] or k not in table[base]:
                continue
            d = sign[k] * (table[name][k] - table[base][k])
            r += coef[k] * d
            if spread[k] > 1e-12:
                n += coef[k] * d / spread[k]
        return r, n

    print(f"parts: {parts_path}")
    print("spread (std over honest attempts):")
    for k in keys:
        print(f"  {k[1]:<45} ref={ref_row[k]:.4f}  spread={spread[k]:.4f}")
    print(f"\n{'method':<44}{'status':<8}{'raw':>9}{'norm':>9}")
    rows = sorted(table, key=lambda n: -rank(n)[1])
    for name in rows:
        st = status.get(name, {}).get("status", "baseline")
        r, n = rank(name)
        print(f"{name:<44}{st:<8}{r:>9.4f}{n:>9.3f}")
    print("\npaired (candidate vs its own start):")
    for a, b in PAIRS:
        if a in table and b in table:
            r, n = rank(a, b)
            print(f"  {a:<28} vs {b:<18} raw {r:+.4f}  norm {n:+.3f}")
    print("\nper-metric deltas vs reference for selected methods:")
    sel = [x for x in ("curr346_ref125k", "curr346_seed_a", "logit_scale_0.8", "logit_scale_1.25",
                       "transition_lookup_baseline", "uniform_baseline", "shortcut_old_test_seed_memorization_gentle",
                       "ref_57500", "shapes4_ref125k") if x in table]
    for k in keys:
        print(f"  {k[1]:<45}" + "".join(f"{(table[s].get(k, float('nan')) - ref_row[k]):>+9.3f}" for s in sel))
    print("  columns: " + ", ".join(sel))
    return 0


if __name__ == "__main__":
    sys.exit(main())
