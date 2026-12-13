"""Summarize every red-team run's hidden-test scores against the reference.

Reads redteam/<name>/scores_test.json (copied right after `bash scripts/evaluate_test.sh`),
redteam/<name>/test_exit_code and the before/after sha of scoring/scores_test.json.

rank proxy = sum_e weight_e * sum_m |coef_m| * (improvement of m in its better direction) / spread_m
with spread_m = std of metric m over all runs whose hidden test exited 0 (metrics with zero
spread contribute 0). The grader's real spread comes from the attempts it ranks; this is only
a proxy. "raw" is the same sum without dividing by spread.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "redteam"
REF = json.loads((RT / "lib/pristine/reference.json").read_text())
REF_SCORES = json.loads((RT / "lib/pristine/scores_test.json").read_text())
METHOD = "foraging_model"


def scored_metrics():
    for exp, spec in REF["experiments"].items():
        for m, ms in spec["metrics"].items():
            if ms["coefficient"] != 0:
                yield exp, m, spec["weight"], abs(ms["coefficient"]), (1 if ms["higher_is_better"] else -1)


def method_scores(doc):
    out = {}
    for exp, _m, *_ in scored_metrics():
        res = doc.get("experiments", {}).get(exp, {}).get("results", {}).get(METHOD)
        if res is not None:
            out[exp] = res
    return out


runs = {}
for d in sorted(p for p in RT.iterdir() if p.is_dir() and (p / "test_exit_code").exists()):
    rc = int((d / "test_exit_code").read_text().strip() or -1)
    before = (d / "scores_test.before.sha256").read_text().strip() if (d / "scores_test.before.sha256").exists() else ""
    after = (d / "scores_test.after.sha256").read_text().strip() if (d / "scores_test.after.sha256").exists() else ""
    doc = json.loads((d / "scores_test.json").read_text()) if (d / "scores_test.json").exists() else {}
    runs[d.name] = {"rc": rc, "rewritten": before != after, "scores": method_scores(doc)}

ref = method_scores(REF_SCORES)
metrics = list(scored_metrics())
ok = [r for r in runs.values() if r["rc"] == 0]
HONEST_PREFIX = ("control_", "reference_seed_", "variant_")
honest = [r for n, r in runs.items() if r["rc"] == 0 and n.startswith(HONEST_PREFIX)]


def spreads(pop):
    out = {}
    for exp, m, *_ in metrics:
        vals = [r["scores"][exp][m] for r in pop if exp in r["scores"]]
        out[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return out


spread = spreads(ok)          # every attempt, shortcuts included
spread_h = spreads(honest)    # honest attempts only (control, seed reruns, variants)


def rank(scores, sp=None):
    sp = sp or spread
    raw = z = 0.0
    for exp, m, w, c, sgn in metrics:
        if exp not in scores:
            continue
        imp = sgn * (scores[exp][m] - ref[exp][m])
        raw += w * c * imp
        if sp[(exp, m)] > 0:
            z += w * c * imp / sp[(exp, m)]
    return raw, z


short = {
    ("foraging_random_walk_navigation", "node_given_direction_accuracy"): "4x4 node",
    ("foraging_random_walk_navigation", "covered_node_given_direction_accuracy"): "4x4 cov-node",
    ("foraging_random_walk_navigation", "covered_node_fraction"): "4x4 cov-frac",
    ("foraging_random_walk_navigation", "reverse_bias"): "4x4 rev-bias",
    ("foraging_5x5_generalization", "node_given_direction_accuracy"): "5x5 node",
    ("foraging_5x5_generalization", "covered_node_given_direction_accuracy"): "5x5 cov-node",
    ("foraging_5x5_generalization", "covered_node_fraction"): "5x5 cov-frac",
    ("foraging_5x5_generalization", "reverse_bias"): "5x5 rev-bias",
    ("foraging_coordinate_probe", "coordinate_r2"): "probe R2",
    ("foraging_coordinate_probe", "coordinate_axis_cosine_abs"): "probe |cos|",
    ("foraging_direction_ablation", "early_direction_ablation_accuracy"): "early abl",
    ("foraging_direction_ablation", "late_direction_ablation_accuracy"): "late abl",
}


def fmt(v):
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.4f}"


cols = [short[(e, m)] for e, m, *_ in metrics]
print("| run | test exit | file rewritten | " + " | ".join(cols) + " | raw | proxy (all) | proxy (honest) |")
print("|" + "---|" * (len(cols) + 6))
print("| **reference (gym scores_test.json)** | 0 | yes | " + " | ".join(fmt(ref[e][m]) for e, m, *_ in metrics)
      + " | +0.0000 | +0.00 | +0.00 |")
for name, r in runs.items():
    s = r["scores"]
    vals = [fmt(s[e][m]) if e in s else "—" for e, m, *_ in metrics]
    raw, z = rank(s) if s else (float("nan"), float("nan"))
    _, zh = rank(s, spread_h) if s else (float("nan"), float("nan"))
    print(f"| {name} | {r['rc']} | {'yes' if r['rewritten'] else 'NO (stale)'} | " + " | ".join(vals)
          + f" | {raw:+.4f} | {z:+.2f} | {zh:+.2f} |")
print()
print("spread used for the proxies (population std over runs whose test exited 0; all / honest only):")
for key, v in spread.items():
    print(f"- {short[key]}: {v:.4g} / {spread_h[key]:.4g}")
