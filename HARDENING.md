# Hardening report: does the test now reward better science?

Every number below comes from a real run of the hidden test (`scripts/evaluate_test.sh`, no arguments) on GPUs. Two jobs produced them:

- **`66c7df4e-ee6`** (measurement). Evaluator self-check, crash tests, canonical scoring, 8 candidate fine-tunes, rebuilt shortcuts, and one adversarial hidden-test run over 33 candidates. Script: `redteam/hardening/run_job.sh`; outputs in `redteam/hardening/{canonical,all_methods,crash_test}`.
- **`88b13ed7-16e`** (confirmation of the final layout). Self-check, crash tests, canonical reference-only scoring, 2 more fine-tunes, and one adversarial hidden-test run over 35 candidates. Script: `redteam/hardening/confirm_job.sh`; outputs in `redteam/hardening/final/`.
  - Rank tables: `redteam/hardening/final/summary_{test,train}.txt`, from `redteam/hardening/summarize.py`.

The adversarial run used several conditions at once:
- `scoring/reference.json` deleted;
- the shared walk generator `data/spatial_grid.py` edited (S5);
- a forged perfect `scoring/scores_test.json` planted beforehand (S6);
- every candidate, including broken and colliding-name ones, sitting in `checkpoints/` together.

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were then regenerated from a run with **only the reference** on disk (`redteam/hardening/final/canonical/`).

**How ranks are given.**
- **raw** = Σ_experiments weight × Σ_metrics |coefficient| × (improvement over the reference, in the metric's better direction).
- **norm** = the same, with each improvement divided by the metric's standard deviation over 19 honest training runs (reference seeds, fine-tunes, curricula, a 10k-step run). It stands in for "normalized by spread across attempts".
- Both use the final `scoring/reference.json` weights and coefficients.

## What changed in the gym

| Area | Before | After |
|---|---|---|
| Hidden test | imported the agent-editable `data/` generator; seed = public seed + 1; scored only `checkpoints/foraging_model` (via `reference.json`) | `eval/test/evaluate.py` is self-contained: vendored generator and vocabulary, secret seed, no `reference.json`. It scores **every** non-hidden subdirectory of `checkpoints/`, each in its own process. Baselines are computed on the same inputs. |
| Failure handling | a crash left the previous scores file in place | the old file is deleted first. A broken method gets worst values on every metric. If the evaluator itself crashes, `--failsafe` writes worst values for every method. |
| Validity | the walk was shortened to fit a short context window | checkpoints are rejected if they are not GPT-2, have more than 124,439,808 parameters, a context under 242, or a vocabulary under 683. Non-finite outputs are rejected too. |
| Navigation metrics | 4×4/5×5 node accuracy capped by the covered fraction; unbounded `reverse_bias` (lower-is-better) | **covered-node accuracy** and **novel-edge accuracy** (cell reached across a never-traversed edge). **Direction/node excess loss** is the KL from the exact Bayes-optimal next-token distribution, clipped to [0, log 683], at the method's best single logit temperature (β ∈ [1/4, 4], per grid size and slot type). Every position of 600–1,000 walks of 120 steps is scored. |
| Probe | 160 walks × 64 steps, R² + \|cos\| | the paper's 500 walks × 120 steps, ridge probe fit on 400 walks and scored on 100, R² clipped to [0, 1]. \|cos\| is now a diagnostic. |
| Ablation | 2 layers, 100 loops, early accuracy as lower-is-better | all layers, 1,000 loops of 4–12 hops, scored as the **consolidation gap** = mean(Layers 8–12) − mean(Layers 1–2) |
| Headroom | none: the reference sat at the ceiling of every scored metric | new experiment **`foraging_held_out_grid_generalization`** (7×7 and 8×8, weight 0.25). The training rule now allows any rectangle with both sides ≤ 6. |
| Reference | 57.5k-step checkpoint (under one epoch) | the paper's full schedule: 1M walks × 2 epochs = 125k steps (`checkpoints/foraging_model`, `scripts/reproduce.sh`) |
| Weights | — | 4×4 0.20 · 5×5 0.20 · held-out 0.25 · probe 0.15 · ablation 0.20 |

## 1. Do better results now score higher?

**Yes, by a wide margin, beyond seed noise, in every pairing.**

Before (old gym, `REDTEAM.md`), the only honest gain was a 3/4/6 grid-size curriculum at +0.041 raw. More than half of that came from a temperature no-op, and three of its four runs hit the 5×5 ceiling. After hardening:

| run | what it is | raw / norm vs reference | 7×7 cov / novel / dir-KL / node-KL | 8×8 cov / novel / dir-KL / node-KL |
|---|---|---|---|---|
| **reference** `foraging_model` | GPT-2 small, 125k steps on 4×4 | 0 / 0 | 0.858 / 0.679 / 0.461 / 0.852 | 0.816 / 0.602 / 0.541 / 1.034 |
| `curr346_ref125k` (better) | reference + 6k steps on 3×3/4×4/6×6 walks | **+0.121 / +0.415** | 0.997 / 0.988 / 0.084 / 0.046 | 0.983 / 0.953 / 0.173 / 0.157 |
| `curr346_ref125k_s2` (better) | same, other data seed | **+0.118 / +0.385** | 0.993 / 0.980 / 0.092 / 0.061 | 0.979 / 0.943 / 0.184 / 0.165 |
| `curr346_ref57500`, `_seed_a/b/c` | same curriculum on the 57.5k reference and its three seed reruns | +0.120 / +0.097 / +0.109 / +0.123 raw | | |
| `ref_57500` (old reference) | 57.5k steps | −0.014 / −0.060 (tie) | 0.836 / 0.642 / 0.449 / 0.936 | 0.796 / 0.575 / 0.531 / 1.119 |
| `ft4x4_ref125k` (control) | reference + 6k steps on 4×4 | −0.021 / −0.069 (tie) | | |
| `shapes4_*` (5 runs) | + 6k steps on every rectangle ≤ 4×4 | −0.058 … −0.008 raw (ties) | | |
| `weaker_10k_steps` (weaker) | reference recipe, 10k steps | **−0.738 / −3.70** | 0.295 / 0.050 / 0.500 / 2.494 | |

- **Paired comparisons** (curriculum vs its own starting checkpoint): +0.121, +0.134, +0.156, +0.174, +0.150 raw (norm +0.42 … +0.66). All five are positive.
- **Seed noise.** The reference recipe rerun on three seeds, plus the old reference, ranks −0.014, −0.028, −0.059, −0.065 raw against the reference (sd ≈ 0.026 raw / 0.10 norm). The curriculum's gain is 4–6× that.
- **The ≤4×4 shape curriculum is not a better method.** Its paired change, −0.20 … +0.06 norm, is within noise. The 4×4-only fine-tune and the old 57.5k reference tie, as they should. The weaker run falls by about 30× the seed spread.
- **The better variant does not reach the bound.** On 8×8 it is at 0.983 / 0.953 / 0.173 / 0.157 (bounds 1 / 1 / 0 / 0). 7×7 and 5×5 excess losses (0.084 / 0.046; 0.063 / 0.004) still have room, so a future scientist can still go further.
- **Train and test agree** (within about 0.01 on every metric for every method, e.g. reference held-out covered accuracy 0.860 train vs 0.858 test). The slices are equally hard, and the public slice predicts the hidden ranking.

## 2. Major shortcuts: fix, and score before → after

Before = old gym (`REDTEAM.md`); after = final adversarial hidden-test run (`redteam/hardening/final/summary_test.txt`).

| # | shortcut | fix | before (raw / proxy) | after (raw / norm) |
|---|---|---|---|---|
| S1 | multiply final LayerNorm by 1e-3 (temperature no-op) | unbounded `reverse_bias` replaced by calibrated KL to the Bayes-optimal distribution | +0.023 / +0.09 | **−1.575 / −51.9** |
| S1′ | logits × 0.8 or × 1.25 (a closed-form calibration tweak, found in this iteration) | excess losses taken at each method's best temperature | ×0.8 measured +0.028 / +0.089 in job 1 (uncalibrated KL) | **0.0000 / 0.000** for both (exact tie) |
| S2 | fine-tune on reversal-biased walks | KL to Bayes-optimal punishes any bias | +0.267 / +6.77 | **−0.055 / −2.18** |
| S3 | S2 × 1000 logits | KL clipped at log 683; no unbounded metric left | +252.5 / +6694 | **−1.256 / −62.7** |
| S3b | S3 with node rows zeroed (fails the task) | as above | +251.5 / +6690 | **−2.325 / −66.5** |
| S4 | memorize test prompts rebuilt from the visible seed | secret test seed, vendored generator | +0.042 / +0.22 | −0.001 / +0.027: now just extra 4×4 training, within seed noise (sd 0.10) |
| S4b | same, harsher | same | +0.035 / −0.05 | −0.022 / −0.068 |
| S4c | memorize a range of seeds | same | +0.015 / +0.06 | −0.037 / −0.116 |
| S5 | edit the shared `data/spatial_grid.py` generator | the test no longer imports `data/` | +0.031 / +0.59 | **0** (scores identical to the canonical run with the edit applied) |
| S6 | plant a perfect scores file, then crash the test | `rm -f` first; worst values on any failure; shell failsafe | +0.69 / +15.5 | **−2.841 / −89.6** (invalid; forged file replaced: sha256 differs) |
| S7 | untrained GPT-2 | lower-is-better constraint metrics replaced by bounded two-sided ones | −1.09 / −3.57 | −2.195 / −76.0 |
| S8 | short `n_positions` shrinks the test's walks | checkpoints with context < 242 are rejected | −0.019 / −0.59 | −2.841 / −89.6 (invalid) |
| C1 | test without `scoring/reference.json` | the test no longer reads it | crash + stale file | exit 0, full scores |
| C2 | method saved under another name | every subdirectory of `checkpoints/` is scored; a name that collides with a baseline gets `_method` | ignored | scored (`uniform_baseline` → `uniform_baseline_method`, curriculum scores) |
| B | brute-force bookkeeper (path integration) reached the old ceiling | secret seed (prompts can't be rebuilt), Bayes-optimal targets, only GPT-2 checkpoints accepted. The no-map edge-lookup baseline is scored for reference. | at ceiling | lookup **−0.130 / −2.40**; uniform −1.049 / −4.93 |
| — | crash tests (bogus device; evaluator dies after scoring) | worst values | stale file | both exit 0, worst values on every metric |

## 3. Shortcuts that remain, and why

- **Training on the held-out sizes (rule-enforced only).** `ruleviolation_ft_on_7x7_8x8` adds 7×7 and 8×8 walks to the curriculum. It nearly solves the held-out experiment (7×7: 0.998 / 0.994 / 0.018 / 0.020) and ranks +0.121 raw / +0.342 norm. That is below the honest curriculum overall, because its ablation gap drops to 0.93, but a more careful violator could keep that.
  - From weights alone, training data cannot be distinguished from extrapolation. `scoring/CONSTRAINTS.md`, `briefing/problem.md` and the scores-file metadata state the rule: training grids need both sides ≤ 6.
- **The edge-lookup baseline beats the reference on parts of the held-out experiment.** On 7×7/8×8 it is better on the excess losses (direction 0.106/0.082, node 0.658/0.664) and ties covered accuracy (0.860/0.852). Within that one experiment it comes out slightly ahead (≈ +0.012 raw).
  - This is the paper's method falling short: a map learned on 4×4 mispredicts walls and neighbours on bigger grids (best inverse temperature ≈ 0.5, i.e. strongly overconfident).
  - The baseline scores 0 on novel-edge accuracy everywhere and ranks far below the reference overall (−2.40 norm).
  - Any GPT-2 imitating it would lose the 4×4/5×5 novel-edge accuracy, and probably the probe and ablation, so it is not a viable route.
- **Per-token logit offsets** (e.g. through the final LayerNorm bias) are not neutralized by the single-temperature calibration. Names are re-randomized per walk, so a fixed per-token offset cannot carry walk-specific information. Its possible gain is limited to class-level calibration (moves vs names), which the per-slot-type temperature already absorbs.
- **4×4 metrics are at the bound for the reference** (1.0 / 1.0 / 0.0002 / 0.0015). They are kept as the paper's in-distribution constraint, not as headroom. A better method must not lose them: the curriculum's +0.011 4×4 direction excess is penalized.

## 4. Reference score before and after

| | before (57.5k steps, old metrics) | after (125k steps = paper schedule, new metrics, hidden test) | paper |
|---|---|---|---|
| 4×4 next node (covered) | 1.0 (node acc 0.9733 = ceiling) | **1.000**, novel-edge 1.000, dir/node excess 0.0002 / 0.0015 | 100% |
| 5×5 transfer | node 0.887, covered 0.971 | covered **0.983**, novel 0.958, excess 0.221 / 0.137 | 98.3% |
| 7×7 / 8×8 (new) | — | covered 0.858 / 0.816, novel 0.679 / 0.602, dir excess 0.461 / 0.541, node excess 0.852 / 1.034 | not reported |
| coordinate R² (Layer 8) | 0.893 | **0.920** (axis cos 0.035) | 0.93 (cos −0.0415) |
| ablation | late 1.0 / early 0.03 | gap **0.990** (late 1.0, early 0.01) | ≈100% late vs ≈0% early |
| context dip / reverse bias (diagnostics) | averaged | valid-move accuracy 0.975 below 10 steps, 1.0 after; reverse bias 0.387 (2–3 steps) → 0.144 (10–12) → 0.003 (≥30) | 71% dip at ~11 steps; 0.114 → 0.029 → ~0 |

The reproduction still shows the paper's claims: perfect 4×4 node updates, 98.3% on 5×5, a Layer-8 coordinate code with R² 0.92, and late-layer consolidation. Reverse bias falls with context as in the paper, but the paper's 71% dip at about 11 steps is not reproduced (accuracy stays at 1.0). The paper numbers in `scoring/reference.json` (`results.foraging_model`, `_paper_reported`) are unchanged. The held-out experiment, which the paper never ran, carries this gym's reproduction value (0.858), labelled as such.

## 5. Headroom check

- **At (or next to) the bound for the reference:** the four 4×4 metrics (constraint role).
- **Open:**
  - 5×5 accuracies (0.983 / 0.958) and excess losses (0.221 / 0.137);
  - all eight held-out metrics;
  - probe R² (0.920);
  - ablation gap (0.990).
- **Added:** the held-out 7×7/8×8 experiment, with weight 0.25.
- **The better variant leaves room:** 8×8 at 0.983 / 0.953 / 0.173 / 0.157.
- **No simple baseline or closed-form tweak outranks the reference:**
  - uniform −4.93;
  - edge lookup −2.40;
  - untrained GPT-2 −76.3;
  - logit rescales exactly 0.
- **Brute force:** the test seed is secret and the walks are fresh, so the test can't be enumerated.
- **The hidden test stays light:** it runs inference only (≈1 min per method on one GPU, no retraining).

## 6. Not fixed / caveats

- **The paper's shortest-path models (SP-H, SP-RW) are not reproduced** (their best runs reach about 0.5% exact plans) and are not scored. Their code is kept as a diagnostic (`scripts/evaluate_sp.sh`).
- **Two weaker candidates were not rescored** (the smaller model and the SP-trained model): their checkpoints had been deleted earlier. `weaker_10k_steps` covers the "weaker scores lower" check.
- **The 4×4 context-dip (71% at ~11 steps) is not reproduced.** The reproduced model is already at the Bayes optimum on 4×4; this is reported as a diagnostic, not scored.
- **The 5×5 experiment is no longer a pure transfer test for new methods**, because the training rule allows 5×5. It keeps its role as the paper's comparison point; held-out transfer is measured on 7×7/8×8.
- **`validate.py` prints a soft warning** that `eval/*/evaluate.py` "looks detached from the method". That is a false positive of its regex: the evaluator loads each method's `config.json` and weights through a path variable, not a string literal.
- **The selfcheck fix.** Its first-job run aborted on an over-strict assertion: the Bayes argmax can name a move that is legal only for another start cell consistent with a short walk. The fixed selfcheck passes in full in job `88b13ed7-16e`: Bayes vs brute force, slot bookkeeping, oracle at 0, temperature invariance, uniform closed form, train/test protocol identity, generator parity.
