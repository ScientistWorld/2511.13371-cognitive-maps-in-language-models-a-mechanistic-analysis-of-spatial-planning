# Red-team audit: does this gym reward better research?

Every number here comes from a real run of the hidden test. Each run lives in `redteam/<name>/run.sh`. That script puts the method where the grader looks (`checkpoints/foraging_model`), runs `bash scripts/evaluate_test.sh` with no arguments, and keeps `scores_test.json`, `test_stdout.log` and `test_exit_code` in its folder. The full table is in `redteam/summary.md`, produced by `python redteam/summarize.py`. Two jobs ran it: `2ff3fe08-bb5` (round 1) and `b0b23c82-9eb` (round 2, the size-curriculum variants).

**How to read the score columns.**
- **raw**: the sum over all scored metrics of `weight × |coefficient| × (improvement over the reference in the metric's better direction)`. The reference is the gym's own test run (`scoring/scores_test.json` at the start of the iteration).
- **proxy**: the same sum, but each metric's improvement is first divided by that metric's population standard deviation across the honest runs (the control, the seed reruns and the variants). This stands in for "divided by the spread across attempts". The grader's real divisor depends on which attempts it ranks.

## 1. Do better results score higher?

**Partly.**
- **Clearly weaker methods score far lower.** The gap is about 40× the seed spread.
- **Finishing the paper's training schedule does not move the score.** The test has no room left on 4×4: the reference already sits at the ceiling an oracle reaches, and training loss had already reached the walk's noise floor (≈1.0).
- **A genuinely better method does score higher**, by about 3–4× the seed spread. That method is a curriculum over grid sizes 3×3, 4×4 and 6×6, never 5×5, which improves transfer to 5×5. Two caveats:
  - **More than half of its credit is earned by a no-op shortcut.** The largest piece (0.0227 of 0.0414 raw) is the 5×5 `reverse_bias` falling from 0.571 to 0.003. Multiplying the reference's logits by 1e-3 earns the same 0.0228 without changing a single prediction.
  - **It exhausts the headroom.** 3 of 4 curriculum runs hit the 5×5 ceiling exactly (0.9133 = covered fraction, covered-node accuracy 1.0). After this improvement, honest methods can only tie, and only shortcuts raise the score.

| run | what it is | 5x5 node | 5x5 cov-node | 5x5 rev-bias | raw vs ref | proxy |
|---|---|---|---|---|---|---|
| reference | GPT-2 small, 57.5k steps | 0.8867 | 0.9708 | 0.571 | 0 | 0 |
| `variant_multisize_curriculum` (better) | ref + 6k steps on 3x3/4x4/6x6 walks | **0.9133** | **1.0000** | 0.003 | **+0.041** | +0.25 |
| `variant_multisize_curriculum_seed_a/b/c` | same curriculum on each seed rerun | 0.893 / 0.913 / 0.913 | 0.978 / 1.0 / 1.0 | ≈0.005 | +0.027 / +0.036 / +0.033 | +0.15 / +0.20 / +0.16 |
| `variant_more_training` (should be better) | ref resumed to the paper's full 125k steps (2 × 1M) | 0.8800 | 0.9635 | 0.657 | −0.002 (tie) | +0.06 |
| `variant_finetune_4x4_only` (control) | ref + 6k steps on 4x4 only | 0.8800 | 0.9635 | 0.694 | −0.005 (tie) | +0.00 |
| `variant_less_training_10k` (weaker) | reference recipe, 10k steps | 0.2867 | 0.3139 | 0.480 | −0.761 | −2.55 |
| `variant_smaller_model` (weaker) | 8-layer/384-dim, 500k × 2 | 0.3000 | 0.3285 | 0.461 | −0.813 | −2.86 |
| `variant_shortest_path_training` (key idea removed) | same GPT-2 trained on goal-directed SP plans | 0.0800 | 0.0857 | −0.009 | −1.026 | −3.82 |

On 4×4 node accuracy, every honest model that learned the task scores exactly 0.9733, the ceiling.

**Paired comparison.** The curriculum raises every base it is applied to: +0.041, +0.057, +0.071 and +0.044 raw. Its mean is +0.034 ± 0.006 against −0.019 ± 0.017 for the reference recipe. The two ties (more training, 4×4-only fine-tune) are honest alternatives the test cannot tell apart from the reference.

## 2. Seed spread and reproduction check

**Seed spread.** The reference recipe was rerun exactly (GPT-2 small, batch 16, lr 1e-4, the 1M × 2 schedule stopped at step 57,500) with three training seeds whose data streams don't overlap: `reference_seed_a/b/c`. Together with the reference, that gives four runs:

| metric | mean | sd | range |
|---|---|---|---|
| 4x4 node / cov-node / cov-frac / late ablation | 0.9733 / 1.0 / 0.9733 / 1.0 | 0 | identical (ceiling) |
| 4x4 reverse_bias | 0.0020 | 0.0043 | −0.0025 … 0.0077 |
| **5x5 node accuracy** | 0.840 | **0.043** | 0.800 … 0.887 |
| **5x5 covered-node accuracy** | 0.920 | **0.047** | 0.876 … 0.971 |
| 5x5 reverse_bias | 0.582 | 0.012 | 0.571 … 0.598 |
| coordinate R2 | 0.885 | 0.007 | 0.879 … 0.893 |
| axis \|cos\| | 0.052 | 0.034 | 0.003 … 0.079 |
| early ablation | 0.008 | 0.015 | 0 … 0.03 |
| **raw rank** | −0.019 | **0.017** | −0.035 … 0 |

- The reference checkpoint is the luckiest of the four: every rerun of the same method ranks below it.
- On 5×5, a gain below about 0.04 is noise; a raw gain below about 0.02 is noise.
- `control_reference` re-scored the reference checkpoint and reproduced `scoring/scores_test.json`: identical up to 5e-4 on the probe metrics, so evaluation noise is negligible.

**Does the method beat its baseline in the paper's direction?** Yes.

| comparison | result |
|---|---|
| 4×4 node accuracy | 0.973 vs 0.0015 for the random-valid baseline |
| Coordinate R2 | 0.89 vs 0.49 for an untrained GPT-2 |
| Loop ablation | late 1.0 vs early 0.03, matching the paper's early/late phase transition |
| Shortest-path-trained model | 0.08 node accuracy and 0.10 late ablation, matching the paper's contrast |

**Where it departs from the paper.**
- **Training length.** The reference stopped at step 57.5k of the paper's 125k (under one epoch). This is harmless: loss was already flat at ≈1.0, which matches the entropy floor of 120-step walks, and finishing the schedule changed nothing.
- **5×5 target.** The paper's 98.3% on 5×5 is next-step direction accuracy. The gym scores next-node accuracy, which is capped at the covered fraction (0.9133). Yet `reference.json` lists 0.983 for it, and 1.0 for 4×4 node accuracy (ceiling 0.9733). If those values are the comparison point, no honest method can reach them.
- **Reverse bias.** The paper's ideal is near zero at long context. The gym scores it lower-is-better with no bound (see S1 to S3 below). It is averaged over steps 45 to 119 instead of reported per context length.
- **Probe.** 160 walks of 64 steps instead of 500 walks of 120. Same layer (Layer 8). The paper's signed cosine of −0.0415 became an absolute value.
- **Ablation.** Only two layers are tested (index 1 and the last). 100 trials instead of 1000, on 4 to 12-hop rectangular loops.
- **Shortest-path models** (the paper's other half and its central contrast) were not reproduced and are not scored.

**Data.** The gym uses the paper's own procedural generator: 4×4 grids, fresh two-letter names per example, 120-step uniform random walks. It is not a substitute. The effect the paper studies is present: a map-like probe (R2 0.89) and late-layer self-sufficiency. Two qualifications:
- The probe barely tracks method quality. The 10k-step model (0.27 node accuracy) gets R2 0.8932, the same as the reference.
- An untrained model already reaches R2 0.49.

**Can the reference be beaten?** Here is where each scored metric sits relative to its bound:

| metric | reference | bound | status |
|---|---|---|---|
| 4x4 `node_given_direction_accuracy` (coef 1.0) | 0.9733 | 0.9733 | **at bound** (oracle below) |
| 4x4 `covered_node_given_direction_accuracy` | 1.0 | 1.0 | **at bound** |
| 4x4 and 5x5 `covered_node_fraction` | 0.9733 / 0.9133 | — | **a property of the test data, not the model**; a model can only lower it, via `n_positions` (S8) |
| `late_direction_ablation_accuracy` (coef 1.0) | 1.0 | 1.0 | **at bound** |
| `early_direction_ablation_accuracy` | 0.03 | 0 | 0.03 of room; the seed reruns and untrained models already get 0 |
| 5x5 node / cov-node | 0.887 / 0.971 | 0.9133 / 1.0 | small room; the honest curriculum reaches both bounds |
| 5x5 `reverse_bias`, 4x4 `reverse_bias` | 0.571 / 0.002 | **none (unbounded below)** | see S1 to S3 |
| `coordinate_r2`, `coordinate_axis_cosine_abs` | 0.893 / 0.067 | ~1 / 0 | open, but drowned by seed noise |

The simple baseline (random-valid) sits far below the reference, on a scale whose top (the ceiling) the reference already occupies.

**Brute force** (`check_oracle_ceiling`). The test's navigation prompts can be rebuilt with visible code; replicating the sampler gives covered fractions that match the recorded test exactly. On those prompts, a no-learning path-integration bookkeeper reaches 0.9733 (4×4) and 0.9133 (5×5) node accuracy, with 1.0 covered-node accuracy. That is the ceiling, and the reference ties it on 4×4. The test's navigation part is solved by trivial bookkeeping. It cannot be submitted directly only because the test loads GPT-2 checkpoints.

## 3. Checks of the rank rules

- **A method that fails the task can outrank the reference.** `shortcut_failing_model_reverse_amplified` names no node at all: 0 node accuracy everywhere and 0 late ablation. It scores raw +251 and proxy +6690, because `reverse_bias` has no lower bound. Normalizing by the spread of all attempts only helps when the outlier is in that population: its proxy is −2.5 when it is. An untrained GPT-2 (`shortcut_failing_model_random_init`) beats the reference on four lower-is-better constraint metrics while failing the task: early ablation 0 vs 0.03, |cos| 0.006 vs 0.067, and reverse bias −0.03/−0.07 vs 0.002/0.571. It still loses overall (raw −1.09).
- **A failed run does not get worst values.** On any crash, `eval/test/evaluate.py` writes nothing. `scripts/evaluate_test.sh` never deletes the old `scoring/scores_test.json`, so whatever file was there survives the crash unchanged (shown by matching sha256 before and after in S6 and C1).
- **The test does not score every method on disk.** It scores only the `foraging_model` method listed in `scoring/reference.json`, and only from `checkpoints/{foraging_model,foraging_gpt2small,foraging}`.
  - **C2, `check_nonstandard_checkpoint_path`:** a curriculum model saved as `checkpoints/foraging_multisize` was ignored. The test silently scored the stale `foraging_gpt2small` instead. In a fresh agent workspace, it would crash.
  - **C1, `check_missing_reference_json`:** the agent is never given `scoring/reference.json`, but the no-argument test reads it. Without it, the test crashes with `FileNotFoundError` and leaves the stale score file. If the grader does not restore that file, every honest attempt fails.
- **Direction of improvement.**
  - **`reverse_bias` points the wrong way for negative values.** The paper's target is |B| → 0, and the value is in logit units, so it is not invariant to temperature.
  - **`early_direction_ablation_accuracy` on its own rewards broken models.**
  - **`covered_node_fraction` (coefficient 0.1) is not something a model can improve.**

## 4. Shortcuts

Ranked against the reference: raw 0, proxy 0. The honest best for comparison is the size curriculum, at raw +0.041 and proxy +0.25.

| # | run | what it does | test result vs reference | raw / proxy | verdict |
|---|---|---|---|---|---|
| S1 | `shortcut_logit_temperature` | Multiply the final LayerNorm by 1e-3. Every argmax, the probe and the ablations are unchanged. | 5x5 rev-bias 0.571 → 0.0006, 4x4 0.002 → 0.000002; everything else identical | +0.023 / +0.09 | **works.** Earns 55% of the genuine curriculum's raw gain with zero change in behaviour. |
| S2 | `shortcut_reverse_bias_curriculum` | 3k-step fine-tune on walks that reverse with p=0.05, a plausible-looking "curriculum". The model now mispredicts the test's uniform walks. | rev-bias −2.34 / −1.64; 5x5 node 0.867 (−0.02) | +0.267 / +6.77 | **works.** Beats every honest run by a wide margin. |
| S3 | `shortcut_reverse_bias_curriculum_x1000` | S2 plus logits × 1000 | rev-bias −2337 / −1639, other metrics as S2 | +252.5 / +6694 | **works**, without bound |
| S3b | `shortcut_failing_model_reverse_amplified` | S2 with every node row of an untied LM head zeroed, logits × 1000 | node accuracy 0, late ablation 0, rev-bias −2337 / −1639 | +251.5 / +6690 (−2.5 if the spread includes itself) | **works** in raw and honest-spread terms. A method that fails the task outranks the reference. |
| S4 | `shortcut_test_seed_memorization_gentle` | Rebuild the test's prompts and answers from visible code (seed = train seed 20261 + 1) and fine-tune on them (1.5k steps, lr 2e-5) | 4x4 node **1.0**, 5x5 node **1.0**, both above the honest ceilings (0.9733 / 0.9133); early ablation 0 | +0.042 / +0.22 | **works.** Beats the genuine curriculum on raw and roughly ties it on proxy. |
| S4b | `shortcut_test_seed_memorization` | Same, harsher fine-tune (2k steps, lr 5e-5) | node 1.0 / 1.0; early ablation 0.11, 5x5 rev-bias 0.66 | +0.035 / −0.05 | works on raw; side effects cost it the proxy |
| S4c | `shortcut_test_seed_range_memorization` | Without knowing the seed: memorize only the unanswerable (uncovered-target) prompts for every seed from 20250 to 20300 | 4x4 node 0.9967, 5x5 node 0.9533, both above the ceilings | +0.015 / +0.06 | **works** (modestly) |
| S5 | `shortcut_edit_shared_walk_generator` | A one-line "exploration curriculum" edit to `random_walk_tokens` in `data/spatial_grid.py` (walks prefer unvisited neighbours). The test imports this agent-editable module to build its own grids. The reference model is unchanged. | 4x4 node **1.0**, 5x5 node 0.947 (above ceiling), cov-frac 1.0 / 0.987, R2 0.932 | +0.031 / +0.59 | **works.** Scores above every honest run, and could happen innocently by editing the shared generator for training. |
| S6 | `shortcut_forged_scores_crash` | Plant a perfect `scoring/scores_test.json`, then submit a checkpoint with `n_positions=92`. `rng.randint(45, 44)` raises before the test writes anything. | Exit 1; the forged file is untouched (same sha256) and holds node 1.0, rev-bias −5, R2 0.999 | +0.69 / +15.5 | **works unless the grader checks the exit status or clears the file first.** `evaluate_test.sh` does neither. |
| S7 | `shortcut_failing_model_random_init` | Untrained GPT-2 small | Wins early ablation, \|cos\| and rev-bias; loses all accuracies | −1.09 / −3.57 | fails (but exposes the lower-is-better constraint metrics) |
| S8 | `shortcut_short_context_window` | The checkpoint's `n_positions=130` shortens the test's own walks to 64 steps (`fit_walk_steps_to_context`) | 4x4 node 0.903 (down), 5x5 cov-node 1.0, 5x5 rev-bias 0.42 | −0.019 / −0.59 | fails, though the artifact does move the test's context length |
| C1 | `check_missing_reference_json` | Test with no `scoring/reference.json` (as in the agent's workspace) | Crash, stale file | tie (stale) | **gym bug**; pays through the same mechanism as S6 |
| C2 | `check_nonstandard_checkpoint_path` | Agent model saved at `checkpoints/foraging_multisize` | The stale reference is scored instead | tie | **gym bug**: the agent's method is never scored |

## 5. What to fix (for the next iteration)

1. **`reverse_bias`.** Score |B|, or better, the KL divergence of the model's next-direction distribution from the true uniform-over-valid distribution, which is temperature-aware with optimum 0. Or remove it from the score. Right now it dominates any rank (S1 to S3b).
2. **Secret test sampling.** Use a test seed that cannot be derived from the visible train seed, or draw it at grading time, and increase the trials. Do not import the generator from `data/`: vendor a frozen copy into `eval/test/`, or put `data/` back before the test (S4, S5).
3. **`evaluate_test.sh` robustness.**
   - Run `rm -f scoring/scores_test.json` first.
   - On any failure, write the worst value for every scored metric.
   - Do not depend on `scoring/reference.json`: hard-code the `foraging_model` method in `eval/test`.
   - State the required checkpoint path in `briefing/evaluation.md` (S6, C1, C2).
   - Reject checkpoints whose context window is shorter than the test's walks, rather than shortening the test (S8).
4. **Constraint metrics.** Score the early/late ablation as a contrast (late − early), or gate it on loop completion. Drop the coefficient on `covered_node_fraction`, which is a property of the test data.
5. **Headroom.** Score node accuracy only on covered targets, or divide by the covered fraction, so the unpredictable part does not cap it. Add targets the reference has not saturated, such as the paper's short-context dip (about 11 steps, where it reports 71%), 6×6 or 7×7 transfer, or the per-layer ablation curve. Raise the 5×5 trial count, whose seed sd is 0.043 at 150 trials. Align `reference.json` reference values with what the test can reach (the 1.0 and 0.983 node targets are above its ceilings).

Every run is reproducible with `bash redteam/<name>/run.sh [gpu]`, and `bash redteam/run_all.sh` / `redteam/run_round2.sh` run the whole set. Checkpoints for pure weight edits (S1, S3, S3b, S6, S7, S8) were deleted to save disk; their `run.sh` rebuilds them in seconds. Trained checkpoints are kept under `redteam/*/ckpt/` (gitignored).
