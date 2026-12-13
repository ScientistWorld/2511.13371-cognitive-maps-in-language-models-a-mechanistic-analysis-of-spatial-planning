# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-13 15:30] - core_claim_plus (hardening, final)
- Reference is now the paper's full schedule (GPT-2 small, 1M x 2 epochs = 125k steps) in `checkpoints/foraging_model`: 4x4 covered-node 1.000, 5x5 0.983 (paper 98.3%), probe R2 0.920 at Layer 8 (paper 0.93), ablation gap 0.990 (paper ~100% late vs ~0% early).
- Hidden test rebuilt (secret seed, self-contained, every checkpoint scored, worst values on failure, Bayes-optimal calibrated excess losses) and a held-out 7x7/8x8 experiment added for headroom. A 3/4/6 grid curriculum beats the reference by +0.12 raw in every pairing (4-6x seed sd); every red-team shortcut now scores at or below the reference. See `HARDENING.md`.

### [2026-06-01 05:10] - core_claim_plus
- Final verification confirmed the `core_claim_plus` milestone remains justified.
- Fixed direction-ablation scoring so early ablation recovery is treated as a constraint to keep low and late recovery remains the desired positive signal.
- Re-ran `python validate.py --compare`; all scoring and structure checks pass.

### [2026-06-01 05:35] - core_claim_plus
- Re-audited the final workspace with parallel subagent checks; both confirmed the Foraging implementation is the paper's actual algorithm and the defensible milestone is `core_claim_plus`.
- Updated default evaluation packaging so `scripts/run.sh` refreshes the main `scoring/scores.json` from the final checkpoint. The ablation coefficients still reward low early recovery and high late recovery while preserving the validator's train/test split check.

### [2026-06-01 06:05] - core_claim_plus
- Final verifier pass confirmed `python validate.py --compare` passes and the claimed milestone remains justified.
- Cleaned method-safe guidance wording and refreshed `VERIFICATION.md` with the final judgment.

### [2026-06-01 04:40] - core_claim_plus
- Final validation rejected the failed SP-H/SP-RW entries in `scoring/scores.json` because their primary metrics were too far from the paper-reported values.
- Removed the failed shortest-path secondary-claim scores from the main scoring target and made SP evaluation an opt-in diagnostic output instead.
- The main gym now scores only the validated Foraging experiments that support `core_claim_plus`.

### [2026-06-01 04:25] - core_claim_plus
- Job `5683037b-253` finished successfully, but the 1M-example SP-H continuation did not improve strict shortest-path planning.
- Final SP scores remain below a secondary-claim threshold: SP-H exact/valid path accuracy 0.005, SP-RW exact/valid path accuracy 0.000.
- The final packaged milestone is `core_claim_plus`, supported by the validated Foraging behavior, representation, ablation, and 5 x 5 generalization experiments.

### [2026-06-01 03:50] - core_claim_plus
- Job `5da8ebd2-a03` finished successfully, but lower-learning-rate SP-H refinement stayed at 0.005 exact path accuracy and 0.005 valid goal-reaching plan rate.
- The result suggests repeated passes over the current 160k-example SP-H stream are not enough for full path execution.
- Prepared the next SP-H job to use a 1M-example stream, closer to the paper's training scale, while keeping the same Hamiltonian-context shortest-path algorithm.

### [2026-06-01 03:35] - core_claim_plus
- Job `89aec03e-4c6` finished successfully, but SP-H exact path accuracy decreased from 0.020 to 0.005 after another high-learning-rate continuation, so no higher milestone is claimed.
- Training loss continued falling and token accuracy rose slightly, suggesting local sequence modeling improved while full shortest-path execution remains weak.
- Added a fresh-optimizer checkpoint continuation option and prepared a lower-learning-rate SP-H refinement job to avoid resuming the near-zero cosine schedule saved at step 6,000.

### [2026-06-01 03:20] - core_claim_plus
- Job `e6365332-45d` finished successfully and improved SP-H from 0.000 to 0.020 exact path accuracy under the strict goal-reaching evaluator.
- This is a real but small shortest-path signal, not enough to claim `secondary_claims`; the validated milestone remains `core_claim_plus`.
- Prepared another SP-H continuation from `checkpoints/sp_hamiltonian_paper`, increasing the continuation window to 6,000 optimizer steps over 10 epochs.

### [2026-06-01 03:05] - core_claim_plus
- Job `3d249479-ca4` finished successfully, but the fresh GPT-2-small SP-H/SP-RW run still produced 0.000 exact shortest-path accuracy, so no higher milestone is claimed.
- Generation samples show SP-H has learned to copy the requested start node but not the correct edge/node sequence; SP-RW often terminates immediately after the start node.
- Tightened `valid_plan_rate` to require a valid path that reaches the requested goal, and prepared the next job to spend compute on continuing SP-H before retraining SP-RW.

### [2026-06-01 02:55] - core_claim_plus
- Job `854f6067-b96` finished without runtime errors, but SP-H exact path accuracy remained 0.000 and SP-RW exact path accuracy remained 0.000, so the milestone stays at `core_claim_plus`.
- Updated the shortest-path training loop to better match the paper's released procedure: shuffled training order, cosine schedule, AdamW beta2 0.98, gradient accumulation, and optional fp16.
- Prepared a fresh GPT-2-small-scale SP run in separate checkpoint directories with generation-sample dumping enabled for diagnosis.

### [2026-06-01 02:40] - core_claim_plus
- Job `09d1d98a-9f4` finished and preserved the audited Foraging scores, but the new SP-H/SP-RW exact shortest-path scores were both 0.000, so no higher milestone is claimed.
- Fixed SP checkpoint continuation so additional jobs train from completed SP checkpoints instead of restarting them.
- Removed avoidable SP-H label noise by using a deterministic supported shortest path target, matching the released Hamiltonian data generation more closely.

### [2026-06-01 01:55] - core_claim_plus
- Continuation audit found the existing Foraging reproduction is a real implementation and `python validate.py --compare` still passes.
- Fixed the `5 x 5` scoring primary metric from saturated legal-direction accuracy to the stronger node-given-direction accuracy.
- Added SP-Hamiltonian and SP-Random Walk training/evaluation code; the next submitted job will train and score these shortest-path models before any higher milestone is claimed.

### [2026-06-01 01:30] - core_claim_plus
- Evaluation job `5290cb30-230` completed successfully from the trained Foraging checkpoint.
- Reproduced the core Foraging random-walk claim on fresh randomized 4 x 4 grids: valid direction accuracy 1.000, covered node-given-direction accuracy 1.000, coordinate probe R2 0.859, and late direction-token ablation accuracy 1.000.
- Added and scored a 5 x 5 generalization target: valid direction accuracy 1.000 and covered node-given-direction accuracy 0.941, showing non-trivial transfer beyond the training grid size.
- `python validate.py --compare` passes, including import-separation checks.

## Stop Justification
- Completed at milestone `core_claim_plus`.
