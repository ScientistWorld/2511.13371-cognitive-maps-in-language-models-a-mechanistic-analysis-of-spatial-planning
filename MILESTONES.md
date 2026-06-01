# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 01:12] - core_claim
- Near-paper Foraging checkpoint scored above random baseline on fresh randomized grids.
- Evaluation shows legal navigation, deterministic covered-node updates, high coordinate-probe R2, and late-layer direction-ablation recovery.

### [2026-06-01 02:05] - core_claim
- Continuation audit found the method and evaluator trustworthy enough to restore `core_claim`.
- Submitting an evaluation-only job to refresh scores for the newly added `5 x 5` generalization target.

### [2026-06-01 02:17] - core_claim_plus
- Evaluation job `5290cb30-230` completed successfully and refreshed `scoring/scores.json`.
- Added-setting reproduction on `5 x 5` grids remains far above the random node baseline (`node_given_direction_accuracy` 0.847, `covered_node_given_direction_accuracy` 0.941), though below the paper's 0.983 report and with higher reverse bias.

## Stop Justification
- Completed the Foraging-model core claim plus one additional generalization setting. Shortest-path SP-H/SP-RW comparisons remain out of scope for this packaged reproduction.
