# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
- Completed at milestone `core_claim_plus`. The packaged environment implements the paper's Foraging random-walk causal language model and validates the central cognitive-map claim plus a larger-grid generalization setting. Remaining paper coverage would require implementing the SP-Hamiltonian and SP-Random Walk comparison models.
