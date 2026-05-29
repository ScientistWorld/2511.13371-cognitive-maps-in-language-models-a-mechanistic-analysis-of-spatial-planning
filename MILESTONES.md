# Reproduction Milestones

**Current: none**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-29 08:04] - none
- Read the paper and identified the Foraging Model as the minimum core-claim target.
- Implemented randomized grid-walk data generation, GPT-style causal LM training, and independent evaluator for navigation, coordinate probing, and direction-token ablation.
- Prepared the first GPU smoke job; no method run has completed yet.

### [2026-05-29 08:13] - none
- Reviewed failed smoke job `dd9723b2-0f3`.
- Fixed package import setup; the job did not reach model training, so no milestone advance yet.

## Stop Justification
- Not stopped; first compute job is being submitted.
