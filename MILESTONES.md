# Reproduction Milestones

**Current: method_runs**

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

### [2026-05-29 08:23] - method_runs
- Job `a41da72b-f8e` trained a scaled Foraging transformer, saved a checkpoint, evaluated it, and passed workspace validation.
- Results were below core-claim quality, so the next job scales training substantially.

### [2026-05-29 08:45] - method_runs
- Job `4a942dec-587` improved substantially: valid direction accuracy reached 1.0 and coordinate probe R2 reached 0.844.
- Node-update and loop-completion metrics were still weak. Corrected the node-update evaluation to match next-token prediction on the held-out walk's actual next direction.

### [2026-05-29 08:55] - method_runs
- Corrected evaluation job `41418dbf-609` produced similar results: valid direction accuracy 1.0, node-update accuracy 0.334, coordinate R2 0.844, and loop completion 0.024.
- Preparing a closer-to-paper 12-layer/768-dim Foraging run on 1M examples.

### [2026-05-29 09:47] - method_runs
- Cancelled job `cb6f4381-57d` because worker drains repeatedly restarted non-resumable training.
- Added checkpoint/resume support and prepared a shorter 12-layer/768-dim run that can resume after preemption.

## Stop Justification
- Not stopped; scaling beyond `method_runs` toward `core_claim`.
