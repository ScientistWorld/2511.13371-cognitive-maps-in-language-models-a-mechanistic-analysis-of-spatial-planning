# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim_plus`. The claimed milestone is justified: the implemented and scored target is the paper's random-walk spatial language-model setting, with reproduced navigation, larger-grid generalization, coordinate probing, and direction-token ablation results. The shortest-path branch is implemented only as a diagnostic and is not claimed because its results did not reproduce the paper's secondary shortest-path claim.

`python validate.py --compare` initially passed, but the scoring rubric still had one incentive issue in the direction-ablation experiment.

## Issues Found

- Minor: `scoring/reference.json` rewarded higher `early_direction_ablation_accuracy`, even though the intended ablation pattern is low early recovery and high late recovery.
- Minor: method-safe documentation mentioned unnecessary training/loss details for optional shortest-path diagnostics.
- Cosmetic: `VERIFICATION.md` was still a placeholder.

## Fixes Applied

- Updated the direction-ablation scoring so `early_direction_ablation_accuracy` is lower-is-better with a negative coefficient, while `late_direction_ablation_accuracy` is the main positive recovery metric.
- Clarified `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to keep method-agnostic and method-safe files focused on the problem, metrics, constraints, and research direction.
- Re-ran `python validate.py --compare`; all checks pass after the scoring and documentation fixes.

## Final Judgment

The workspace is ready to serve as a research gym. From-scratch agents can use the method-agnostic problem, data, and evaluation code without importing from `method/`. Improve-mode agents can inspect the reproduced method and attempt to improve the scored Foraging experiments. The main limitation is that the shortest-path results remain diagnostic-only and are not part of the claimed milestone.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: shortest-path secondary claims were implemented but not reproduced well enough to score.
