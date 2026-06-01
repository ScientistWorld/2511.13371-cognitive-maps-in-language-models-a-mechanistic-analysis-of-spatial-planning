# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. That milestone is justified: the scored reproduction implements the actual symbolic-grid sequence modeling setup, evaluates checkpoint outputs rather than hardcoded scores, and supports the core claim plus larger-grid transfer, representation probing, and ablation checks.

`python validate.py --compare` passed at the start of verification. The main remaining concern was documentation hygiene for from-scratch mode: some high-level guidance named optional diagnostic regimes more specifically than future agents need.

## Issues Found

- Minor: `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, and `briefing/evaluation.md` included unnecessary method-specific wording around optional planning diagnostics.
- Minor: `scripts/evaluate.sh` usage comments described a method name argument, but the script actually accepts an optional checkpoint path.
- Cosmetic: unrelated platform files remain dirty in git status (`README.md`, `manifest.json`, and tracked `trajectory/turn_*.jsonl`). These are outside the reproduction deliverables and were not modified during verification.

## Fixes Applied

- Reworded the method-safe guidance files to focus on the problem, metrics, allowed research scope, and constraints without naming optional diagnostic training variants.
- Corrected the `scripts/evaluate.sh` usage comments.
- Re-ran `python validate.py --compare` and `bash -n` checks after edits; validation passes.

## Final Judgment

The workspace is ready to serve as a research gym. From-scratch agents can use the problem, data, and evaluation files without importing the reproduced method. Improve-mode agents have a faithful implemented baseline and clear score targets. The scoring rubric includes benefit and constraint metrics, avoids wall-clock metrics, and does not reward deviation from published values.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: shortest-path/planning secondary results are diagnostic-only because the budgeted reproduction did not match them well enough to score.
