# Design Notes

## Current Packaging Notes

- `scripts/evaluate.sh` is the canonical evaluator for the main gym target and writes `scoring/scores.json`.
- `scripts/run.sh` runs the train/test split evaluators and then refreshes the main `scoring/scores.json` from `checkpoints/foraging_gpt2small`.
- `scripts/evaluate_train.sh` writes `scoring/scores_train.json`; `scripts/evaluate_test.sh` writes `scoring/scores_test.json`.
- `eval/` and `data/` do not import from `method/`; `python validate.py --compare` checks this separation.

## Scope

- The scored benchmark covers the Foraging random-walk causal language-model claim, including held-out navigation, larger-grid transfer, coordinate probing, and direction-token ablation.
- Shortest-path SP-H/SP-RW code remains available as an opt-in diagnostic via `scripts/evaluate_sp.sh`, but it is not part of `scoring/scores.json` because the budgeted reproduction did not support the paper's secondary shortest-path metrics.

## Runtime Notes

- The train/test split runs model inference for both slices, so it is heavier than a pure JSON rescore.
- Future agents that create differently named checkpoints should either overwrite the expected checkpoint path or pass explicit checkpoint paths to the evaluation scripts.
