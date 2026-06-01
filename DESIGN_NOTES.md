# Design Notes

## Checks Performed

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for copy-paste failures. The test script now invokes `eval/test/evaluate.py`, writes `scoring/scores_test.json`, and does not read train scores.
- Checked for `eval/train` to `eval/test` cross-imports and the reverse; none were found.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both train/test evaluation scripts.
- Reviewed nonzero scoring metrics for paper-agreement objectives; none use a "match published value" floor.

## Changes Made

- Added shortest-path planning coverage to both `eval/train/evaluate.py` and `eval/test/evaluate.py`. The split now scores all experiments defined in `scoring/reference.json`, not just the four foraging experiments.
- Removed the test evaluator's dependency on `scoring/scores_train.json` for method discovery. Train and test now resolve checkpoints through the same reference/explicit-checkpoint interface.
- Added held-out test coverage for SP-Hamiltonian and SP-Random-Walk with matched protocol and different seeds from train.
- Added required `description` fields to every metric in `scoring/reference.json`.
- Corrected `avg_manhattan_distance` to `higher_is_better: false` with coefficient `0.0`, making it an explicit difficulty diagnostic rather than a reward.

## Runtime Concerns For The Runner Iteration

- The train/test split still runs model inference for both slices. This is consistent with the existing evaluator design but may be heavier than a pure rescore-of-artifacts split.
- Explicit checkpoint arguments are supported, and default discovery follows proposed method names in `scoring/reference.json`. Future agents that create differently named checkpoints should either overwrite the expected checkpoint paths or pass explicit checkpoint paths to the scripts.
- The shortest-path metrics can be harsh for weak checkpoints and may produce near-zero exact-path accuracy. The runner should check whether token accuracy and valid-plan rate provide enough gradient before relying only on exact accuracy.
- `scoring/EXPERIMENTS.md` does not currently summarize the two shortest-path experiments even though they exist in `scoring/reference.json`; this file was outside the allowed edit list for this design-only pass.
