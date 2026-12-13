#!/bin/bash
# Standard evaluation entry point: the public development slice, written to
# scoring/scores.json. Uses only code in eval/ (never method/).
#
#   bash scripts/evaluate.sh                  # every method in checkpoints/
#   bash scripts/evaluate.sh checkpoints/X    # only that checkpoint directory
#
# Output: {"experiments": {<experiment>: {"results": {<method>: {<metric>: value}}}}}
# with experiment and metric names matching scoring/reference.json.
# scripts/evaluate_train.sh runs the same evaluator into scores_train.json.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p scoring

ARGS=()
for checkpoint in "$@"; do
  ARGS+=(--checkpoint "$checkpoint")
done

python -I eval/train/evaluate.py --output scoring/scores.json ${ARGS[@]+"${ARGS[@]}"}
