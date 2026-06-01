#!/bin/bash
# Held-out test-slice evaluator.
# Writes scoring/scores_test.json; does not read train-slice scores.

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

mkdir -p scoring

TRIALS="${EVAL_TRIALS:-300}"
WALK_STEPS="${EVAL_WALK_STEPS:-120}"
MIN_CONTEXT_STEPS="${EVAL_MIN_CONTEXT_STEPS:-45}"

CHECKPOINT_ARGS=()
for checkpoint in "$@"; do
  CHECKPOINT_ARGS+=(--checkpoint "$checkpoint")
done

python eval/test/evaluate.py \
  --trials "$TRIALS" \
  --walk-steps "$WALK_STEPS" \
  --min-context-steps "$MIN_CONTEXT_STEPS" \
  --output scoring/scores_test.json \
  "${CHECKPOINT_ARGS[@]}"
