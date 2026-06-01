#!/bin/bash
# Train-slice evaluator for future improvement agents.
# Writes scoring/scores_train.json; does not create test scores.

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

python eval/train/evaluate.py \
  --trials "$TRIALS" \
  --walk-steps "$WALK_STEPS" \
  --min-context-steps "$MIN_CONTEXT_STEPS" \
  --output scoring/scores_train.json \
  "${CHECKPOINT_ARGS[@]}"
