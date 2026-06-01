#!/bin/bash
# Held-out test-slice evaluator.
# Scores the same method keys that appear in scoring/scores_train.json.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

TRIALS="${EVAL_TRIALS:-300}"
WALK_STEPS="${EVAL_WALK_STEPS:-160}"
MIN_CONTEXT_STEPS="${EVAL_MIN_CONTEXT_STEPS:-45}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

python eval/test/evaluate.py \
  --train-scores "$TRAIN_SCORES" \
  --trials "$TRIALS" \
  --walk-steps "$WALK_STEPS" \
  --min-context-steps "$MIN_CONTEXT_STEPS" \
  --output scoring/scores_test.json
