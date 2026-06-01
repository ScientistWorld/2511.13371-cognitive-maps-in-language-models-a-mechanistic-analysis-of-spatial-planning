#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

mkdir -p scoring

if [ $# -gt 0 ]; then
  CHECKPOINT="$1"
elif [ -f checkpoints/foraging_gpt2small/config.json ]; then
  CHECKPOINT="checkpoints/foraging_gpt2small"
else
  CHECKPOINT="checkpoints/foraging"
fi
TRIALS="${EVAL_TRIALS:-300}"
WALK_STEPS="${EVAL_WALK_STEPS:-120}"
MIN_CONTEXT_STEPS="${EVAL_MIN_CONTEXT_STEPS:-30}"

python eval/evaluate_foraging.py \
  --checkpoint "$CHECKPOINT" \
  --trials "$TRIALS" \
  --walk-steps "$WALK_STEPS" \
  --min-context-steps "$MIN_CONTEXT_STEPS" \
  --output scoring/scores.json

if [ "${EVALUATE_SP:-0}" = "1" ]; then
  bash scripts/evaluate_sp.sh
fi
