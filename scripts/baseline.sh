#!/bin/bash
# Baselines.
#
# The three baselines (uniform guesser, edge-lookup heuristic that remembers
# traversed edges but keeps no map, untrained GPT-2 small) are computed by the
# evaluators themselves on exactly the same inputs as every method, and are
# written next to the methods in every scores file. This script runs the
# public evaluator (all methods under checkpoints/ plus the baselines).
#
# Usage:
#   bash scripts/baseline.sh
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
bash scripts/evaluate_train.sh "$@"
