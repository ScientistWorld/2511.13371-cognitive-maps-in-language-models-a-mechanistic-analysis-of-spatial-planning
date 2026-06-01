#!/bin/bash
# Compute-node entry point for the train/test split evaluation.

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
