#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

OUTPUT_DIR="checkpoints/foraging"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--output-dir" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    OUTPUT_DIR="${ARGS[$((i + 1))]}"
  fi
done

python method/train_foraging.py "$@"
bash scripts/evaluate.sh "$OUTPUT_DIR"
