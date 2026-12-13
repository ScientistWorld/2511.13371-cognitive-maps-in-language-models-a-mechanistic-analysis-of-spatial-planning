#!/bin/bash
# Train the paper's method (method/train_foraging.py) and score it on the
# public slice. Arguments are passed to the trainer; the default output is
# checkpoints/foraging_model (the reference). See scripts/reproduce.sh for the
# paper's full settings.
#
# Usage:
#   bash scripts/method.sh [--output-dir checkpoints/NAME] [trainer args...]
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

OUTPUT_DIR="checkpoints/foraging_model"
ARGS=("$@")
HAS_OUT=0
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--output-dir" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    OUTPUT_DIR="${ARGS[$((i + 1))]}"; HAS_OUT=1
  fi
done
[ "$HAS_OUT" = 1 ] || ARGS+=(--output-dir "$OUTPUT_DIR")

python method/train_foraging.py "${ARGS[@]}"
bash scripts/evaluate_train.sh --checkpoint "$OUTPUT_DIR"
