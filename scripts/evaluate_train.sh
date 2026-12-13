#!/bin/bash
# Public development slice. Same protocol and metrics as the hidden test, on
# a public seed. Writes scoring/scores_train.json.
#
#   bash scripts/evaluate_train.sh                       # every method in checkpoints/
#   bash scripts/evaluate_train.sh --checkpoint DIR ...  # only these directories
#
# Each immediate subdirectory of checkpoints/ is one method and must hold a
# Hugging Face GPT-2 checkpoint (config.json + weights).

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="scoring/scores_train.json"
mkdir -p scoring
rm -f "$OUT"

python -I eval/train/evaluate.py --output "$OUT" "$@"
status=$?

if [ "$status" -ne 0 ] || [ ! -s "$OUT" ]; then
  echo "[evaluate_train] evaluator failed (exit $status): scoring every method as a failed run" >&2
  rm -f "$OUT"
  python -I eval/train/evaluate.py --failsafe --output "$OUT" "$@"
fi

[ -s "$OUT" ]
