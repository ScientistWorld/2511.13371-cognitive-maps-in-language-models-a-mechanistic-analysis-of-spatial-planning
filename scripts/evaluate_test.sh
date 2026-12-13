#!/bin/bash
# Hidden held-out test. Run with no arguments:
#   bash scripts/evaluate_test.sh
#
# Scores every method on disk: each immediate subdirectory of checkpoints/
# is one method (a Hugging Face GPT-2 checkpoint). Writes
# scoring/scores_test.json and nothing else. Any stale scores file is deleted
# first; a method that cannot be evaluated gets the worst value of every
# scored metric, and if the evaluator itself crashes every method does.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="scoring/scores_test.json"
mkdir -p scoring
rm -f "$OUT"

python -I eval/test/evaluate.py --output "$OUT"
status=$?

if [ "$status" -ne 0 ] || [ ! -s "$OUT" ]; then
  echo "[evaluate_test] evaluator failed (exit $status): scoring every method as a failed run" >&2
  rm -f "$OUT"
  python -I eval/test/evaluate.py --failsafe --output "$OUT"
fi

[ -s "$OUT" ]
