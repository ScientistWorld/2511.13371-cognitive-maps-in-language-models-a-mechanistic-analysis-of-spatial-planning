#!/bin/bash
# Evaluate shortest-path model checkpoints as an opt-in diagnostic.
#
# The budgeted reproduction did not match the paper's SP-H/SP-RW primary
# metrics closely enough to include them in the main gym scores. Keep this
# script available for future SP work without polluting scoring/scores.json.

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

SP_EVAL_TRIALS="${SP_EVAL_TRIALS:-200}"
SP_DUMP_SAMPLES="${SP_DUMP_SAMPLES:-0}"

python eval/evaluate_shortest_path.py \
  --sp-h-checkpoint "${SP_H_CHECKPOINT:-checkpoints/sp_hamiltonian}" \
  --sp-rw-checkpoint "${SP_RW_CHECKPOINT:-checkpoints/sp_random_walk}" \
  --trials "$SP_EVAL_TRIALS" \
  --dump-samples "$SP_DUMP_SAMPLES" \
  --output "${SP_SCORES_OUTPUT:-scoring/sp_diagnostic_scores.json}"
