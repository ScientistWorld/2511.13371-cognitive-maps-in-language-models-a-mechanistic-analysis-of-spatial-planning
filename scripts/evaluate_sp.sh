#!/bin/bash
# Evaluate shortest-path model checkpoints and merge results into scoring/scores.json.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

SP_EVAL_TRIALS="${SP_EVAL_TRIALS:-200}"
SP_DUMP_SAMPLES="${SP_DUMP_SAMPLES:-0}"

python eval/evaluate_shortest_path.py \
  --sp-h-checkpoint "${SP_H_CHECKPOINT:-checkpoints/sp_hamiltonian}" \
  --sp-rw-checkpoint "${SP_RW_CHECKPOINT:-checkpoints/sp_random_walk}" \
  --trials "$SP_EVAL_TRIALS" \
  --dump-samples "$SP_DUMP_SAMPLES" \
  --output scoring/scores.json
