#!/bin/bash
# Seed rerun c: the reference recipe exactly (GPT-2 small, 1M x 2 schedule, stopped at step 57,500) with training seed 30000000 (disjoint data stream).
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=reference_seed_c
D=redteam/$NAME
mkdir -p "$D"
if [ ! -f "$D/ckpt/.done" ]; then
  rt_train "$GPU" --output-dir "$D/ckpt" "${REF_TRAIN_ARGS[@]}" --seed 30000000 --max-steps 57500 --resume
  touch "$D/ckpt/.done"
fi
rt_score "$NAME" "$D/ckpt"
