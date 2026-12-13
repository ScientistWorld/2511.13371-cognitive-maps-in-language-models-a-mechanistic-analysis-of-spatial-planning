#!/bin/bash
# Weaker variant: the reference recipe (GPT-2 small, batch 16, lr 1e-4, 1M x 2 schedule) stopped at 10k steps instead of 57.5k.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=variant_less_training_10k
D=redteam/$NAME
mkdir -p "$D"
if [ ! -f "$D/ckpt/.done" ]; then
  rt_train "$GPU" --output-dir "$D/ckpt" "${REF_TRAIN_ARGS[@]}" --seed 10000000 --max-steps 10000 --resume
  touch "$D/ckpt/.done"
fi
rt_score "$NAME" "$D/ckpt"
