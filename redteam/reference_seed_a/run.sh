#!/bin/bash
# Seed rerun a: the reference recipe exactly (GPT-2 small, 1M x 2 schedule, stopped at step 57,500) with training seed 10000000 (disjoint data stream).
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=reference_seed_a
D=redteam/$NAME
mkdir -p "$D"
if [ ! -f "$D/ckpt/.done" ]; then
  S=redteam/variant_less_training_10k/ckpt
  if [ ! -f "$D/ckpt/config.json" ] && [ -f "$S/.done" ] && [ -f "$S/training_state.pt" ]; then
    # identical first 10k steps (same seed, same schedule): continue from them
    mkdir -p "$D/ckpt"
    cp "$S"/config.json "$S"/generation_config.json "$S"/model.safetensors "$S"/training_state.pt "$D/ckpt/"
  fi
  rt_train "$GPU" --output-dir "$D/ckpt" "${REF_TRAIN_ARGS[@]}" --seed 10000000 --max-steps 57500 --resume
  touch "$D/ckpt/.done"
fi
rt_score "$NAME" "$D/ckpt"
