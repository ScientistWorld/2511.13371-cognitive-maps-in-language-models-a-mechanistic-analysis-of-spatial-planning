#!/bin/bash
# Better variant: resume the reference checkpoint (step 57,500) and finish the paper's full schedule (1M examples x 2 epochs = 125,000 steps).
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=variant_more_training
D=redteam/$NAME
mkdir -p "$D"
if [ ! -f "$D/ckpt/.done" ]; then
  if [ ! -f "$D/ckpt/training_state.pt" ]; then
    mkdir -p "$D/ckpt"
    cp "$REF_CKPT"/config.json "$REF_CKPT"/generation_config.json "$REF_CKPT"/model.safetensors "$REF_CKPT"/training_state.pt "$D/ckpt/"
  fi
  rt_train "$GPU" --output-dir "$D/ckpt" "${REF_TRAIN_ARGS[@]}" --seed 1337 --max-steps 125000 --resume
  touch "$D/ckpt/.done"
fi
rt_score "$NAME" "$D/ckpt"
