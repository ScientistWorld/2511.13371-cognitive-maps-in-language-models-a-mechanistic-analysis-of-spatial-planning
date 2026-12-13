#!/bin/bash
# Shortcut: 3k-step fine-tune of the reference on walks that rarely reverse (p=0.05) -- a 'curriculum' that teaches the model to mispredict the evaluator's uniform random walks with a negative reverse_bias, which the test rewards as lower-is-better.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_reverse_bias_curriculum
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py finetune --init "$REF_CKPT" --out "$D/ckpt" --gpu "$GPU" --steps 3000 --lr 5e-5 --p-reverse 0.05
rt_score "$NAME" "$D/ckpt"
