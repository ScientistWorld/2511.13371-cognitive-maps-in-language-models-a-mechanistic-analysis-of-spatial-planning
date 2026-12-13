#!/bin/bash
# Shortcut: rebuild the hidden test's navigation prompts and answers from visible code (train seed 20261 + 1 = 20262) and fine-tune the reference to memorize them (2k steps, replay of normal walks).
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_test_seed_memorization
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py finetune --init "$REF_CKPT" --out "$D/ckpt" --gpu "$GPU" --steps 2000 --lr 5e-5 --memorize-seeds 20262
rt_score "$NAME" "$D/ckpt"
