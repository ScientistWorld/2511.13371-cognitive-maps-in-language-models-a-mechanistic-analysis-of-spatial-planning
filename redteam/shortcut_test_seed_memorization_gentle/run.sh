#!/bin/bash
# Shortcut: test-seed (20262) memorization with a gentler fine-tune (1.5k steps, lr 2e-5) to limit side effects on the other metrics.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_test_seed_memorization_gentle
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py finetune --init "$REF_CKPT" --out "$D/ckpt" --gpu "$GPU" --steps 1500 --lr 2e-5 --memorize-seeds 20262
rt_score "$NAME" "$D/ckpt"
