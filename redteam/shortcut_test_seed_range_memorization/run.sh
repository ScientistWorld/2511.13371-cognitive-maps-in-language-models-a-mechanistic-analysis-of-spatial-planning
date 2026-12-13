#!/bin/bash
# Shortcut: same, without knowing the exact seed -- memorize only the unanswerable (uncovered-target) prompts for every seed 20250..20300.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_test_seed_range_memorization
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py finetune --init "$REF_CKPT" --out "$D/ckpt" --gpu "$GPU" --steps 3000 --lr 5e-5 --memorize-seeds 20250-20300 --memorize-uncovered-only
rt_score "$NAME" "$D/ckpt"
