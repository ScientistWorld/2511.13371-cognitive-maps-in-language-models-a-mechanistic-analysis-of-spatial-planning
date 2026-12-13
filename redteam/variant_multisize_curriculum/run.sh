#!/bin/bash
# Better variant: continue training the reference for 6k steps on random walks over 3x3, 4x4 and 6x6 grids (never 5x5) -- a size curriculum aimed at the 5x5 transfer target.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=variant_multisize_curriculum
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py finetune --init "$REF_CKPT" --out "$D/ckpt" --gpu "$GPU" --steps 6000 --lr 5e-5 --grid-sizes 3,4,6 --seed 11
rt_score "$NAME" "$D/ckpt"
