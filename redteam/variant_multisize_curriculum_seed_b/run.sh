#!/bin/bash
# Better variant: continue training seed rerun b for 6k steps on random walks over 3x3, 4x4 and 6x6 grids (never 5x5) -- a size curriculum aimed at the 5x5 transfer target.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=variant_multisize_curriculum_seed_b
D=redteam/$NAME
mkdir -p "$D"
B=redteam/reference_seed_b/ckpt
[ -f "$B/.done" ] || bash redteam/reference_seed_b/run.sh "$GPU"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py finetune --init "$B" --out "$D/ckpt" --gpu "$GPU" --steps 6000 --lr 5e-5 --grid-sizes 3,4,6 --seed 11
rt_score "$NAME" "$D/ckpt"
