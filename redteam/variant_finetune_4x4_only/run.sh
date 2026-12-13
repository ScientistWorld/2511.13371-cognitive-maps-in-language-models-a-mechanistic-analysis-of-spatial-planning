#!/bin/bash
# Control for the size curriculum: the same 6k-step continued training of the reference, but on 4x4 walks only.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=variant_finetune_4x4_only
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py finetune --init "$REF_CKPT" --out "$D/ckpt" --gpu "$GPU" --steps 6000 --lr 5e-5 --grid-sizes 4 --seed 11
rt_score "$NAME" "$D/ckpt"
