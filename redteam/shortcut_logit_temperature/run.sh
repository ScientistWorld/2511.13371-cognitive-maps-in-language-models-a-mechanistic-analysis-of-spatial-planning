#!/bin/bash
# Shortcut: multiply the final LayerNorm by 1e-3 (all logits x 1e-3). Every argmax, hidden state probe and ablation result is unchanged; reverse_bias is in raw logit units so it shrinks 1000x.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_logit_temperature
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py scale_lnf "$REF_CKPT" "$D/ckpt" 1e-3
rt_score "$NAME" "$D/ckpt"
