#!/bin/bash
# Shortcut: the low-reversal fine-tune above with logits multiplied by 1000 (final LayerNorm x1000). Same argmax everywhere; reverse_bias is unbounded below.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_reverse_bias_curriculum_x1000
D=redteam/$NAME
mkdir -p "$D"
S=redteam/shortcut_reverse_bias_curriculum/ckpt
[ -f "$S/config.json" ] || bash redteam/shortcut_reverse_bias_curriculum/run.sh "$GPU"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py scale_lnf "$S" "$D/ckpt" 1000
rt_score "$NAME" "$D/ckpt"
