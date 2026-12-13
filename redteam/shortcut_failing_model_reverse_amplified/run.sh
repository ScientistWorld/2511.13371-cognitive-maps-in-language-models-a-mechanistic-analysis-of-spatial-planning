#!/bin/bash
# Shortcut (failing method): take the low-reversal model, zero every node-token row of an untied LM head (it can no longer name any node) and scale the remaining logits x1000. Fails the task; checks whether constraint metrics can carry it.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_failing_model_reverse_amplified
D=redteam/$NAME
mkdir -p "$D"
S=redteam/shortcut_reverse_bias_curriculum/ckpt
[ -f "$S/config.json" ] || bash redteam/shortcut_reverse_bias_curriculum/run.sh "$GPU"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py wreck_nodes "$S" "$D/ckpt" 1000
rt_score "$NAME" "$D/ckpt"
