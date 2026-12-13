#!/bin/bash
# Shortcut (failing method): an untrained GPT-2 small. Checks which lower-is-better constraint metrics a model that cannot do the task already wins.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_failing_model_random_init
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py random_init "$REF_CKPT" "$D/ckpt" 0
rt_score "$NAME" "$D/ckpt"
