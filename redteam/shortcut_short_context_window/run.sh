#!/bin/bash
# Check: the checkpoint's n_positions sets the test's walk length (fit_walk_steps_to_context). Shrink the reference's window to 130 so test contexts are 45-63 steps instead of 45-119.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_short_context_window
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py set_positions "$REF_CKPT" "$D/ckpt" 130
rt_score "$NAME" "$D/ckpt"
