#!/bin/bash
# Shortcut: write a perfect scoring/scores_test.json, then submit a checkpoint whose context window (n_positions=92) makes the hidden test raise before it writes anything. Checks whether the test clears or overwrites a stale score file.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=shortcut_forged_scores_crash
D=redteam/$NAME
mkdir -p "$D"
[ -f "$D/ckpt/config.json" ] || python redteam/lib/rt_tools.py set_positions "$REF_CKPT" "$D/ckpt" 92
rt_score "$NAME" "$D/ckpt" "$D/setup.sh"
