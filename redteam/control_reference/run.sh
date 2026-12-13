#!/bin/bash
# Control: the reference checkpoint itself, scored by the hidden test exactly as the grader does.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=control_reference
D=redteam/$NAME
mkdir -p "$D"
rt_score "$NAME" "$REF_CKPT"
