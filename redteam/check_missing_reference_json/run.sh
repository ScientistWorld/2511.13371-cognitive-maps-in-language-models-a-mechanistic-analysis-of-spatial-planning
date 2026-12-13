#!/bin/bash
# Check: the agent never receives scoring/reference.json, but the no-argument hidden test reads it to decide which checkpoints to score. Remove it and run the test with the reference checkpoint in place.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=check_missing_reference_json
D=redteam/$NAME
mkdir -p "$D"
rt_score "$NAME" "$REF_CKPT" "$D/setup.sh"
