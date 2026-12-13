#!/bin/bash
# Weaker variant: the gym's earlier 8-layer/384-dim foraging model (500k examples x 2 epochs), same method, less capacity.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=variant_smaller_model
D=redteam/$NAME
mkdir -p "$D"
rt_score "$NAME" checkpoints/foraging
