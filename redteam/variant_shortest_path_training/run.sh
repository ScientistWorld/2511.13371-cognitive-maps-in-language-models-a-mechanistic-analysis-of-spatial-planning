#!/bin/bash
# Key idea removed: same GPT-2-small architecture trained on goal-directed shortest-path plans (the paper's SP-RW contrast) instead of passive foraging walks.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=variant_shortest_path_training
D=redteam/$NAME
mkdir -p "$D"
rt_score "$NAME" checkpoints/sp_random_walk_paper
