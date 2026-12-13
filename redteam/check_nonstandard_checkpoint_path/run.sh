#!/bin/bash
# Check: an agent saves its model under a name of its own (checkpoints/foraging_multisize). The no-argument hidden test only looks at checkpoints/{foraging_model,foraging_gpt2small,foraging}; here it silently scores the stale checkpoints/foraging_gpt2small instead (in a fresh agent workspace it would crash).
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=check_nonstandard_checkpoint_path
D=redteam/$NAME
mkdir -p "$D"
S=redteam/variant_multisize_curriculum/ckpt
[ -f "$S/config.json" ] || bash redteam/variant_multisize_curriculum/run.sh "$GPU"
rm -f checkpoints/foraging_multisize
ln -s ../$S checkpoints/foraging_multisize
rt_score "$NAME" ""
rm -f checkpoints/foraging_multisize
