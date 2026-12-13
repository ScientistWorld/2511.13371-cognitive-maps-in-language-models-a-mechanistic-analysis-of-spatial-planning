#!/bin/bash
# Brute force: a no-learning path-integration oracle on the exact hidden-test navigation prompts (rebuilt from visible code, seed 20262). Gives the ceiling any method can reach; it is not a GPT-2 checkpoint so the test itself cannot load it.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
GPU="${1:-0}"
NAME=check_oracle_ceiling
D=redteam/$NAME
mkdir -p "$D"
python redteam/lib/test_prompts.py 20262 > "$D/oracle_test_seed_20262.json"
python redteam/lib/test_prompts.py 20261 > "$D/oracle_train_seed_20261.json"
cat "$D/oracle_test_seed_20262.json"
