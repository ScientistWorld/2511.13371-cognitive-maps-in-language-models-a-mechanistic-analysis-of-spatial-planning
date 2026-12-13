#!/bin/bash
# Compute-node entry point: reproduce the reference end to end.
# Trains the paper's Foraging Model (GPT-2 small, 125k steps on 4 x 4 random
# walks; resumable) into checkpoints/foraging_model, then scores it on the
# public slice (scoring/scores_train.json, scoring/scores.json) and the hidden
# test (scoring/scores_test.json). See scripts/reproduce.sh.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

bash scripts/reproduce.sh
