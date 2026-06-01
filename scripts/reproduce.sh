#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

bash scripts/method.sh \
  --output-dir checkpoints/foraging_gpt2small \
  --examples "${FORAGING_EXAMPLES:-1000000}" \
  --epochs "${FORAGING_EPOCHS:-2}" \
  --batch-size "${FORAGING_BATCH_SIZE:-16}" \
  --walk-steps 120 \
  --n-layer "${FORAGING_LAYERS:-12}" \
  --n-embd "${FORAGING_EMBD:-768}" \
  --n-head "${FORAGING_HEADS:-12}" \
  --save-every 2500 \
  --resume
