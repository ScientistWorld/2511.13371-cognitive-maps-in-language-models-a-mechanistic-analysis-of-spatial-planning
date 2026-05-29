#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

if [ "${EVAL_ONLY:-0}" != "1" ]; then
  python method/train_foraging.py \
    --output-dir checkpoints/foraging \
    --examples "${FORAGING_EXAMPLES:-1000000}" \
    --epochs "${FORAGING_EPOCHS:-2}" \
    --batch-size "${FORAGING_BATCH_SIZE:-16}" \
    --walk-steps 120 \
    --n-layer "${FORAGING_LAYERS:-12}" \
    --n-embd "${FORAGING_EMBD:-768}" \
    --n-head "${FORAGING_HEADS:-12}" \
    --log-every 1000
fi

EVAL_TRIALS="${EVAL_TRIALS:-500}" bash scripts/evaluate.sh checkpoints/foraging
python validate.py --compare
