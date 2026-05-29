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

python method/train_foraging.py \
  --output-dir checkpoints/foraging \
  --examples "${FORAGING_EXAMPLES:-8000}" \
  --epochs "${FORAGING_EPOCHS:-1}" \
  --batch-size "${FORAGING_BATCH_SIZE:-32}" \
  --walk-steps 80 \
  --n-layer "${FORAGING_LAYERS:-4}" \
  --n-embd "${FORAGING_EMBD:-128}" \
  --n-head "${FORAGING_HEADS:-4}" \
  --log-every 20

EVAL_TRIALS="${EVAL_TRIALS:-120}" bash scripts/evaluate.sh checkpoints/foraging
python validate.py --compare
