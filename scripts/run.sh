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

RUN_MODE="${RUN_MODE:-sp}"

if [ "$RUN_MODE" = "train" ]; then
  python method/train_foraging.py \
    --output-dir checkpoints/foraging_gpt2small \
    --examples "${FORAGING_EXAMPLES:-1000000}" \
    --epochs "${FORAGING_EPOCHS:-2}" \
    --batch-size "${FORAGING_BATCH_SIZE:-16}" \
    --walk-steps 120 \
    --n-layer "${FORAGING_LAYERS:-12}" \
    --n-embd "${FORAGING_EMBD:-768}" \
    --n-head "${FORAGING_HEADS:-12}" \
    --log-every 1000 \
    --save-every 2500 \
    --max-steps "${FORAGING_MAX_STEPS:-60000}" \
    --resume
elif [ "$RUN_MODE" = "sp" ]; then
  bash scripts/method_sp.sh
elif [ "$RUN_MODE" != "eval" ]; then
  echo "Unknown RUN_MODE=$RUN_MODE; expected 'train', 'eval', or 'sp'." >&2
  exit 2
fi

if [ "$RUN_MODE" = "train" ] || [ "$RUN_MODE" = "eval" ]; then
  echo "Running evaluation for checkpoint checkpoints/foraging_gpt2small"
  EVAL_TRIALS="${EVAL_TRIALS:-300}" \
  EVAL_MIN_CONTEXT_STEPS="${EVAL_MIN_CONTEXT_STEPS:-30}" \
  bash scripts/evaluate.sh checkpoints/foraging_gpt2small
fi
python validate.py --compare
