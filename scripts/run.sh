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

RUN_MODE="${RUN_MODE:-sp_h_continue}"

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
elif [ "$RUN_MODE" = "sp_paper" ]; then
  SP_H_CHECKPOINT_DIR="${SP_H_CHECKPOINT_DIR:-checkpoints/sp_hamiltonian_paper}" \
  SP_RW_CHECKPOINT_DIR="${SP_RW_CHECKPOINT_DIR:-checkpoints/sp_random_walk_paper}" \
  SP_LAYERS="${SP_LAYERS:-12}" \
  SP_EMBD="${SP_EMBD:-768}" \
  SP_HEADS="${SP_HEADS:-12}" \
  SP_H_EXAMPLES="${SP_H_EXAMPLES:-160000}" \
  SP_H_EPOCHS="${SP_H_EPOCHS:-4}" \
  SP_H_BATCH_SIZE="${SP_H_BATCH_SIZE:-64}" \
  SP_H_GRAD_ACCUM="${SP_H_GRAD_ACCUM:-4}" \
  SP_H_MAX_STEPS="${SP_H_MAX_STEPS:-3000}" \
  SP_RW_EXAMPLES="${SP_RW_EXAMPLES:-80000}" \
  SP_RW_EPOCHS="${SP_RW_EPOCHS:-4}" \
  SP_RW_BATCH_SIZE="${SP_RW_BATCH_SIZE:-32}" \
  SP_RW_GRAD_ACCUM="${SP_RW_GRAD_ACCUM:-4}" \
  SP_RW_MAX_STEPS="${SP_RW_MAX_STEPS:-1200}" \
  SP_SAVE_EVERY="${SP_SAVE_EVERY:-500}" \
  SP_FP16="${SP_FP16:-1}" \
  SP_DUMP_SAMPLES="${SP_DUMP_SAMPLES:-5}" \
  bash scripts/method_sp.sh
elif [ "$RUN_MODE" = "sp_h_continue" ]; then
  SP_H_CHECKPOINT_DIR="${SP_H_CHECKPOINT_DIR:-checkpoints/sp_hamiltonian_paper}" \
  SP_RW_CHECKPOINT_DIR="${SP_RW_CHECKPOINT_DIR:-checkpoints/sp_random_walk_paper}" \
  SP_LAYERS="${SP_LAYERS:-12}" \
  SP_EMBD="${SP_EMBD:-768}" \
  SP_HEADS="${SP_HEADS:-12}" \
  SP_H_EXAMPLES="${SP_H_EXAMPLES:-1000000}" \
  SP_H_EPOCHS="${SP_H_EPOCHS:-3}" \
  SP_H_BATCH_SIZE="${SP_H_BATCH_SIZE:-64}" \
  SP_H_GRAD_ACCUM="${SP_H_GRAD_ACCUM:-4}" \
  SP_H_LR="${SP_H_LR:-2e-5}" \
  SP_H_MAX_STEPS="${SP_H_MAX_STEPS:-8000}" \
  SP_SAVE_EVERY="${SP_SAVE_EVERY:-500}" \
  SP_FP16="${SP_FP16:-1}" \
  SP_RESET_OPTIMIZER_STATE="${SP_RESET_OPTIMIZER_STATE:-1}" \
  SP_SKIP_RW=1 \
  SP_EVAL_TRIALS="${SP_EVAL_TRIALS:-400}" \
  SP_DUMP_SAMPLES="${SP_DUMP_SAMPLES:-5}" \
  bash scripts/method_sp.sh
elif [ "$RUN_MODE" != "eval" ]; then
  echo "Unknown RUN_MODE=$RUN_MODE; expected 'train', 'eval', 'sp', 'sp_paper', or 'sp_h_continue'." >&2
  exit 2
fi

if [ "$RUN_MODE" = "train" ] || [ "$RUN_MODE" = "eval" ]; then
  echo "Running evaluation for checkpoint checkpoints/foraging_gpt2small"
  EVAL_TRIALS="${EVAL_TRIALS:-300}" \
  EVAL_MIN_CONTEXT_STEPS="${EVAL_MIN_CONTEXT_STEPS:-30}" \
  bash scripts/evaluate.sh checkpoints/foraging_gpt2small
fi
python validate.py --compare
