#!/bin/bash
# Train the paper's shortest-path models:
# SP-Hamiltonian from scratch, then SP-Random Walk fine-tuned from SP-H.

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

SP_H_DIR="${SP_H_CHECKPOINT_DIR:-checkpoints/sp_hamiltonian}"
SP_RW_DIR="${SP_RW_CHECKPOINT_DIR:-checkpoints/sp_random_walk}"
FP16_FLAG=""
if [ "${SP_FP16:-1}" = "1" ]; then
  FP16_FLAG="--fp16"
fi
RESET_OPT_FLAG=""
if [ "${SP_RESET_OPTIMIZER_STATE:-0}" = "1" ]; then
  RESET_OPT_FLAG="--reset-optimizer-state"
fi

python method/train_shortest_path.py \
  --output-dir "$SP_H_DIR" \
  --context-type H \
  --examples "${SP_H_EXAMPLES:-240000}" \
  --epochs "${SP_H_EPOCHS:-6}" \
  --batch-size "${SP_H_BATCH_SIZE:-256}" \
  --lr "${SP_H_LR:-1e-4}" \
  --lr-scheduler "${SP_LR_SCHEDULER:-cosine}" \
  --adam-beta2 "${SP_ADAM_BETA2:-0.98}" \
  --gradient-accumulation-steps "${SP_H_GRAD_ACCUM:-1}" \
  --n-layer "${SP_LAYERS:-8}" \
  --n-embd "${SP_EMBD:-384}" \
  --n-head "${SP_HEADS:-8}" \
  --save-every "${SP_SAVE_EVERY:-1000}" \
  --max-steps "${SP_H_MAX_STEPS:-0}" \
  --resume \
  $RESET_OPT_FLAG \
  $FP16_FLAG

if [ "${SP_SKIP_RW:-0}" != "1" ]; then
  python method/train_shortest_path.py \
    --output-dir "$SP_RW_DIR" \
    --init-from "$SP_H_DIR" \
    --context-type RW \
    --examples "${SP_RW_EXAMPLES:-120000}" \
    --epochs "${SP_RW_EPOCHS:-6}" \
    --batch-size "${SP_RW_BATCH_SIZE:-128}" \
    --lr "${SP_RW_LR:-1e-5}" \
    --lr-scheduler "${SP_LR_SCHEDULER:-cosine}" \
    --adam-beta2 "${SP_ADAM_BETA2:-0.98}" \
    --gradient-accumulation-steps "${SP_RW_GRAD_ACCUM:-1}" \
    --n-layer "${SP_LAYERS:-8}" \
    --n-embd "${SP_EMBD:-384}" \
    --n-head "${SP_HEADS:-8}" \
    --save-every "${SP_SAVE_EVERY:-1000}" \
    --max-steps "${SP_RW_MAX_STEPS:-0}" \
    --resume \
    $RESET_OPT_FLAG \
    $FP16_FLAG
fi

SP_H_CHECKPOINT="$SP_H_DIR" SP_RW_CHECKPOINT="$SP_RW_DIR" bash scripts/evaluate_sp.sh
