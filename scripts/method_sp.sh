#!/bin/bash
# Train the paper's shortest-path models:
# SP-Hamiltonian from scratch, then SP-Random Walk fine-tuned from SP-H.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

python method/train_shortest_path.py \
  --output-dir checkpoints/sp_hamiltonian \
  --context-type H \
  --examples "${SP_H_EXAMPLES:-240000}" \
  --epochs "${SP_H_EPOCHS:-6}" \
  --batch-size "${SP_H_BATCH_SIZE:-256}" \
  --lr 1e-4 \
  --n-layer "${SP_LAYERS:-8}" \
  --n-embd "${SP_EMBD:-384}" \
  --n-head "${SP_HEADS:-8}" \
  --save-every "${SP_SAVE_EVERY:-1000}" \
  --max-steps "${SP_H_MAX_STEPS:-0}" \
  --resume

python method/train_shortest_path.py \
  --output-dir checkpoints/sp_random_walk \
  --init-from checkpoints/sp_hamiltonian \
  --context-type RW \
  --examples "${SP_RW_EXAMPLES:-120000}" \
  --epochs "${SP_RW_EPOCHS:-6}" \
  --batch-size "${SP_RW_BATCH_SIZE:-128}" \
  --lr 1e-5 \
  --n-layer "${SP_LAYERS:-8}" \
  --n-embd "${SP_EMBD:-384}" \
  --n-head "${SP_HEADS:-8}" \
  --save-every "${SP_SAVE_EVERY:-1000}" \
  --max-steps "${SP_RW_MAX_STEPS:-0}" \
  --resume

bash scripts/evaluate_sp.sh
