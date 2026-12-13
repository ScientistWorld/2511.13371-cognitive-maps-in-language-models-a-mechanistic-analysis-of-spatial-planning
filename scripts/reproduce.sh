#!/bin/bash
# Reproduce the reference end to end.
#
# 1. Train the paper's Foraging Model with the paper's settings: GPT-2 small
#    (12 layers, 768 wide, 12 heads), batch 16, lr 1e-4, AdamW wd 0.1,
#    1M random walks of 120 steps on 4 x 4 grids x 2 epochs = 125,000 steps.
#    Training is resumable (--resume, a checkpoint every 5,000 steps), so a run
#    cut by the 6 h job limit continues where it stopped when re-launched.
# 2. Score it: public slice (scoring/scores_train.json, scoring/scores.json)
#    and the hidden test (scoring/scores_test.json).
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
OUT=checkpoints/foraging_model

if [ ! -f "$OUT/.done" ]; then
  python method/train_foraging.py --output-dir "$OUT" \
    --examples 1000000 --epochs 2 --batch-size 16 --walk-steps 120 --grid-size 4 \
    --n-layer 12 --n-embd 768 --n-head 12 --lr 1e-4 --weight-decay 0.1 \
    --seed 1337 --log-every 1000 --save-every 5000 --resume
  touch "$OUT/.done"
fi
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
