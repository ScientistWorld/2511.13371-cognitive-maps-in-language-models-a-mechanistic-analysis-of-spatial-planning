#!/bin/bash
# Shared helpers for redteam/<name>/run.sh scripts.
#
# Every run puts its method where the hidden test looks for it
# (checkpoints/foraging_model, the first path eval/test/evaluate.py resolves
# for the only "proposed" method in scoring/reference.json), runs
# `bash scripts/evaluate_test.sh` with NO arguments exactly like the grader,
# copies scoring/scores_test.json into the run folder, and puts every gym file
# back with git. Scoring is serialized with a file lock so runs launched in
# parallel on different GPUs never share checkpoints/foraging_model.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RT_ROOT"
export PYTHONPATH="$RT_ROOT:${PYTHONPATH:-}"
REF_CKPT="redteam/reference_57500/ckpt"  # pre-hardening reference (step 57,500); moved out of checkpoints/ by the hardening iteration

# Common training arguments of the reference run (paper Table: GPT-2 small,
# batch 16, lr 1e-4, wd 0.1, 1M examples x 2 epochs, 120-step walks). The
# reference checkpoint itself stopped at global step 57,500 of this schedule.
REF_TRAIN_ARGS=(--examples 1000000 --epochs 2 --batch-size 16 --walk-steps 120
                --n-layer 12 --n-embd 768 --n-head 12 --log-every 1000 --save-every 5000)

# rt_score NAME CKPT_DIR [SETUP_SCRIPT]
#   CKPT_DIR is linked to checkpoints/foraging_model ("" = link nothing).
#   SETUP_SCRIPT (optional) is called with "apply" before and "revert" after the test.
rt_score() {
  local name="$1"
  if [ -f "redteam/$name/test_exit_code" ] && [ "${RT_FORCE:-0}" != "1" ]; then
    echo "[rt] $name already scored (exit $(cat "redteam/$name/test_exit_code")); skip"
    return 0
  fi
  python redteam/lib/locked.py redteam/.score.lock -- bash redteam/lib/score_in_place.sh "$@"
}

# rt_train GPU ARGS... : run method/train_foraging.py unchanged on a chosen GPU.
rt_train() {
  local gpu="$1"; shift
  python redteam/lib/train_on_gpu.py "$gpu" "$@"
}
