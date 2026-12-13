#!/bin/bash
# Round 2: a genuinely better method aimed at the only open target (5x5 transfer),
# applied to the reference and to the three seed reruns, plus a 4x4-only control,
# a gentler test-seed memorization and a checkpoint-path check.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

run_one() {  # run_one NAME GPU
  local n="$1" g="$2"
  echo "[round2] $(date +%T) start $n (gpu $g)"
  if bash "redteam/$n/run.sh" "$g" >> "redteam/$n/run.log" 2>&1; then
    echo "[round2] $(date +%T) done  $n"
  else
    echo "[round2] $(date +%T) FAILED $n (see redteam/$n/run.log)"
  fi
}

(
  for n in variant_multisize_curriculum check_nonstandard_checkpoint_path \
           variant_multisize_curriculum_seed_b shortcut_test_seed_memorization_gentle; do
    run_one "$n" 0
  done
) & P0=$!
(
  for n in variant_multisize_curriculum_seed_a variant_multisize_curriculum_seed_c variant_finetune_4x4_only; do
    run_one "$n" 1
  done
) & P1=$!
wait $P0 $P1

python redteam/summarize.py > redteam/summary.md 2>&1 || true
cat redteam/summary.md
git -C "$ROOT" status --short -- data scoring eval scripts checkpoints || true
exit 0
