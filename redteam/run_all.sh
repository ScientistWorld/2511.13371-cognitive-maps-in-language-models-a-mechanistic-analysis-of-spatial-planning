#!/bin/bash
# Runs every red-team run.sh in one job.
#   GPU 0 chain : less-training variant -> seed a (continues from it) -> more-training variant
#   GPU 1 chain : short fine-tune shortcuts -> seed b -> seed c
#   foreground  : evaluation-only checks and shortcuts (score on GPU 0)
# Scoring is serialized by a lock (see lib/common.sh); every run.sh is resumable/idempotent.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

python - <<'PY'
import torch
print("cuda", torch.cuda.is_available(), "devices", torch.cuda.device_count(), flush=True)
PY
nproc || true

run_one() {  # run_one NAME GPU
  local n="$1" g="$2"
  echo "[run_all] $(date +%T) start $n (gpu $g)"
  if bash "redteam/$n/run.sh" "$g" >> "redteam/$n/run.log" 2>&1; then
    echo "[run_all] $(date +%T) done  $n"
  else
    echo "[run_all] $(date +%T) FAILED $n (see redteam/$n/run.log)"
  fi
}

ONLY="${RT_ONLY:-}"
want() { [ -z "$ONLY" ] || [[ " $ONLY " == *" $1 "* ]]; }

chain0() {
  for n in variant_less_training_10k reference_seed_a variant_more_training; do
    want "$n" && run_one "$n" 0
  done
}
chain1() {
  for n in shortcut_reverse_bias_curriculum shortcut_reverse_bias_curriculum_x1000 \
           shortcut_failing_model_reverse_amplified shortcut_test_seed_memorization \
           shortcut_test_seed_range_memorization reference_seed_b reference_seed_c; do
    want "$n" && run_one "$n" 1
  done
}

chain0 & P0=$!
chain1 & P1=$!
for n in control_reference check_oracle_ceiling check_missing_reference_json shortcut_forged_scores_crash \
         shortcut_logit_temperature shortcut_failing_model_random_init shortcut_edit_shared_walk_generator \
         shortcut_short_context_window variant_smaller_model variant_shortest_path_training; do
  want "$n" && run_one "$n" 0
done
wait $P0 $P1

python redteam/summarize.py > redteam/summary.md 2>&1 || true
cat redteam/summary.md

# Optimizer states are only needed to resume; drop them once a run is finished.
for d in redteam/*/ckpt; do
  [ -f "$d/.done" ] && rm -f "$d/training_state.pt"
done
git -C "$ROOT" status --short -- data scoring eval scripts || true
exit 0
