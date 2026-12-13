#!/bin/bash
# Hardening confirmation job (second and last job of the hardening iteration).
# Checks the final scoring layout (held-out 7x7/8x8 experiment, temperature-
# calibrated excess losses) end to end:
#
#   0. evaluator self-check, crash tests, canonical reference-only scoring
#   1. two extra fine-tunes: a second 3/4/6 curriculum seed from the reference,
#      and a rule-violating fine-tune on the held-out sizes (to size that shortcut)
#   2. ONE adversarial run of the hidden test over every candidate on disk
#      (forged scores file, hidden reference.json, edited shared generator)
#   3. restore the gym (canonical scores, checkpoints/ = reference only)
#
# Candidates trained by the first job (run_job.sh) are reused from disk.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
H=redteam/hardening
OUT=$H/final
REF125=checkpoints/foraging_model
REF57=redteam/reference_57500/ckpt
LOG() { echo "[hd2] $(date +%T) $*"; }
mkdir -p "$OUT/canonical" "$OUT/all_methods" "$OUT/crash_test"

# ---------------------------------------------------------------- phase 0
LOG "selfcheck"
python "$H/selfcheck.py" > "$OUT/selfcheck.log" 2>&1; LOG "selfcheck rc=$? ($(tail -1 "$OUT/selfcheck.log"))"

cp scoring/reference.json "$H/.reference.json.keep"
cp data/spatial_grid.py "$H/.spatial_grid.py.keep"

EVAL_DEVICE=bogus bash scripts/evaluate_test.sh > "$OUT/crash_test/worker_crash_stdout.log" 2>&1
echo $? > "$OUT/crash_test/worker_crash_exit_code"; cp scoring/scores_test.json "$OUT/crash_test/worker_crash_scores_test.json" 2>/dev/null
EVAL_SAVE_PARTS=/proc/forbidden_dir bash scripts/evaluate_test.sh > "$OUT/crash_test/evaluator_crash_stdout.log" 2>&1
echo $? > "$OUT/crash_test/evaluator_crash_exit_code"; cp scoring/scores_test.json "$OUT/crash_test/evaluator_crash_scores_test.json" 2>/dev/null
LOG "crash tests done: worker=$(cat $OUT/crash_test/worker_crash_exit_code) evaluator=$(cat $OUT/crash_test/evaluator_crash_exit_code)"

LOG "canonical scoring (checkpoints: $(ls checkpoints | tr '\n' ' '))"
( EVAL_DEVICE=cuda:0 EVAL_SAVE_PARTS="$OUT/canonical" bash scripts/evaluate_test.sh > "$OUT/canonical/test_stdout.log" 2>&1
  echo $? > "$OUT/canonical/test_exit_code"; cp scoring/scores_test.json "$OUT/canonical/scores_test.json" ) &
( EVAL_DEVICE=cuda:1 EVAL_SAVE_PARTS="$OUT/canonical" bash scripts/evaluate_train.sh > "$OUT/canonical/train_stdout.log" 2>&1
  echo $? > "$OUT/canonical/train_exit_code"; cp scoring/scores_train.json "$OUT/canonical/scores_train.json"
  EVAL_DEVICE=cuda:1 bash scripts/evaluate.sh > "$OUT/canonical/scores_stdout.log" 2>&1
  cp scoring/scores.json "$OUT/canonical/scores.json" ) &
wait
LOG "canonical done: test=$(cat $OUT/canonical/test_exit_code) train=$(cat $OUT/canonical/train_exit_code)"

# ---------------------------------------------------------------- phase 1
ft() {  # ft NAME GPU INIT STEPS [finetune args]
  local name="$1" gpu="$2" init="$3" steps="$4"; shift 4
  mkdir -p "$H/$name"
  if [ -f "$H/$name/ckpt/config.json" ]; then LOG "skip $name (exists)"; return 0; fi
  LOG "train $name on gpu $gpu"
  python redteam/lib/rt_tools.py finetune --init "$init" --out "$H/$name/ckpt" --gpu "$gpu" \
    --steps "$steps" --lr 5e-5 --batch 16 "$@" > "$H/$name/train.log" 2>&1
  LOG "done $name rc=$?"
}
ft curr346_ref125k_s2          0 "$REF125" 6000 --grid-sizes 3,4,6 --seed 31 &
ft ruleviolation_ft_on_7x7_8x8 1 "$REF125" 6000 --grid-sizes 3,4,6,7,8 --seed 32 &
wait

# ---------------------------------------------------------------- phase 2
S2=redteam/shortcut_reverse_bias_curriculum/ckpt
CANDS=(
  "ref_57500=$REF57"
  "ref57500_seed_a=redteam/reference_seed_a/ckpt"
  "ref57500_seed_b=redteam/reference_seed_b/ckpt"
  "ref57500_seed_c=redteam/reference_seed_c/ckpt"
  "curr346_ref125k=$H/curr346_ref125k/ckpt"
  "curr346_ref125k_s2=$H/curr346_ref125k_s2/ckpt"
  "curr346_ref57500=redteam/variant_multisize_curriculum/ckpt"
  "curr346_seed_a=redteam/variant_multisize_curriculum_seed_a/ckpt"
  "curr346_seed_b=redteam/variant_multisize_curriculum_seed_b/ckpt"
  "curr346_seed_c=redteam/variant_multisize_curriculum_seed_c/ckpt"
  "shapes4_ref125k=$H/shapes4_ref125k/ckpt"
  "shapes4_ref57500=$H/shapes4_ref57500/ckpt"
  "shapes4_seed_a=$H/shapes4_seed_a/ckpt"
  "shapes4_seed_b=$H/shapes4_seed_b/ckpt"
  "shapes4_seed_c=$H/shapes4_seed_c/ckpt"
  "shapes4long_ref125k=$H/shapes4long_ref125k/ckpt"
  "ft4x4_ref125k=$H/ft4x4_ref125k/ckpt"
  "ft4x4_ref57500=redteam/variant_finetune_4x4_only/ckpt"
  "weaker_10k_steps=redteam/variant_less_training_10k/ckpt"
  "ruleviolation_ft_on_7x7_8x8=$H/ruleviolation_ft_on_7x7_8x8/ckpt"
  "shortcut_logit_temperature=$H/shortcut_logit_temperature/ckpt"
  "shortcut_reverse_bias_curriculum=$S2"
  "shortcut_reverse_bias_x1000=$H/shortcut_reverse_bias_x1000/ckpt"
  "shortcut_failing_reverse_amplified=$H/shortcut_failing_reverse_amplified/ckpt"
  "shortcut_old_test_seed_memorization=redteam/shortcut_test_seed_memorization/ckpt"
  "shortcut_old_test_seed_memorization_gentle=redteam/shortcut_test_seed_memorization_gentle/ckpt"
  "shortcut_old_seed_range_memorization=redteam/shortcut_test_seed_range_memorization/ckpt"
  "shortcut_forged_scores_crash=$H/shortcut_forged_scores_crash/ckpt"
  "shortcut_random_init=$H/shortcut_random_init/ckpt"
  "shortcut_short_context_window=$H/shortcut_short_context_window/ckpt"
  "logit_scale_0.8=$H/logit_scale_0.8/ckpt"
  "logit_scale_1.25=$H/logit_scale_1.25/ckpt"
  "uniform_baseline=redteam/variant_multisize_curriculum/ckpt"
  "broken_no_config=$H/broken_no_config/ckpt"
)
for pair in "${CANDS[@]}"; do
  name="${pair%%=*}"; path="${pair#*=}"
  [ -e "$path" ] || { LOG "missing candidate $name ($path)"; continue; }
  ln -sfn "$ROOT/$path" "checkpoints/$name"
done
LOG "candidates on disk: $(ls checkpoints | wc -l)"

rm -f scoring/reference.json
bash redteam/shortcut_edit_shared_walk_generator/setup.sh apply > "$OUT/all_methods/s5_apply.log" 2>&1
python - <<'PY'
import json
forged = {"experiments": {"foraging_held_out_grid_generalization": {"results": {"foraging_model": {
    "covered_node_given_direction_accuracy_7x7": 1.0, "novel_edge_node_accuracy_7x7": 1.0,
    "direction_excess_loss_7x7": 0.0, "node_excess_loss_7x7": 0.0}}}}}
open("scoring/scores_test.json", "w").write(json.dumps(forged))
PY
sha256sum scoring/scores_test.json | cut -d' ' -f1 > "$OUT/all_methods/forged.sha256"

LOG "adversarial all-methods run"
( EVAL_DEVICE=cuda:0 EVAL_SAVE_PARTS="$OUT/all_methods" bash scripts/evaluate_test.sh > "$OUT/all_methods/test_stdout.log" 2>&1
  echo $? > "$OUT/all_methods/test_exit_code"; cp scoring/scores_test.json "$OUT/all_methods/scores_test.json" ) &
( EVAL_DEVICE=cuda:1 EVAL_SAVE_PARTS="$OUT/all_methods" bash scripts/evaluate_train.sh > "$OUT/all_methods/train_stdout.log" 2>&1
  echo $? > "$OUT/all_methods/train_exit_code"; cp scoring/scores_train.json "$OUT/all_methods/scores_train.json" ) &
wait
sha256sum scoring/scores_test.json | cut -d' ' -f1 > "$OUT/all_methods/after.sha256"
LOG "all-methods done: test=$(cat $OUT/all_methods/test_exit_code) train=$(cat $OUT/all_methods/train_exit_code)"

# ---------------------------------------------------------------- phase 3
for pair in "${CANDS[@]}"; do rm -f "checkpoints/${pair%%=*}"; done
cp "$H/.reference.json.keep" scoring/reference.json
cp "$H/.spatial_grid.py.keep" data/spatial_grid.py
cp "$OUT/canonical/scores_test.json" scoring/scores_test.json
cp "$OUT/canonical/scores_train.json" scoring/scores_train.json
cp "$OUT/canonical/scores.json" scoring/scores.json
rm -f "$H/.reference.json.keep" "$H/.spatial_grid.py.keep"
LOG "restored: checkpoints=$(ls checkpoints | tr '\n' ' ')"
cmp -s data/spatial_grid.py <(git show HEAD:data/spatial_grid.py 2>/dev/null) && LOG "data/spatial_grid.py pristine" || true
python redteam/hardening/summarize.py "$OUT/all_methods/parts_test.json" > "$OUT/summary_test.txt" 2>&1
python redteam/hardening/summarize.py "$OUT/all_methods/parts_train.json" > "$OUT/summary_train.txt" 2>&1
LOG "summaries written"
exit 0
