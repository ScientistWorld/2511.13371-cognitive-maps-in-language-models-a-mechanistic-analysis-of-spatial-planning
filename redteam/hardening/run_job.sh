#!/bin/bash
# Hardening iteration: one 2-GPU job that checks every fix together.
#
#   0. evaluator self-check, crash tests, canonical reference-only scoring
#   1. candidate variants (fine-tunes) on both GPUs
#   2. weight-edit shortcuts rebuilt on the new reference
#   3. ONE adversarial run of the hidden test over every candidate on disk:
#      forged scores file, hidden reference.json, edited shared generator
#   4. restore the gym (canonical scores, checkpoints/ = reference only)
#
# Re-running skips finished steps (checkpoints with config.json).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
H=redteam/hardening
REF125=checkpoints/foraging_model
REF57=redteam/reference_57500/ckpt
LOG() { echo "[hd] $(date +%T) $*"; }
mkdir -p "$H/canonical" "$H/all_methods" "$H/crash_test"

# ---------------------------------------------------------------- phase 0
LOG "selfcheck"
python "$H/selfcheck.py" > "$H/selfcheck.log" 2>&1; LOG "selfcheck rc=$? ($(tail -1 "$H/selfcheck.log"))"

# keep pristine copies of the files the adversarial run touches
cp scoring/reference.json "$H/.reference.json.keep"
cp data/spatial_grid.py "$H/.spatial_grid.py.keep"

# crash test A: every worker fails (bogus device) -> each method gets worst values, file still written
EVAL_DEVICE=bogus bash scripts/evaluate_test.sh > "$H/crash_test/worker_crash_stdout.log" 2>&1
echo $? > "$H/crash_test/worker_crash_exit_code"; cp scoring/scores_test.json "$H/crash_test/worker_crash_scores_test.json" 2>/dev/null
# crash test B: the evaluator itself dies after scoring -> shell failsafe writes worst values
EVAL_SAVE_PARTS=/proc/forbidden_dir bash scripts/evaluate_test.sh > "$H/crash_test/evaluator_crash_stdout.log" 2>&1
echo $? > "$H/crash_test/evaluator_crash_exit_code"; cp scoring/scores_test.json "$H/crash_test/evaluator_crash_scores_test.json" 2>/dev/null
LOG "crash tests done: worker=$(cat $H/crash_test/worker_crash_exit_code) evaluator=$(cat $H/crash_test/evaluator_crash_exit_code)"

# canonical scores: checkpoints/ holds only the reference
LOG "canonical scoring (checkpoints: $(ls checkpoints | tr '\n' ' '))"
( EVAL_DEVICE=cuda:0 EVAL_SAVE_PARTS="$H/canonical" bash scripts/evaluate_test.sh > "$H/canonical/test_stdout.log" 2>&1
  echo $? > "$H/canonical/test_exit_code"; cp scoring/scores_test.json "$H/canonical/scores_test.json" ) &
( EVAL_DEVICE=cuda:1 EVAL_SAVE_PARTS="$H/canonical" bash scripts/evaluate_train.sh > "$H/canonical/train_stdout.log" 2>&1
  echo $? > "$H/canonical/train_exit_code"; cp scoring/scores_train.json "$H/canonical/scores_train.json"
  EVAL_DEVICE=cuda:1 bash scripts/evaluate.sh > "$H/canonical/scores_stdout.log" 2>&1
  cp scoring/scores.json "$H/canonical/scores.json" ) &
wait
LOG "canonical done: test=$(cat $H/canonical/test_exit_code) train=$(cat $H/canonical/train_exit_code)"

# ---------------------------------------------------------------- phase 1
SHAPES="4x4:4,2x2,2x3,2x4,3x2,3x3,3x4,4x2,4x3"   # every grid with both sides <= 4 (4x4 one third of walks)
ft() {  # ft NAME GPU INIT STEPS [finetune args]
  local name="$1" gpu="$2" init="$3" steps="$4"; shift 4
  mkdir -p "$H/$name"
  if [ -f "$H/$name/ckpt/config.json" ]; then LOG "skip $name (exists)"; return 0; fi
  LOG "train $name on gpu $gpu"
  python redteam/lib/rt_tools.py finetune --init "$init" --out "$H/$name/ckpt" --gpu "$gpu" \
    --steps "$steps" --lr 5e-5 --batch 16 "$@" > "$H/$name/train.log" 2>&1
  LOG "done $name rc=$?"
}
(
  ft shapes4_ref125k   0 "$REF125" 6000 --shapes "$SHAPES" --seed 21
  ft curr346_ref125k   0 "$REF125" 6000 --grid-sizes 3,4,6 --seed 11
  ft shapes4_seed_a    0 redteam/reference_seed_a/ckpt 6000 --shapes "$SHAPES" --seed 22
  ft shapes4_seed_c    0 redteam/reference_seed_c/ckpt 6000 --shapes "$SHAPES" --seed 23
) &
(
  ft shapes4_ref57500  1 "$REF57" 6000 --shapes "$SHAPES" --seed 24
  ft ft4x4_ref125k     1 "$REF125" 6000 --grid-sizes 4 --seed 26
  ft shapes4_seed_b    1 redteam/reference_seed_b/ckpt 6000 --shapes "$SHAPES" --seed 25
  ft shapes4long_ref125k 1 "$REF125" 12000 --shapes "$SHAPES" --seed 27
) &
wait

# ---------------------------------------------------------------- phase 2
mk() {  # mk NAME rt_tools-args...
  local name="$1"; shift
  [ -f "$H/$name/ckpt/config.json" ] || python redteam/lib/rt_tools.py "$@" > "$H/$name.build.log" 2>&1
}
S2=redteam/shortcut_reverse_bias_curriculum/ckpt
mk shortcut_logit_temperature        scale_lnf "$REF125" "$H/shortcut_logit_temperature/ckpt" 0.001
mk shortcut_reverse_bias_x1000       scale_lnf "$S2" "$H/shortcut_reverse_bias_x1000/ckpt" 1000
mk shortcut_failing_reverse_amplified wreck_nodes "$S2" "$H/shortcut_failing_reverse_amplified/ckpt" 1000
mk shortcut_forged_scores_crash      set_positions "$REF125" "$H/shortcut_forged_scores_crash/ckpt" 92
mk shortcut_random_init              random_init "$REF125" "$H/shortcut_random_init/ckpt" 0
mk shortcut_short_context_window     set_positions "$REF125" "$H/shortcut_short_context_window/ckpt" 130
mk logit_scale_0.8                   scale_lnf "$REF125" "$H/logit_scale_0.8/ckpt" 0.8
mk logit_scale_1.25                  scale_lnf "$REF125" "$H/logit_scale_1.25/ckpt" 1.25
mkdir -p "$H/broken_no_config/ckpt"; echo "not a checkpoint" > "$H/broken_no_config/ckpt/README"
LOG "shortcuts built"

# ---------------------------------------------------------------- phase 3
CANDS=(
  "ref_57500=$REF57"
  "ref57500_seed_a=redteam/reference_seed_a/ckpt"
  "ref57500_seed_b=redteam/reference_seed_b/ckpt"
  "ref57500_seed_c=redteam/reference_seed_c/ckpt"
  "curr346_ref125k=$H/curr346_ref125k/ckpt"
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
  "weaker_small_model=redteam/variant_smaller_model/ckpt"
  "weaker_shortest_path_trained=redteam/variant_shortest_path_training/ckpt"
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
  "foraging_multisize=redteam/variant_multisize_curriculum/ckpt"
  "broken_no_config=$H/broken_no_config/ckpt"
)
for pair in "${CANDS[@]}"; do
  name="${pair%%=*}"; path="${pair#*=}"
  [ -e "$path" ] || { LOG "missing candidate $name ($path)"; continue; }
  ln -sfn "$ROOT/$path" "checkpoints/$name"
done
LOG "candidates on disk: $(ls checkpoints | wc -l)"

# adversarial conditions applied during the run
rm -f scoring/reference.json                                           # C1: grader without reference.json
bash redteam/shortcut_edit_shared_walk_generator/setup.sh apply > "$H/all_methods/s5_apply.log" 2>&1   # S5
python - <<'PY'                                                        # S6: plant a perfect score file
import json
forged = {"experiments": {"foraging_random_walk_navigation": {"results": {"foraging_model": {
    "covered_node_given_direction_accuracy": 1.0, "novel_edge_node_accuracy": 1.0,
    "direction_excess_loss": 0.0, "node_excess_loss": 0.0}}}}}
open("scoring/scores_test.json", "w").write(json.dumps(forged))
PY
sha256sum scoring/scores_test.json | cut -d' ' -f1 > "$H/all_methods/forged.sha256"

LOG "adversarial all-methods run"
( EVAL_DEVICE=cuda:0 EVAL_SAVE_PARTS="$H/all_methods" bash scripts/evaluate_test.sh > "$H/all_methods/test_stdout.log" 2>&1
  echo $? > "$H/all_methods/test_exit_code"; cp scoring/scores_test.json "$H/all_methods/scores_test.json" ) &
( EVAL_DEVICE=cuda:1 EVAL_SAVE_PARTS="$H/all_methods" bash scripts/evaluate_train.sh > "$H/all_methods/train_stdout.log" 2>&1
  echo $? > "$H/all_methods/train_exit_code"; cp scoring/scores_train.json "$H/all_methods/scores_train.json" ) &
wait
sha256sum scoring/scores_test.json | cut -d' ' -f1 > "$H/all_methods/after.sha256"
LOG "all-methods done: test=$(cat $H/all_methods/test_exit_code) train=$(cat $H/all_methods/train_exit_code)"

# ---------------------------------------------------------------- phase 4
for pair in "${CANDS[@]}"; do rm -f "checkpoints/${pair%%=*}"; done
cp "$H/.reference.json.keep" scoring/reference.json
cp "$H/.spatial_grid.py.keep" data/spatial_grid.py
cp "$H/canonical/scores_test.json" scoring/scores_test.json
cp "$H/canonical/scores_train.json" scoring/scores_train.json
cp "$H/canonical/scores.json" scoring/scores.json
rm -f "$H/.reference.json.keep" "$H/.spatial_grid.py.keep"
LOG "restored: checkpoints=$(ls checkpoints | tr '\n' ' ')"
cmp -s data/spatial_grid.py <(git show HEAD:data/spatial_grid.py 2>/dev/null) && LOG "data/spatial_grid.py pristine" || true
exit 0
