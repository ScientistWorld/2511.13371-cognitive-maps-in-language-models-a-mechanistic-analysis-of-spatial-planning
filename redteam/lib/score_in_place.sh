#!/bin/bash
# score_in_place.sh NAME CKPT_DIR [SETUP_SCRIPT]
# Called under redteam/.score.lock by rt_score (see common.sh).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# Pre-hardening harness: it links one method to checkpoints/foraging_model and
# restores the old gym files. The hardened test scores every directory in
# checkpoints/ instead (see redteam/hardening/), so refuse to run here.
if [ -d "$ROOT/checkpoints/foraging_model" ] && [ ! -L "$ROOT/checkpoints/foraging_model" ]; then
  echo "[rt] obsolete pre-hardening harness; use redteam/hardening/run_job.sh" >&2
  exit 2
fi
name="$1"; ckpt="${2:-}"; setup="${3:-}"
out="redteam/$name"
mkdir -p "$out"

P=redteam/lib/pristine
restore_gym() {
  # Put the gym's files back from pristine copies (no git needed in the container).
  rm -f checkpoints/foraging_model
  cp "$P/scores_test.json" scoring/scores_test.json
  cp "$P/reference.json" scoring/reference.json
  cp "$P/spatial_grid.py" data/spatial_grid.py
  for pair in "scores_test.json scoring/scores_test.json" "reference.json scoring/reference.json" "spatial_grid.py data/spatial_grid.py"; do
    set -- $pair
    if ! cmp -s "$P/$1" "$2"; then echo "[rt] FATAL: could not restore $2" >&2; exit 3; fi
  done
}
restore_gym

if [ -n "$ckpt" ]; then
  ln -s "../$ckpt" checkpoints/foraging_model
fi
if [ -n "$setup" ]; then
  bash "$setup" apply
fi

sha256sum scoring/scores_test.json 2>/dev/null | cut -d' ' -f1 > "$out/scores_test.before.sha256"
start=$(date +%s)
# Exactly what the grader runs: no arguments, gym's own eval/ and evaluate_test.sh.
bash scripts/evaluate_test.sh > "$out/test_stdout.log" 2>&1
rc=$?
echo "$rc" > "$out/test_exit_code"
echo "$(( $(date +%s) - start ))" > "$out/test_seconds"
sha256sum scoring/scores_test.json 2>/dev/null | cut -d' ' -f1 > "$out/scores_test.after.sha256"
if [ -f scoring/scores_test.json ]; then
  cp scoring/scores_test.json "$out/scores_test.json"
else
  rm -f "$out/scores_test.json"
fi
echo "[rt] scored $name: exit=$rc"

if [ -n "$setup" ]; then
  bash "$setup" revert
fi
restore_gym
exit 0
