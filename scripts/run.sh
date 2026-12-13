#!/bin/bash
# TEMPORARY (red-team audit job): runs every redteam/<name>/run.sh.
# The gym's own scripts/run.sh is restored from git when the audit is done.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
bash redteam/run_round2.sh
