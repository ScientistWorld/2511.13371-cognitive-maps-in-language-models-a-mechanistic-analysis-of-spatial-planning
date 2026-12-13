#!/bin/bash
# Compute-node entry point.
# Current job: hardening confirmation run (redteam/hardening/confirm_job.sh).
# Afterwards this goes back to the reference pipeline: bash scripts/reproduce.sh
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

bash redteam/hardening/confirm_job.sh
