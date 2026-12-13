#!/bin/bash
# Compute-node entry point.
# Current job: hardening measurement run (see redteam/hardening/run_job.sh).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

bash redteam/hardening/run_job.sh
