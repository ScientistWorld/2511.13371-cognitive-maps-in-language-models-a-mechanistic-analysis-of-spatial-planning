#!/bin/bash
# Compute-node entry point for the train/test split evaluation.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
