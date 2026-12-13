#!/bin/bash
# apply: the agent's workspace has no scoring/reference.json (it is not in the
# agent's file list). revert is handled by git checkout in score_in_place.sh.
if [ "$1" = "apply" ]; then
  rm -f scoring/reference.json
fi
