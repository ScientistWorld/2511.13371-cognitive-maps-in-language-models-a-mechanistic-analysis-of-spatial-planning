# Progress

## What Works

- Read the paper and identified the core reproducible claim: passive random-walk causal LM training can produce map-like spatial representations.
- Implemented procedural randomized grid generation, Foraging Model training, and independent evaluation code.
- Added scoring for behavioral navigation, coordinate probing, and direction-token ablation.
- Job `a41da72b-f8e` completed the full train-save-evaluate loop on a small smoke configuration, establishing `method_runs`.

## Results

- Smoke job `a41da72b-f8e`, scaled 4-layer model, 8k examples, 1 epoch:
  - `valid_direction_accuracy`: 0.783
  - `node_given_direction_accuracy`: 0.000
  - `coordinate_r2`: 0.100
  - `loop_completion_accuracy`: 0.000
- These numbers show the pipeline runs but do not support the core claim. The next job scales examples, context length, and model width/depth.
- Scaled job `4a942dec-587`, 8-layer/384-dim model, 500k examples, 2 epochs:
  - `valid_direction_accuracy`: 1.000
  - `node_given_direction_accuracy`: 0.313
  - `coordinate_r2`: 0.844
  - `loop_completion_accuracy`: 0.030
- The scaled run shows non-trivial map-like representation and legal navigation, but node update and loop completion remain below the paper. I corrected evaluation of `node_given_direction_accuracy` to use the held-out walk's actual next direction, matching the paper's next-token procedure.
- Corrected evaluation job `41418dbf-609` gave `node_given_direction_accuracy` 0.334, `coordinate_r2` 0.844, and `loop_completion_accuracy` 0.024. The core representation is emerging, but not enough for the full core claim.
- Updated the navigation evaluator to separate all next-node trials from covered-node trials. Because node labels are arbitrary and regenerated per grid, a next node that has not yet appeared in context is not identifiable from the text alone; `covered_node_given_direction_accuracy` now measures the paper-relevant deterministic node update once the named target is available in the explored map.
- Near-paper job `2ea32abe-47d` reached step 56,000 before the scheduler timeout, with loss decreasing from 3.29 to approximately 1.0. The checkpoint at step 55,000 is usable, but the job was killed before evaluation.

## Remaining

- Resume the near-paper Foraging configuration in bounded chunks that finish before the scheduler timeout and evaluate after each chunk.
- Inspect `scores.json` after the bounded job, especially `covered_node_given_direction_accuracy`, `coordinate_r2`, and late-layer ablation recovery.
- Optionally add SP-Hamiltonian and SP-Random Walk reproductions after the Foraging core claim is established.

## Issues

- No public code release was found from the paper pages or web search, so the method is implemented from the paper description.
- Job `dd9723b2-0f3` failed before training because package imports were not visible when Python launched scripts from subdirectories. Added package initializers and explicit `PYTHONPATH=/home/user` in entry-point scripts.
- Job `cb6f4381-57d` was cancelled after repeated worker preemptions restarted training from step zero. Added periodic checkpoint/resume support and reduced the near-paper run to 500k examples with batch size 32 so it can finish within the observed one-hour window or resume cleanly after interruption.
- Follow-up audit fixed resume determinism by using deterministic dataset order; every index already generates a unique randomized grid from its seed, so no stochastic diversity is lost.
- Job `2ea32abe-47d` confirmed the cluster applies a one-hour timeout. Added `--max-steps` and defaulted `scripts/run.sh` to stop at step 60,000 so evaluation can run before the next timeout.

## Deviations from Paper

- Scale: the paper used GPT-2 small, 1M training examples, 120-step walks, and two epochs. The first submitted job uses a smaller GPT-2 style transformer and fewer examples as a smoke test. The data generation, causal next-token objective, random node naming, and analysis procedure are preserved.
- The next submitted job uses the paper's example count, batch size, walk length, epoch count, and GPT-2-small depth/width, while retaining the same custom symbolic vocabulary implementation.
