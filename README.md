# Overview

Paper: `2511.13371`, "Cognitive Maps in Language Models: A Mechanistic Analysis of Spatial Planning"

This paper studies whether transformer language models learn map-like spatial representations from navigation text. Its central contrast is that passive random-walk training can produce a reusable cognitive-map style representation, while goal-directed shortest-path training can solve its narrow task through more path-dependent heuristics.

This workspace implements the paper's Foraging Model core: GPT-style causal LM training on randomized named-grid random walks, plus behavioral navigation scoring, coordinate probing, and direction-token ablation. The reproduced near-paper checkpoint reaches the core claim on held-out randomized grids: strong legal navigation, perfect covered-node updates, high coordinate-probe R2, and late-layer ablation recovery.

---

# Problem Definition

Train and evaluate language models on spatial navigation in grid worlds whose nodes are arbitrary two-letter identifiers. A model receives token sequences alternating between node identifiers and cardinal direction tokens. It must infer the grid structure from trajectory context rather than memorizing fixed node names.

The core task is next-token spatial prediction: given a partial trajectory, predict a valid next movement direction and, when a direction is supplied, predict the unique next node. Evaluation also tests whether hidden states encode reusable spatial position information and whether the model can complete simple loop trajectories when selected directional information is removed.

Success is measured on newly randomized grids, so node identities are not shared between training and evaluation examples.

---

# Method Summary

The paper trains GPT-2 style causal language models on named grid navigation sequences. The reproduced core method is the Foraging Model: a transformer language model trained on passive random walks through a `4 x 4` grid. Each example uses a fresh random assignment of two-letter node identifiers to grid coordinates, then emits an alternating sequence:

`node DIRECTION node DIRECTION node ...`

Training uses next-token prediction over the whole random-walk sequence, matching the paper's passive exploration setup. The model must learn which directions are legal from the current inferred position and which arbitrary node name lies in the directed neighboring cell.

The paper's original setting used GPT-2 small, 1M random-walk examples, length-120 walks, AdamW, weight decay 0.1, learning rate `1e-4`, and two epochs. This workspace keeps the same data-generation procedure and optimization objective, with script parameters allowing smaller transformer width/depth and fewer examples for budgeted reproduction jobs.

Mechanistic checks implemented here follow the paper's analyses: linear coordinate probes over hidden states and layer-wise ablation of historical direction-token activations during loop completion.

---

# Evaluation Protocol

The reusable evaluator loads a submitted checkpoint and scores it on procedurally generated held-out randomized grids. It does not import code from `method/`.

The main navigation test uses fresh `4 x 4` grids matching training scale. A second navigation test uses fresh `5 x 5` grids to measure the paper's larger-grid generalization claim.

Metrics:

- `valid_direction_accuracy`: fraction of prompts where the top predicted direction is a legal move from the current grid location.
- `node_given_direction_accuracy`: fraction of prompts where the top predicted node matches the deterministic neighbor reached after appending a sampled legal direction.
- `covered_node_given_direction_accuracy`: next-node accuracy restricted to targets already observed in the trajectory context.
- `covered_node_fraction`: fraction of node-update prompts whose target node has already appeared in context.
- `reverse_bias`: logit preference for reversing the previous direction over other legal directions; lower is better when evaluating long-context map use.
- `coordinate_r2`: held-out R2 of a linear probe decoding `(x, y)` coordinates from hidden states.
- `coordinate_axis_cosine_abs`: absolute cosine similarity between learned x and y probe vectors; lower values indicate more orthogonal coordinate axes.
- `loop_completion_accuracy`: top-1 accuracy for returning to the start node after completing a rectangular loop.
- `early_direction_ablation_accuracy` and `late_direction_ablation_accuracy`: loop completion accuracy after zeroing historical direction-token states at an early or late transformer block.

The core-claim threshold is not exact agreement with the paper. A successful reproduction must clearly exceed the deterministic-node random baseline and show non-trivial spatial coordinate decodability while preserving the paper's constraint checks.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 13m | **GPU**: 0.5h
- **Jobs**: 6 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 08:04] - none
- Read the paper and identified the Foraging Model as the minimum core-claim target.
- Implemented randomized grid-walk data generation, GPT-style causal LM training, and independent evaluator for navigation, coordinate probing, and direction-token ablation.
- Prepared the first GPU smoke job; no method run has completed yet.

### [2026-05-29 08:13] - none
- Reviewed failed smoke job `dd9723b2-0f3`.
- Fixed package import setup; the job did not reach model training, so no milestone advance yet.

### [2026-05-29 08:23] - method_runs
- Job `a41da72b-f8e` trained a scaled Foraging transformer, saved a checkpoint, evaluated it, and passed workspace validation.
- Results were below core-claim quality, so the next job scales training substantially.

### [2026-05-29 08:45] - method_runs
- Job `4a942dec-587` improved substantially: valid direction accuracy reached 1.0 and coordinate probe R2 reached 0.844.
- Node-update and loop-completion metrics were still weak. Corrected the node-update evaluation to match next-token prediction on the held-out walk's actual next direction.

### [2026-05-29 08:55] - method_runs
- Corrected evaluation job `41418dbf-609` produced similar results: valid direction accuracy 1.0, node-update accuracy 0.334, coordinate R2 0.844, and loop completion 0.024.
- Preparing a closer-to-paper 12-layer/768-dim Foraging run on 1M examples.

### [2026-05-29 09:47] - method_runs
- Cancelled job `cb6f4381-57d` because worker drains repeatedly restarted non-resumable training.
- Added checkpoint/resume support and prepared a shorter 12-layer/768-dim run that can resume after preemption.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 6 total (3 completed, 2 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 6 total (3 completed, 2 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 1.5h
- **Jobs**: 9 total (4 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 08:04] - none
- Read the paper and identified the Foraging Model as the minimum core-claim target.
- Implemented randomized grid-walk data generation, GPT-style causal LM training, and independent evaluator for navigation, coordinate probing, and direction-token ablation.
- Prepared the first GPU smoke job; no method run has completed yet.

### [2026-05-29 08:13] - none
- Reviewed failed smoke job `dd9723b2-0f3`.
- Fixed package import setup; the job did not reach model training, so no milestone advance yet.

### [2026-05-29 08:23] - method_runs
- Job `a41da72b-f8e` trained a scaled Foraging transformer, saved a checkpoint, evaluated it, and passed workspace validation.
- Results were below core-claim quality, so the next job scales training substantially.

### [2026-05-29 08:45] - method_runs
- Job `4a942dec-587` improved substantially: valid direction accuracy reached 1.0 and coordinate probe R2 reached 0.844.
- Node-update and loop-completion metrics were still weak. Corrected the node-update evaluation to match next-token prediction on the held-out walk's actual next direction.

### [2026-05-29 08:55] - method_runs
- Corrected evaluation job `41418dbf-609` produced similar results: valid direction accuracy 1.0, node-update accuracy 0.334, coordinate R2 0.844, and loop completion 0.024.
- Preparing a closer-to-paper 12-layer/768-dim Foraging run on 1M examples.

### [2026-05-29 09:47] - method_runs
- Cancelled job `cb6f4381-57d` because worker drains repeatedly restarted non-resumable training.
- Added checkpoint/resume support and prepared a shorter 12-layer/768-dim run that can resume after preemption.

### [2026-05-31 23:30] - method_runs
- Implemented the paper's Foraging Model training procedure: GPT-2-style causal language modelling on randomized 4x4 grid random walks with regenerated two-letter node names.
- Implemented independent evaluation for legal next-step prediction, deterministic node updates, coordinate probing, and direction-token ablation without importing from `method/`.
- Earlier submitted jobs completed train-save-evaluate cycles; the method runs end-to-end, but current scores are not yet strong enough for `core_claim`.

### [2026-05-31 23:32] - method_runs
- Audited the continuation workspace from a reset start. The implementation is a real Foraging reproduction rather than a surrogate, and prior completed jobs justify restoring `method_runs`.
- Fixed deterministic resume behavior and aligned `scripts/reproduce.sh` with the near-paper training configuration.
- Resubmitting the GPT-2-small-shaped near-paper run to push from `method_runs` toward `core_claim`.

### [2026-06-01 00:35] - method_runs
- Job `2ea32abe-47d` trained the near-paper Foraging model to step 56,000 with stable loss near 1.0, then hit the scheduler's one-hour timeout before evaluation.
- Added an absolute max-step cap so the next job resumes from the checkpoint, exits cleanly around step 60,000, writes `scores.json`, and preserves resumable state for later chunks.

### [2026-06-01 01:06] - method_runs
- Job `9e496900-016` resumed the near-paper checkpoint, trained stably from step 55,000 through step 59,000, and saved a checkpoint at step 57,500 before the one-hour timeout.
- The method remains at `method_runs` until the near-paper checkpoint is evaluated. The next submission runs evaluation only so scoring is not delayed by another partial training chunk.

### [2026-06-01 01:18] - core_claim
- Job `698952ff-664` evaluated the near-paper Foraging checkpoint successfully and wrote `scoring/scores.json`.
- The trained model substantially exceeds the random node baseline, reaches perfect covered-node update accuracy, shows high coordinate decodability, and recovers loop completion after late-layer direction ablation.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 10 total (5 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 01:12] - core_claim
- Near-paper Foraging checkpoint scored above random baseline on fresh randomized grids.
- Evaluation shows legal navigation, deterministic covered-node updates, high coordinate-probe R2, and late-layer direction-ablation recovery.

### [2026-06-01 02:05] - core_claim
- Continuation audit found the method and evaluator trustworthy enough to restore `core_claim`.
- Submitting an evaluation-only job to refresh scores for the newly added `5 x 5` generalization target.

### [2026-06-01 02:17] - core_claim_plus
- Evaluation job `5290cb30-230` completed successfully and refreshed `scoring/scores.json`.
- Added-setting reproduction on `5 x 5` grids remains far above the random node baseline (`node_given_direction_accuracy` 0.847, `covered_node_given_direction_accuracy` 0.941), though below the paper's 0.983 report and with higher reverse bias.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
