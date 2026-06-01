# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Stopping at `core_claim`: the reusable environment is packaged and the central Foraging Model claim is reproduced. Remaining extensions would implement the paper's shortest-path model comparisons, which are secondary to the minimum usable research gym.
