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
- `early_direction_ablation_accuracy` and `late_direction_ablation_accuracy`: loop completion accuracy after zeroing historical direction-token states at an early or late model layer. The contrast between poor early recovery and strong late recovery is the important signal.

Optional diagnostic scripts also score shortest-path outputs with exact plan accuracy, token-level plan accuracy, and goal-reaching valid-plan rate. These diagnostics are not part of the current scored gym target because the reproduced shortest-path results did not support the paper's secondary claim.

The core-claim threshold is not exact agreement with the paper. A successful reproduction must clearly exceed the deterministic-node random baseline and show non-trivial spatial coordinate decodability while preserving the paper's constraint checks.
