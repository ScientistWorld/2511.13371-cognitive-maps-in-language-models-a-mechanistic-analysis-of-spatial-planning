# Evaluation
# Evaluation Protocol

The reusable evaluator loads a submitted checkpoint and scores it on procedurally generated held-out randomized grids. It does not import code from `method/`.

Metrics:

- `valid_direction_accuracy`: fraction of prompts where the top predicted direction is a legal move from the current grid location.
- `node_given_direction_accuracy`: fraction of prompts where the top predicted node matches the deterministic neighbor reached after appending a sampled legal direction.
- `reverse_bias`: logit preference for reversing the previous direction over other legal directions; lower is better when evaluating long-context map use.
- `coordinate_r2`: held-out R2 of a linear probe decoding `(x, y)` coordinates from hidden states.
- `coordinate_axis_cosine_abs`: absolute cosine similarity between learned x and y probe vectors; lower values indicate more orthogonal coordinate axes.
- `loop_completion_accuracy`: top-1 accuracy for returning to the start node after completing a rectangular loop.
- `early_direction_ablation_accuracy` and `late_direction_ablation_accuracy`: loop completion accuracy after zeroing historical direction-token states at an early or late transformer block.

The primary reproduction threshold for the core claim is not exact agreement with the paper, but a trained model must clearly exceed the deterministic-node random baseline and show non-trivial spatial coordinate decodability.
How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
