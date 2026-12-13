# Evaluation Targets

Methods are ranked on `scoring/scores_test.json` (hidden test), by experiment weight × metric coefficient, in each metric's better direction. `scoring/scores_train.json` is the public slice with the same protocol. Every experiment and metric below is in `scoring/reference.json` and in both scores files.

| Experiment (weight) | Metric (coefficient) | Role |
|---|---|---|
| `foraging_random_walk_navigation` (0.20) | `covered_node_given_direction_accuracy` (0.3), `novel_edge_node_accuracy` (0.2), `direction_excess_loss` (0.25, lower), `node_excess_loss` (0.25, lower) | constraint: the in-distribution 4 × 4 task the paper solves (100% node-given-direction) must be kept |
| `foraging_larger_grid_generalization` (0.20) | the same four metrics with suffix `_5x5` (0.3 / 0.2 / 0.25 / 0.25) | benefit: the paper's transfer result (98.3% on 5 × 5) |
| `foraging_held_out_grid_generalization` (0.25) | the same four metrics with suffixes `_7x7` and `_8x8` (0.15 / 0.1 / 0.125 / 0.125 each) | benefit: transfer beyond every training size; this is where the paper's method falls short and the main headroom lies |
| `foraging_coordinate_probe` (0.15) | `coordinate_r2` (1.0) | constraint: the map-like position code the paper reports (R² 0.93 at Layer 8) |
| `foraging_direction_ablation` (0.20) | `direction_ablation_consolidation_gap` (1.0) | constraint: the late-consolidation signature (≈100% at Layer 8+ vs ≈0% early) |

The excess losses keep accuracy gains honest. Overconfident, reversal-biased or wall-blind predictions are penalised even when the top-1 answer is right. Because each method gets its best logit temperature, a global temperature change cannot buy score.

The 4 × 4 accuracies and excess losses of the reference sit at or next to their bounds (1.0 / ≈0). They are constraints, not headroom. Headroom lies in the 5 × 5 and held-out excess losses and accuracies, the probe R² (0.92 of 1) and the ablation gap.
