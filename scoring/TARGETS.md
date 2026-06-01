# Evaluation Targets

Optimize the `foraging_model` results in `scoring/scores.json`.

Primary targets:

- Increase `valid_direction_accuracy`, `node_given_direction_accuracy`, and `covered_node_given_direction_accuracy` in `foraging_random_walk_navigation`.
- Increase the same navigation metrics in `foraging_5x5_generalization`, which tests transfer beyond the training grid size.
- Increase `coordinate_r2` in `foraging_coordinate_probe`.
- Increase `late_direction_ablation_accuracy` in `foraging_direction_ablation`.

Constraint targets:

- Keep `reverse_bias` low in long-context navigation.
- Keep `coordinate_axis_cosine_abs` low so the probe reflects separable x/y axes rather than an entangled shortcut.
- Maintain high `covered_node_fraction`; low coverage can make covered-node accuracy look artificially easy.

Every experiment listed here has a corresponding entry in `scoring/reference.json` and appears in `scoring/scores.json` after evaluation. Shortest-path SP-H/SP-RW experiments are implemented as diagnostics but are not optimization targets because the budgeted reproduction did not reproduce the paper's primary SP metrics.
