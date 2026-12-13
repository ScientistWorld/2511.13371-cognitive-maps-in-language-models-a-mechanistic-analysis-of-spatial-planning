# Evaluation Protocol

`bash scripts/evaluate_train.sh` scores every method under `checkpoints/` on the public slice and writes `scoring/scores_train.json`. `scripts/evaluate.sh` runs the same thing into `scoring/scores.json`. The hidden test (`scripts/evaluate_test.sh`) runs the same protocol on different, unseen grids and walks generated from a secret seed. The evaluators are self-contained. They never import `method/`, and they read nothing a method writes except its checkpoint.

Each method is loaded in its own process. A method scores the **worst value on every metric** if any of these happens:

- it cannot be loaded;
- it breaks a constraint in `briefing/problem.md`;
- its outputs are non-finite;
- it produces an impossible value.

If the evaluator itself crashes, the shell wrapper still writes a scores file with worst values.

## Navigation (4 × 4, 5 × 5, held-out 7 × 7 and 8 × 8)

Fresh 120-step walks: 600 on 4 × 4 and 1,000 for each other size. Every position of every walk is scored.

- `covered_node_given_direction_accuracy[_GxG]`: top-1 accuracy of the next node after a move, over all moves whose destination already appeared in the walk. Only these destinations are predictable.
- `novel_edge_node_accuracy[_GxG]`: the same accuracy, restricted to moves along an edge never traversed before in the walk. The destination is known, but only through spatial inference, not through a remembered transition.
- `direction_excess_loss[_GxG]`: mean KL divergence (nats) from the Bayes-optimal next-move distribution to the model's distribution. The Bayes observer knows the grid size and every move so far, but not the start cell, and averages over all start cells consistent with the walk. 0 is optimal.
- `node_excess_loss[_GxG]`: mean KL divergence from the Bayes-optimal next-node distribution to the model's. The ideal distribution is the known node if the destination was visited, and otherwise uniform over the names not yet seen. 0 is optimal.

Excess losses are taken at the method's best single logit temperature: inverse temperature in [1/4, 4], chosen separately per grid size and per slot type (move vs node). A global rescaling of the logits therefore neither helps nor hurts. Per-slot KL is clipped to [0, log 683]. The uncalibrated values and the chosen temperatures are reported as diagnostics.

## Coordinate probe (4 × 4)

- `coordinate_r2`: held-out R² (clipped to [0, 1]) of a ridge-regression probe from node-token hidden states at two-thirds depth (Layer 8 of 12) to the cell's (x, y). The probe is fit on 400 walks and scored on 100 other walks.

## Direction ablation (4 × 4)

1,000 rectangular loops of 4–12 moves on fresh grids. The model must name the start node after the final move, while the hidden states of all earlier move tokens are zeroed at the input of one layer.

- `direction_ablation_consolidation_gap`: mean loop-completion accuracy when ablating at Layers 8–12 minus the mean when ablating at Layers 1–2 (the layers scale to two-thirds depth for other depths). The range is [-1, 1].

## Baselines (computed on the same inputs)

- `uniform_baseline`: every move or name equally likely.
- `transition_lookup_baseline`: remembers each traversed edge in both directions and names its endpoint; otherwise guesses an unseen name. It keeps no map.
- `untrained_transformer_baseline`: a randomly initialised GPT-2 small.

## Diagnostics

The following are reported outside the scored results:
- valid-move accuracy;
- reverse-move bias by context length;
- excess loss by context length;
- the 6 × 6 navigation block;
- the probe's x/y axis cosine;
- per-layer ablation accuracy.
