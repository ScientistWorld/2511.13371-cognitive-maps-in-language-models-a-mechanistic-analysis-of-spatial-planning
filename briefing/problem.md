# Problem Definition
# Problem Definition

Train and evaluate language models on spatial navigation in grid worlds whose nodes are arbitrary two-letter identifiers. A model receives token sequences alternating between node identifiers and cardinal direction tokens. It must infer the grid structure from the sequence rather than memorizing fixed node names.

The core problem is next-token spatial prediction: given a partial trajectory, predict a valid next movement direction and, when a direction is supplied, predict the unique next node. The evaluation also tests whether hidden states encode reusable spatial position information and whether the model can complete simple loop trajectories after selected directional information is ablated.

Success is measured on newly randomized grids, so node identities are not shared between training and evaluation examples.
What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
