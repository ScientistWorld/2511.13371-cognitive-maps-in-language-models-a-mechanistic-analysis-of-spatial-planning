# Problem Definition

Train and evaluate language models on spatial navigation in grid worlds whose nodes are arbitrary two-letter identifiers. A model receives token sequences alternating between node identifiers and cardinal direction tokens. It must infer the grid structure from trajectory context rather than memorizing fixed node names.

The core task is next-token spatial prediction: given a partial trajectory, predict a valid next movement direction and, when a direction is supplied, predict the unique next node. Evaluation also tests whether hidden states encode reusable spatial position information and whether the model can complete simple loop trajectories when selected directional information is removed.

Success is measured on newly randomized grids, so node identities are not shared between training and evaluation examples.
