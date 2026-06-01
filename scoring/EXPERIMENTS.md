# Experiment Overview

## foraging_random_walk_navigation

Checks whether a trained model can use a trajectory context from an unseen randomized grid to make legal spatial next-token predictions. The deterministic node-update metric verifies that the model learned the named adjacency structure implied by the context.

## foraging_5x5_generalization

Checks whether the same next-token spatial prediction ability transfers to larger unseen grids. This experiment is included to make the gym reward general spatial learning rather than performance only on the training grid size.

## foraging_coordinate_probe

Tests whether hidden states contain a reusable representation of absolute grid position. A high coordinate R2 with low x/y axis cosine supports the claim that the representation is map-like rather than just token memorization.

## foraging_direction_ablation

Tests whether the model remains able to complete loop trajectories when historical direction-token activations are removed at different transformer depths. Strong late-layer recovery is evidence that spatial information has been consolidated into hidden state.

## sp_hamiltonian_4x4_planning

Checks whether a model trained on complete Hamiltonian context walks can generate exact shortest paths between requested start and goal nodes. This tests the paper's narrow goal-directed planning setting.

## sp_random_walk_4x4_planning

Checks whether the shortest-path model fine-tuned on partial random-walk contexts can preserve exact path generation when context is unstructured but contains enough information to solve the task.
