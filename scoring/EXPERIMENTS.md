# Experiment Overview

## foraging_random_walk_navigation

Checks whether a trained model can use a trajectory context from an unseen randomized grid to make legal spatial next-token predictions. The deterministic node-update metric verifies that the model learned the named adjacency structure implied by the context.

## foraging_coordinate_probe

Tests whether hidden states contain a reusable representation of absolute grid position. A high coordinate R2 with low x/y axis cosine supports the claim that the representation is map-like rather than just token memorization.

## foraging_direction_ablation

Tests whether the model remains able to complete loop trajectories when historical direction-token activations are removed at different transformer depths. Strong late-layer recovery is evidence that spatial information has been consolidated into hidden state.
