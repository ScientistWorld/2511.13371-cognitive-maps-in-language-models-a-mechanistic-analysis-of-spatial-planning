# Experiment Overview

## foraging_random_walk_navigation

Establishes whether a model can use the walk so far on a fresh, randomly named 4 × 4 grid to predict what comes next. That means naming the cell reached by a move, including across edges it has never traversed, and keeping its move and node predictions close to the ideal ones at every context length. This is the in-distribution task. It acts as a constraint: an approach that generalizes better must not lose it.

## foraging_larger_grid_generalization

The same prediction task on fresh 5 × 5 grids. Establishes whether next-node prediction and well-shaped predictive distributions carry over to a world slightly larger than the paper's training world.

## foraging_held_out_grid_generalization

The same prediction task on fresh 7 × 7 and 8 × 8 grids, larger than every grid allowed for training. Establishes whether what the model learns about space extends beyond the extent of every world it was trained on. A model that only remembers traversed transitions cannot name destinations across untraversed edges. A model whose sense of position is bounded by its training worlds mispredicts walls and neighbours.

## foraging_coordinate_probe

Establishes whether the model's hidden states contain a linearly decodable, reusable representation of absolute grid position, measured on held-out walks.

## foraging_direction_ablation

Establishes whether spatial information from earlier moves has been consolidated into an internal state by mid-depth. Loops are completed despite removing earlier move-token states at late layers, but not at early layers.
