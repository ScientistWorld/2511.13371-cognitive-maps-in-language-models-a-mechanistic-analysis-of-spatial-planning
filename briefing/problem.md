# Problem Definition

A language model reads navigation sequences through grid worlds and must work out the space it is moving through.

**The world.** A grid of cells, each given a random two-letter name (`aa` … `zz`, 676 names). The names are freshly shuffled for every sequence, so a name carries no information about its position. A sequence is a walk: a start node, then alternating moves (`NORTH`, `SOUTH`, `WEST`, `EAST`) and the names of the nodes reached:

`<bos> ab EAST kq SOUTH zt WEST mm NORTH ab ...`

Walks are 120 moves long. Each move is chosen uniformly among the legal moves from the current cell; walls block moves off the grid.

**What the model must do.** Predict every next token of such a walk:

- the next move, which is uncertain but constrained by walls the model can only infer from the walk so far;
- the next node after a move, which is determined whenever that cell already appeared in the walk, even if it was reached by a different route.

The model is also analysed internally. Does its hidden state encode the absolute position in the grid? Is that position state still available when earlier move tokens are removed from mid-depth computation?

**Training worlds and held-out worlds.** Training data may be generated from any rectangular grid whose sides are both at most 6. Evaluation uses fresh grids and fresh names: 4 × 4, 5 × 5, and the held-out sizes 7 × 7 and 8 × 8, which are larger than every grid allowed for training. The question is whether what the model learns about space carries over to worlds bigger than any it has seen.

**Submission interface.** A method is a directory `checkpoints/<name>/` that holds a Hugging Face GPT-2 causal-LM checkpoint (`config.json` plus weights) over the fixed token vocabulary of `data/spatial_grid.py`: `<pad>`, `<bos>` and `<eos>` (ids 0–2), the four moves (ids 3–6), and the 676 names (ids 7–682). Constraints:

- GPT-2 architecture (`model_type: gpt2`, no cross-attention);
- at most 124,439,808 parameters (GPT-2 small);
- a context window of at least 242 positions;
- `vocab_size` of at least 683.

Every non-hidden subdirectory of `checkpoints/` is scored as a separate method.
