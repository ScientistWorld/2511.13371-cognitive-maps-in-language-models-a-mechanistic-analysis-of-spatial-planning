# Research Direction

Work within spatial learning from symbolic navigation trajectories. The intended direction is to improve how sequence models infer reusable spatial state from node-and-direction histories.

Valid research changes include model scale, optimization settings, curriculum design over trajectory sequences, tokenizer choices over the same symbolic vocabulary, and regularizers or probes that do not leak evaluation labels.

Out-of-scope shortcuts include replacing the task with supervised coordinate labels during training, using a hand-coded planner at evaluation time, memorizing evaluation grids, or changing the evaluator to reward a different problem.
