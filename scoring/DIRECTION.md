# Research Direction

Work within language-model spatial learning from symbolic navigation trajectories. The intended direction is to improve how transformer causal language models learn and expose reusable spatial state from exploratory grid sequences.

Valid research changes include model scale, optimizer settings, curriculum design that still uses trajectory-based exploration, shortest-path context curricula within the SP-H/SP-RW setup, tokenizer choices over the same symbolic vocabulary, and mechanistic regularizers or probes that do not leak evaluation labels.

Out-of-scope shortcuts include replacing the task with supervised coordinate labels during training, using a hand-coded planner at evaluation time, memorizing evaluation grids, or changing the evaluator to reward a different problem.
