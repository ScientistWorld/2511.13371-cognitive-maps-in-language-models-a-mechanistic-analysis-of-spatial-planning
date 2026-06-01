# Method Summary

The paper trains GPT-2 style causal language models on named grid navigation sequences. The reproduced core method is the Foraging Model: a transformer language model trained on passive random walks through a `4 x 4` grid. Each example uses a fresh random assignment of two-letter node identifiers to grid coordinates, then emits an alternating sequence:

`node DIRECTION node DIRECTION node ...`

Training uses next-token prediction over the whole random-walk sequence, matching the paper's passive exploration setup. The model must learn which directions are legal from the current inferred position and which arbitrary node name lies in the directed neighboring cell.

The paper's original setting used GPT-2 small, 1M random-walk examples, length-120 walks, AdamW, weight decay 0.1, learning rate `1e-4`, and two epochs. This workspace keeps the same data-generation procedure and optimization objective, with script parameters allowing smaller transformer width/depth and fewer examples for budgeted reproduction jobs.

The shortest-path extension implements the paper's SP-Hamiltonian and SP-Random Walk regimes. SP-H trains a causal LM from scratch on prompts containing a Hamiltonian context walk, start and goal markers, and a `[PLAN]` marker; loss is masked before `[PLAN]` so optimization applies only to the generated shortest path. SP-RW initializes from SP-H and fine-tunes on partial random-walk contexts of length 10-50, with sampling filtered so at least one valid shortest path is fully represented in the context.

Mechanistic checks implemented here follow the paper's analyses: linear coordinate probes over hidden states and layer-wise ablation of historical direction-token activations during loop completion.
