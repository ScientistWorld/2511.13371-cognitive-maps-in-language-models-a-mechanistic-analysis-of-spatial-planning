# Paper's Method
# Method Summary

The paper trains GPT-2 style causal language models on named grid navigation sequences. The reproduced core method is the Foraging Model: a transformer language model trained on passive random walks through a `4 x 4` grid. Each example uses a fresh random assignment of two-letter node identifiers to grid coordinates, then emits an alternating sequence:

`node DIRECTION node DIRECTION node ...`

Training uses next-token prediction over the whole random-walk sequence, matching the paper's passive exploration setup. The model must learn which directions are legal from the current inferred position and which arbitrary node name lies in the directed neighboring cell.

The paper's original setting used GPT-2 small, 1M random-walk examples, length-120 walks, AdamW, weight decay 0.1, learning rate `1e-4`, and two epochs. This workspace keeps the same data-generation procedure and optimization objective, with script parameters allowing smaller transformer width/depth and fewer examples for budgeted reproduction jobs.

Mechanistic checks implemented here follow the paper's analyses: linear coordinate probes over hidden states and layer-wise ablation of historical direction-token activations during loop completion.
How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
