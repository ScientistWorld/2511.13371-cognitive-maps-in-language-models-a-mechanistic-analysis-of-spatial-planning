# Overview

Paper: `2511.13371`, "Cognitive Maps in Language Models: A Mechanistic Analysis of Spatial Planning".

The paper asks whether transformer language models trained only on next-token prediction over navigation text learn map-like spatial representations. Its Foraging Model is trained on passive random walks through randomly named grids. The paper reports:

- 100% next-node accuracy;
- transfer to larger 5 × 5 grids (98.3%);
- a linearly decodable coordinate system at mid-depth (R² 0.93 at Layer 8);
- ablation results showing that spatial information from earlier moves is consolidated into the hidden state by Layer 8.

This gym reproduces the Foraging Model at the paper's settings (GPT-2 small, 125k steps) as the reference, `checkpoints/foraging_model`. Methods are scored on five experiments:
- in-distribution 4 × 4 navigation;
- the paper's 5 × 5 transfer test;
- a held-out 7 × 7 / 8 × 8 transfer test (beyond every training size);
- the coordinate probe;
- the direction-ablation signature.

The reference matches the paper on 4 × 4, 5 × 5, the probe and the ablation. On the held-out sizes it falls well short of an ideal observer. That is where a better method can show itself.
