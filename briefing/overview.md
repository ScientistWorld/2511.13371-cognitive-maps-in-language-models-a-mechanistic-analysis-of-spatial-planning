# Overview

Paper: `2511.13371`, "Cognitive Maps in Language Models: A Mechanistic Analysis of Spatial Planning"

This paper studies whether transformer language models learn map-like spatial representations from navigation text. Its central contrast is that passive random-walk training can produce a reusable cognitive-map style representation, while goal-directed shortest-path training can solve its narrow task through more path-dependent heuristics.

This workspace implements the paper's Foraging Model core: GPT-style causal LM training on randomized named-grid random walks, plus behavioral navigation scoring, coordinate probing, and direction-token ablation. The reproduced near-paper checkpoint reaches the core claim on held-out randomized grids: strong legal navigation, perfect covered-node updates, high coordinate-probe R2, and late-layer ablation recovery.
