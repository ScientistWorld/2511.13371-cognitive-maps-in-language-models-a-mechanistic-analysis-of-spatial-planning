# Research Direction

Improve how a GPT-2-size sequence model builds a reusable spatial state from node-and-move histories, so that it predicts next moves and next nodes nearly as well as an ideal observer. The goal is to do this on worlds larger than any it was trained on, while keeping the in-distribution 4 × 4 performance, the linearly decodable position code and the late-consolidation ablation signature.

In scope: the training distribution within the allowed worlds (grid sizes and shapes up to 6 × 6, walk policies and lengths, curricula), architecture choices inside the GPT-2 family and parameter budget, optimisation, schedules, and regularisers. Auxiliary objectives are allowed if they use only the walk tokens.

Out of scope: training on grids with a side of 7 or more; coordinate or layout supervision; hand-written planners or lookup rules compiled into weights; evaluator access or modification; tuning on the hidden test. Temperature or logit-scale tweaks do not change the score.
