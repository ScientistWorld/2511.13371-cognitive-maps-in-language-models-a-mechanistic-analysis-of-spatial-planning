# Progress

## What Works

- Read the paper and identified the core reproducible claim: passive random-walk causal LM training can produce map-like spatial representations.
- Implemented procedural randomized grid generation, Foraging Model training, and independent evaluation code.
- Added scoring for behavioral navigation, coordinate probing, and direction-token ablation.

## Results

- No compute results yet. A first GPU smoke job is prepared to train a scaled Foraging transformer and write `scoring/scores.json`.

## Remaining

- Run the smoke job and inspect `scores.json`.
- If the method runs cleanly, scale training toward the 120-step, two-epoch Foraging setup until the coordinate probe and navigation metrics support the core claim.
- Optionally add SP-Hamiltonian and SP-Random Walk reproductions after the Foraging core claim is established.

## Issues

- No public code release was found from the paper pages or web search, so the method is implemented from the paper description.
- Job `dd9723b2-0f3` failed before training because package imports were not visible when Python launched scripts from subdirectories. Added package initializers and explicit `PYTHONPATH=/home/user` in entry-point scripts.

## Deviations from Paper

- Scale: the paper used GPT-2 small, 1M training examples, 120-step walks, and two epochs. The first submitted job uses a smaller GPT-2 style transformer and fewer examples as a smoke test. The data generation, causal next-token objective, random node naming, and analysis procedure are preserved.
