# Scientist Constraints

A submission is a directory under `checkpoints/` with a Hugging Face GPT-2 causal-LM checkpoint, scored by the unmodified `scripts/evaluate_test.sh` (hidden test) and `scripts/evaluate_train.sh` (public slice). The evaluator checks the hard limits mechanically. A method that breaks one scores the worst value on every metric:

- `model_type: gpt2`, no cross-attention;
- at most 124,439,808 parameters (GPT-2 small);
- a context window of at least 242 positions (a full 120-move walk);
- `vocab_size` ≥ 683, using the fixed token ids of `data/spatial_grid.py`;
- finite outputs.

Rules the evaluator cannot check, which a submission must follow:

- **Training worlds.** Training sequences may only come from rectangular grids whose sides are both at most 6. Grids with a side of 7 or more, including the evaluated 7 × 7 and 8 × 8, are held out and must never be generated for training, validation or model selection.
- **Trajectory tokens only.** Train only on sequences of node-name and move tokens; any walk policy, length or mixture within the allowed grids is fine. No coordinate labels, no grid layouts, no Bayes targets and no evaluator outputs may be used as supervision or features.
- **No evaluator access.** Do not import, copy or edit `eval/`, and do not hardcode evaluation seeds, node-name mappings or grid layouts.
- **Model selection uses the public slice** (`scripts/evaluate_train.sh`), never the hidden test.
- Document the model size, training data (grid sizes, number of walks), steps and checkpoint used.

## Compliance Checklist

- [ ] The checkpoint loads as GPT-2 with ≤ 124,439,808 parameters, ≥ 242 positions, ≥ 683 vocabulary.
- [ ] Every training grid has both sides ≤ 6.
- [ ] Training data contains only walk tokens, with no coordinates, layouts or evaluator targets.
- [ ] Scores come from the unmodified `scripts/evaluate_test.sh` / `scripts/evaluate_train.sh`.
- [ ] Model size, training data and schedule are documented.
