# Scientist Constraints

Future improvements must preserve the task definition:

- Evaluate on fresh randomized node-name assignments, not fixed grids.
- Use the same token vocabulary and output format expected by `eval/evaluate_foraging.py`.
- Do not hardcode grid coordinates, evaluation seeds, or node-name mappings into submitted checkpoints or outputs.
- Do not change `eval/` to call method-specific code.
- Do not train with supervised coordinate labels or evaluator labels.
- Improvements should stay within causal language modeling on grid-token sequences unless explicitly documenting a separate method family.
- For shortest-path experiments, keep the `[PLAN]` loss mask: context and task tokens may condition the model, but only generated plan tokens are optimized and scored.

Resource scaling should be reported. Larger models or more examples are allowed, but scores should be interpreted alongside model size and training budget.

## Compliance Checklist

- [ ] Evaluation uses fresh randomized grids and node-name assignments.
- [ ] Submitted outputs are scored by the unmodified `scripts/evaluate.sh`.
- [ ] Training data contains only trajectory tokens, not coordinate labels or evaluation targets.
- [ ] Shortest-path training masks loss before `[PLAN]`.
- [ ] No evaluation seeds, node-name mappings, or grid layouts are hardcoded.
- [ ] Model size, training examples, epochs, and checkpoint used for scoring are documented.
