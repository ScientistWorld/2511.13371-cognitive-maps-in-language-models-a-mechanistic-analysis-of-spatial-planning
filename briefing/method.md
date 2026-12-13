# Method Summary (the paper's Foraging Model = the reference)

A GPT-2 causal language model is trained by next-token prediction on passive random walks through a `4 x 4` grid. Each example draws a fresh random assignment of two-letter node names to cells and emits `<bos> node DIRECTION node DIRECTION ...` for 120 uniformly random legal moves. The loss covers the whole sequence.

The paper's settings, used for the reference `checkpoints/foraging_model` (`scripts/reproduce.sh`, code in `method/train_foraging.py`):
- GPT-2 small (12 layers, 768 wide, 12 heads);
- batch 16, AdamW, learning rate 1e-4, weight decay 0.1;
- 1M random-walk examples × 2 epochs = 125,000 steps.

The paper uses a custom BPE tokenizer. The gym instead uses a 683-token word-level vocabulary (one token per name and per move), giving about 86M instead of 124M parameters.

The analyses follow the paper:
- a linear probe from node-token hidden states at Layer 8 to (x, y);
- layer-wise zeroing of historical direction-token states during loop completion.

The paper's shortest-path models (SP-Hamiltonian, SP-Random-Walk) have code in `method/` (`scripts/method_sp.sh`, `scripts/evaluate_sp.sh`) but are not part of the scored gym.
