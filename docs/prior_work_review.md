# Prior work on the project's two ideas

Both ideas have close relatives, but they stand differently. For the running state, every ingredient exists in published work, yet I found no paper that concatenates a token-dependent, reflection-based recurrent state onto the attention input of every layer. The nearest neighbours use the same transition in a different place, or the same placement with a recurrence that cannot track state. For the stack, the core recurrence in your prototype is essentially an existing published mechanism, and a parallel stack has already appeared at ICML 2026. So idea 1 is a new combination that needs the right baselines to make its case; idea 2 should be presented as building on prior stacks rather than as new.

## Running state inside attention

### Closest: PaTH attention

The closest work is PaTH attention ([Yang 2025](https://doi.org/10.48550/arXiv.2505.16381)), published at NeurIPS 2025. It uses the same building block as your `A(x_t)`: identity-plus-rank-one Householder-like matrices `I − β_t w_t w_tᵀ`, with `w_t` computed from the token, normalized, and `β_t = 2·sigmoid(·)` in (0, 2), so negative eigenvalues are allowed for state tracking. The difference is where the product goes. PaTH puts the accumulated product of these matrices between positions j and i inside the attention logit, `q_iᵀ (Π_{s=j+1..i} H_s) k_j`, as a data-dependent replacement for RoPE; it keeps no separate state vector. Your model instead summarizes the whole prefix in one 16-number state per position and attaches it to the token. PaTH trains in parallel with a compact representation of Householder products and a FlashAttention-style kernel, beats RoPE and the Forgetting Transformer at 760M parameters, and comes with a proof that a one-layer, two-head PaTH transformer can solve an NC¹-complete problem. Its code is in the flash-linear-attention library, which makes it a practical baseline.

### Recurrence feeding attention

Placing a linear recurrence in every layer and feeding it into attention is older. Mega ([Ma 2022](https://doi.org/10.48550/arXiv.2209.10655)) runs a damped exponential moving average over the input and computes queries and keys from its output, while values come from the raw input. Its decay parameters are learned constants in (0, 1) that do not depend on the token, and its motivation is a locality bias and efficiency, evaluated on Long Range Arena, translation, language modeling, images and speech rather than state tracking. Such a recurrence has only positive, token-independent decay, so it cannot represent parity or permutations; the token-dependent reflections are what your design adds. R-Transformer ([Wang 2019](https://doi.org/10.48550/arXiv.1907.05572), not read in full) put a windowed nonlinear RNN before multi-head attention in each layer, and Hymba ([Dong 2024](https://doi.org/10.48550/arXiv.2411.13676), not read in full) runs attention heads and SSM heads in parallel inside one layer.

### Hybrids already track state

The strongest challenge to the idea's value comes from layer-wise hybrids. Olmo Hybrid ([Merrill 2026](https://doi.org/10.48550/arXiv.2604.03444)) interleaves three Gated DeltaNet layers with negative eigenvalues for every attention layer. On code-like state-tracking tasks with up to 128 swaps, both the pure recurrent model and the hybrid stay near-perfect while a transformer degrades, and removing negative eigenvalues drops the hybrid to about 36% at 128 swaps. A paper defending in-layer concatenation therefore has to beat a matched layer-wise hybrid, not only a plain transformer. A second result is a warning: in LSTM–attention hybrids, including a block with LSTM, attention and MLP in one residual unit, attention learned shortcuts that destroyed length generalization the LSTM alone achieved, and training attention only after an initial phase restored over 90% accuracy at three times the training length ([Phan 2025](https://doi.org/10.48550/arXiv.2510.00258)). The same shortcut could explain the parity seed that fell to 79% at length 128.

The transition itself comes from DeltaProduct ([Siems 2025](https://doi.org/10.48550/arXiv.2502.10297), not read in full) and the negative-eigenvalue result of [Grazzi 2024](https://doi.org/10.48550/arXiv.2411.12537) (not read in full), both of which your materials already cite.

## Stack as a next step

### Pointer-to-token stacks

Your prototype's stack recurrence matches "A Transformer with Stack Attention" ([Li 2024](https://doi.org/10.18653/v1/2024.findings-naacl.269)) almost line for line. Li et al. keep a distribution over which earlier token is the stack top: a push puts all mass on the current position, a no-op keeps the previous distribution, and a pop follows each candidate top back to the distribution that held just before it was pushed, which is your `P[j]` link. They read the top out as a weighted sum of hidden states in an extra sub-layer, where you concatenate it into Q, K and V and add an attention bias. Trained on lengths up to 40 and tested on 41 to 100, their model went from near chance to 100% on reversing a string and about 93% on stack manipulation, but barely helped on modular arithmetic and equation solving. The pop step made it sequential, at O(N²) cost.

### Other stack transformers

Stack attention ([DuSell 2023](https://doi.org/10.48550/arXiv.2310.01749), not read in full) replaces standard attention with an operator built on deterministic or nondeterministic stacks; the nondeterministic version can recognize any context-free language. Pushdown Layers ([Murty 2023](https://doi.org/10.18653/v1/2023.emnlp-main.195), not read in full) track each token's depth in a stack tape and add offsets to attention logits, which resembles your membership bias, but they learn from silver parse annotations. StackTrans ([Zhang 2025](https://doi.org/10.48550/arXiv.2507.15343), not read in full) inserts differentiable stacks of hidden states between transformer layers.

### Parallel stacks

The parallel version on your plan already exists in a related form. DeltaStack ([Nguyen 2026](https://openreview.net/forum?id=l1v359RKe0), not read in full), at ICML 2026, adds a stack to DeltaNet whose push and pop are delta-rule updates, so it trains in parallel over the sequence, and it reports beating DeltaNet and stack attention on formal languages.

## What remains open

The design space between PaTH and Mega, a per-position tracking state that feeds every attention layer, appears unclaimed in what I found, but three comparisons decide whether it is worth claiming: PaTH at matched size, a layer-wise hybrid of DeltaProduct and attention at matched size, and a delayed-attention-training control for shortcut learning. For the stack, the honest framing is "a Li-style pointer stack whose top feeds attention inputs", compared against Li 2024 and DeltaStack.

Coverage: The papers I read came to me as an automatic summary of their full text, not the text itself, so check an exact number against the paper before you reuse it. Crossref was unavailable when the citations were checked, so the arXiv DOIs were matched to arXiv's own records and their retraction status is unchecked. Preprints from the last few weeks may be missing; I can search arXiv directly if you need them.
