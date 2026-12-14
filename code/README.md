# Code guide

This folder holds everything that produced the results, the figures and the slide, plus a
script that reproduces the worked examples in `docs/architecture_explainer.pdf`. Run every
command from the **top folder of the project** (the one that contains `code/`, `results/`
and `figures/`), not from inside `code/`.

```sh
pip install torch numpy matplotlib python-pptx
python code/toy_examples.py                  # the PDF's toy examples, a few seconds
python code/train.py --task parity --arch state --seed 0      # one training run, about 5 min on CPU
P=4 sh code/run_all.sh                       # all 27 runs + figures, about 1.5 CPU-hours
```

## How the files fit together

```
tasks.py ──(batches)──┐
                      ├──> train.py ──> results/<task>_<arch>_s<seed>.json
models.py ──(model)───┘                         │
   │                                            v
   │                                        plot.py ──> figures/ (plots, table, summary.json)
   │                                                        │
   │                                                        v
   │                                  make_slide.py ──> state_tracking_preview_slide.pptx
   v
toy_examples.py  (uses affine_scan and PointerStack directly)
```

| File | Lines | Job |
|---|---|---|
| `models.py` | ~250 | The three architectures and their building blocks |
| `tasks.py` | ~100 | Generators for parity, S3 / S5 and Dyck-3 data |
| `train.py` | ~90 | Train one (task, architecture, seed) and evaluate it at several lengths |
| `plot.py` | ~120 | Turn all result files into the table, the two figures and `summary.json` |
| `make_slide.py` | ~250 | Build the one-slide preview in the reference deck's style |
| `run_all.sh` | 9 | Launch all 27 trainings in parallel, then `plot.py` |
| `toy_examples.py` | ~130 | Reproduce toy examples B–H from the PDF |

### Added for the notebook game

```
tasks.py (Notebook) ────────────┐
                                ├──> exp.py ──> results/notebook_game/*.json
models.py (+rnn, delta*, lstm)──┘          │    results/rnn_baselines/*.json
                                           v
make_jobs.py ──> jobs.txt ──> run_jobs.py  summarize.py ──> results/*_summary.csv
                 (or grid.slurm)           plot_notebook.py ──> figures/notebook_results.png
```

| File | Job |
|---|---|
| `tasks.py` | `Notebook(m, V)`: three notebooks of m keys → 8 values, a shuffled setup of their 3m entries, then a stream of (S3 shuffle, key) tokens. Only the stream is labelled; setup labels are `IGNORE` (−100). `Notebook.fields()` gives each token's parts for field embeddings. |
| `models.py` | `kind="rnn"`: the recurrent state with a linear layer in place of attention. `kind="deltanet"`: `DeltaNetMixer`, the DeltaNet layer (delta rule, β up to 2, short convolution, per-head RMSNorm) in place of attention. `kind="deltaproduct"`: `DeltaProductMixer`, the same with 2 delta-rule steps per token, each with its own key, value and β. Both are computed by `delta_rule_chunked`, the chunked form of the delta rule; each class's `forward_recurrent` is the token-by-token version, for checking. `LSTMModel` (2 layers, hidden 88). `FieldEmbedding` (a token = sum of its parts' vectors). `build_model(kind, ...)`. `set_scan("parallel" / "sequential" / "factored")`: three ways to compute the same recurrence; `factored` applies each Householder factor to the state directly and is the fastest on a CPU. |
| `exp.py` | Train and test one run, for any task and any of the six models (`--arch base/state/deltanet/deltaproduct/rnn/lstm`, `--embed token/fields`). Scores only labelled positions; saves accuracy per length, per stream position, and the error split. |
| `make_jobs.py`, `run_jobs.py`, `grid.slurm` | Write the 90-run job list, and run it on one machine or as a Slurm array. |
| `summarize.py`, `plot_notebook.py` | Rebuild the two summary tables and the notebook figure from the run files. |

Shape names used below: `B` batch size, `T` sequence length including the start token,
`d` model width (64), `n` state size (16), `H` attention heads (4), `d_stack` size of a
stack entry (32).

---

## `models.py`: the three architectures

All three models are the same `SeqModel` (token embedding, then 2 `Block`s, then a linear
read-out). The only thing that changes is the `kind` passed to `Block`:

| Name in the paper/slide | `kind` | What `Block` does before attention |
|---|---|---|
| Transformer | `"base"` | `z = h` |
| State-Tracking Transformer | `"state"` | `z = [h ; s]` |
| Stack + State Transformer | `"stack"` | `z = [h ; s ; r]`, plus the score bonus `λ_t m_ti` |

(`h` is the layer-normed token vector, which the PDF writes as `x_t`.) No model has
positional encodings, so nothing changes when the test sequences are longer.

### Building blocks, top to bottom

**`RMSNorm`, `MLP`.** Standard pieces. `RMSNorm` rescales the state vector so its size
stays the same at any sequence length. `MLP` is the usual 4×-wide GELU feed-forward layer.

**`CausalAttention(d_in, d, n_heads)`.** Softmax attention whose queries, keys and values
are projected from an input of width `d_in` (which grows when the state and stack entry
are concatenated) down to width `d`. `forward(z, bias=None)` takes `z` of shape
`(B, T, d_in)` and an optional additive score bias of shape `(B, H, T, T)`. The stack model
passes `λ_t m_ti` through `bias`; the other two pass nothing.

**`affine_scan(A, b)`.** Computes every state of the recurrence
`s_t = A_t s_{t-1} + b_t` (with `s_{-1} = 0`) in `log2(T)` rounds instead of a `T`-step loop.
It uses the fact that two affine steps combine into one:
`(A2, b2) ∘ (A1, b1) = (A2 A1, A2 b1 + b2)`. Each round combines every position with the
one `d` places earlier and doubles `d` (the Hillis–Steele scan). Input `A: (B, T, n, n)`,
`b: (B, T, n)`, output `s: (B, T, n)`. Toy example E checks it against a hand calculation.

**`RecurrentState(d, n_state=16, n_hh=4)`.** The state update of Architecture 1.
- `transition(x)` builds `A(x_t) = Π_j (I − β_j k_j k_jᵀ)` from `n_hh` generalized
  Householder factors. `k_j` comes from `self.k` and is normalized to length 1, and
  `β_j = 2·sigmoid(self.beta(x))` lies in (0, 2). Output shape `(B, T, n, n)`.
  Every eigenvalue is between −1 and 1, so the state cannot blow up, and `β = 2` gives a
  reflection, which is what lets the model flip a sign (parity) or swap two coordinates
  (permutations).
- `forward(x)` computes `b(x_t) = self.b(x)`, runs `affine_scan`, and returns the
  RMS-normalized states `(B, T, n)`.

**`PointerStack(d, n_state, d_stack=32, mode="soft")`.** The stack of Architecture 2.
`forward(x, s, mode)` takes the token vectors `(B, T, d)` and states `(B, T, n)` and returns
- `R: (B, T, d_stack)`, the entry read from the top of the stack at each step (`r_t`), and
- `M: (B, T, T)`, where `M[b, t, i]` is 1 if token `i` is on the stack at step `t` (`m_ti`).

It also stores the chosen operations in `self.last_actions` `(B, T, 3)` for inspection.

Inside, position 0 (the start token) is the bottom of the stack. The loop over `t`:
1. `self.ctrl` scores push / pop / no-op from `[x_t ; s_t ; r_{t-1}]` and takes a softmax.
2. The pointer is a distribution `pi` over positions. Push puts all of it on `t`. Pop
   follows the links (`prev_ptrs`, where `P[j]` is the pointer from just before token `j`
   was pushed). No-op keeps it.
3. The membership vector `m` gains `t` on a push and loses the old top on a pop.
4. `r_t = Σ_i pi[i] · u_i`, with `u_i = self.u([x_i ; s_i])` computed for all tokens up front.

`mode` controls how the operation is chosen:
- `"soft"` (used for training): mix the three outcomes by their probabilities. This is
  differentiable.
- `"hard"`: take the arg-max, which is exactly the discrete stack in the proposal.
- `"st"`: hard forward pass with straight-through gradients. It is implemented but was not
  used in the reported runs.

The controller bias starts slightly in favour of no-op. Because step `t` needs `r_{t-1}`,
this part runs as a Python loop. It is the main thing to parallelize next.

**`Block(d, n_heads, kind, ...)`.** One pre-LayerNorm layer:
```python
h = ln1(x)
if kind == "base":  z = h
if kind == "state": s = state(h);  z = cat[h, s]
if kind == "stack": s = state(h);  R, M = stack(h, s);  z = cat[h, s, R]
                    bias = lam(h) (one λ per head)  *  M
x = x + attn(z, bias)
x = x + mlp(ln2(x))
```

**`SeqModel(vocab, n_out, kind, d=64, n_heads=4, n_layers=2, **kw)`.** Embedding →
`n_layers` blocks → LayerNorm → linear head with `n_out` classes, one prediction per
position. Extra keyword arguments (`n_state`, `n_hh`, `d_stack`, `stack_mode`) go to every
`Block`. `forward(tokens, stack_mode=None)` returns logits of shape `(B, T, n_out)`.
Passing `stack_mode="hard"` at evaluation runs the arg-max stack.

**`ARCHS`.** Display names for the three `kind`s.

### Common changes

| To try | Change |
|---|---|
| A bigger or smaller state | `n_state` in `SeqModel(..., n_state=32)` (default 16) |
| More or fewer Householder factors per token | `n_hh` (default 4; a permutation of `m` items needs up to `m − 1`) |
| Addition instead of concatenation (`z = x + W_s s`) | In `Block`, add `self.ws = nn.Linear(n_state, d)`, use `z = h + self.ws(s)`, and keep `d_in = d` |
| Turn off the stack-aware attention bonus | In `Block.forward`, set `bias = None` for `kind == "stack"` |
| Train with the hard stack | `python code/train.py ... --stack_mode st` |

---

## `tasks.py`: the data

Every task produces `(x, y)` integer arrays of shape `(batch, length)`, with one label per
input token. The label at position `t` depends on the whole prefix `x_1..x_t`.

| Class | Tokens | Label at each position | Classes | Chance |
|---|---|---|---|---|
| `Parity()` | 0 / 1, start token = 2 | running parity (`cumsum % 2`) | 2 | 50% |
| `Sym(n)` | one of the `n!` permutations, start token = `n!` | running product of all permutations so far | `n!` | `1/n!` |
| `Dyck(k=3, p_open=0.5)` | 0–2 open `( [ {`, 3–5 close, start token = 6 | type of the innermost unclosed bracket, or 3 = empty | 4 | n/a |

- `Sym` precomputes a multiplication table `table[a, b]` (apply `b`, then `a`) and walks it
  in a loop over positions.
- `Dyck` runs a random walk that opens a random bracket type with probability `p_open`
  (always when the stack is empty) and otherwise closes the top bracket. So every sequence
  is a valid prefix of a balanced string, and nesting depth grows with length.
- `TASKS` maps the command-line names `parity`, `s3`, `s5`, `dyck` to constructors.
- `make_batch(task, batch, length, rng)` puts the start token in front, so `tokens` has
  shape `(batch, length + 1)` while `labels` stays `(batch, length)`. Predictions are read
  at positions `1..length`, which is why `train.py` slices the logits with `[:, 1:]`.

---

## `train.py`: one training run

```sh
python code/train.py --task s3 --arch stack --seed 1 --out results
```

| Flag | Default | Meaning |
|---|---|---|
| `--task` | required | `parity`, `s3`, `s5` or `dyck` |
| `--arch` | required | `base`, `state` or `stack` |
| `--seed` | 0 | Seeds both PyTorch and the data generator |
| `--steps` | 3000 | Training steps |
| `--batch` | 64 | Sequences per step |
| `--lr` | 1e-3 | AdamW learning rate (200 warm-up steps, then cosine decay; weight decay 0.01) |
| `--train_len` | 32 | Length of training sequences |
| `--eval_lens` | `32,64,128` | Test lengths |
| `--n_eval` | 512 | Test sequences per length |
| `--d`, `--layers` | 64, 2 | Model width and depth |
| `--stack_mode` | `soft` | How the stack runs during training (`soft`, `hard`, `st`) |
| `--threads` | 1 | PyTorch CPU threads; keep 1 when running jobs in parallel |
| `--out` | `results` | Output folder |

Every step draws a fresh batch, so there is no fixed dataset and no overfitting to a
training set. The loss is cross-entropy over all positions. Gradients are clipped at 1.0.
Every 250 steps it prints the loss and the accuracy at the training length.

After training, `evaluate()` measures per-token accuracy (every position counts) and
last-position accuracy at each test length, on fresh sequences drawn from a fixed seed
(12345), so every model is scored on the same test sequences. Stack models are then
evaluated a second time with the hard arg-max stack (`eval_hard`), on further sequences
from the same generator.

Output: `results/<task>_<arch>_s<seed>.json` with
`args` (every flag), `n_params`, `train_log` (step, loss, accuracy, time),
`eval` / `eval_hard` (`{length: {token_acc, last_acc}}`) and `train_time_s`.

---

## `plot.py`: tables and figures

```sh
python code/plot.py results figures
```
Reads every JSON in `results/`, groups runs by (task, architecture), and writes:
- `figures/summary.json`: mean, min and max over seeds at each length (the slide reads this)
- `figures/results_table.md`: the table in the README and the PDF
- `figures/accuracy_vs_length.png`: one panel per task, accuracy against test length
- `figures/length_generalization_bars.png`: accuracy at length 128 only

The colors (gray, blue, orange) and serif font match the slide.

---

## `make_slide.py`: the preview slide

```sh
python code/make_slide.py <reference deck>.pptx figures/summary.json presentation_script.txt out.pptx
```
Opens the reference deck so the theme, slide size and header band match exactly. It keeps
only the slide titled "Takeaways", deletes everything on it except the header band and
title, then builds:
- the results card with a native (editable) PowerPoint column chart filled from `summary.json`;
- the three architecture cards with their equations (subscripts written with a tiny
  markup: `x_t`, `s_{t−1}`);
- a caption whose numbers are filled in from `summary.json`;
- speaker notes taken from the script file.

The reference deck is not included in the zip, so pass its path.

---

## `run_all.sh`: every run

```sh
P=4 sh code/run_all.sh
```
Launches all 27 trainings (3 tasks × 3 architectures × seeds 0–2), `P` at a time. Logs go
to `logs/` and results to `results/`. It then calls `plot.py`. Stack runs are the slowest
(about 10 minutes each on one CPU core), and base runs the fastest (about 2 minutes).

---

## `toy_examples.py`: the PDF's worked examples

```sh
python code/toy_examples.py
```
Prints every number in toy examples B–H of `architecture_explainer.pdf`. Examples B, C, D
and G are small numpy calculations. Examples **E, F and H run the real model code**
(`affine_scan` and `PointerStack` from `models.py`), so they double as tests that the
implementation does what the PDF says.

| Example | What it shows | Code it uses | What you should see |
|---|---|---|---|
| B. Parity with a one-number state | `A(1) = −1` flips the sign, `A(0) = +1` keeps it, so the sign of `s_t` is the parity | plain Python | `s = −1, −1, +1, −1` and parity `1, 1, 0, 1` for input `1 0 1 1` |
| C. Shell game | Swaps are permutation matrices acting on a one-hot "ball" state, and order matters | numpy | Ball under cups 2, 3, 1, 2; the two orders give cups 3 and 2 |
| D. Reflection = swap | `I − 2kkᵀ` with `k = (1, −1, 0)/√2` equals the swap matrix, two swaps make a 3-cycle, and how `β` sets the eigenvalue | numpy | `equals swap 1&2: True`, eigenvalues `1, −0.5 ± 0.866i`, and `[1, 0.5, 0, −0.5, −1]` |
| E. Parallel scan | Combining affine steps pairwise as a tree gives the same state as running the loop | `affine_scan` | All four steps combine to `(−1, 0)`, and the scan prints `[1, −1, −1, 1, −1]` |
| F. Stack walk-through | A hand-set controller (push on open, pop on close) runs the real `PointerStack` on `( [ ] ( ) )` | `PointerStack`, hard mode | Top of stack `( [ ( ( (` then empty, matching the table in the PDF |
| G. Attention bonus | Adding `λ·m` to the scores moves attention onto tokens still on the stack | numpy, `M` from F | Token 1's weight rises from 18% to 44% |
| H. One soft step | With probabilities (0.1, 0.8, 0.1) the soft stack reads a blend of entries | `PointerStack`, soft mode | `r_3 = 0.8·u('(') + 0.1·u('[') + 0.1·u(']')` |

**Trying your own inputs.** Change `bits` (example B) or `moves` (example C). In example F,
change `seq` using token ids `0 1 2` = `( [ {`, `3 4 5` = `) ] }` and `6` = start token,
and keep `6` first. The controller in F is set by hand by writing directly into
`ps.ctrl.weight`: row 0 is push, row 1 pop and row 2 no-op, and the first 7 columns
read the one-hot token. In a trained model these weights are learned instead.

---

## Where each equation lives

| Equation (PDF / slide) | Code |
|---|---|
| `A(x_t) = Π_j (I − β_j k_j k_jᵀ)` | `RecurrentState.transition` |
| `s_t = A_t s_{t−1} + b_t` (parallel scan) | `affine_scan`, `RecurrentState.forward` |
| `z_t = [x_t ; s_t]` or `[x_t ; s_t ; r_t]` | `Block.forward` |
| `a_t = softmax(W_a [x_t ; s_t ; r_{t−1}])`, pointer `p_t`, links `P`, `r_t = u_{p_t}`, `m_ti` | `PointerStack.forward` |
| `e_ti = q_tᵀk_i/√d_k + λ_t m_ti` | `CausalAttention.forward` (the `bias` argument) and `Block.lam` |
