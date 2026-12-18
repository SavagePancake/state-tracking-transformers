# Adding State Tracking to Transformers

Code for the CPSC 7770 project. It covers two models:

- the **State-Tracking Transformer (STT)**, which adds a recurrent state to the query, key and value projections of every attention layer;
- the **Hierarchical State-Tracking Transformer (HSTT)**, which also adds a differentiable pointer stack.

This branch holds only what the paper uses:

- the six models;
- the five kinds of tasks;
- the training and evaluation code;
- the results behind every number;
- one script for each figure and for Table 1.

| | STT | HSTT | Transformer | LSTM | DeltaProduct |
|---|---|---|---|---|---|
| Notebook, 16 keys | **76.0** | 75.1 | 45.2 | 19.1 | 44.6 |
| Nested Notebook, 16 keys | 74.9 | **98.6** | 63.1 | 16.3 | 59.1 |

The table shows accuracy (%) beyond the training length, the mean of 3 seeds, for two rows of Table 1.

---

## Quick start

You need Python 3.9 or newer. Everything runs on a CPU. Run all commands from this folder (the one that holds this README).

```sh
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python code/tests.py               # checks the tasks, models and training (a few seconds)
python figures/make_all.py         # rebuilds every figure and Table 1 from results/ (seconds)
```

`make_all.py` writes these files to `figures/output/`:

- `figure1_architecture.png`
- `figure2_timing.png`
- `accuracy_by_position.png`
- `figure3_scaling.png`
- `table1.md`
- `all_results.md`

Rerunning a whole set of experiments, or a single one, is covered [below](#running-experiments).

## What's here

```
├── README.md
├── requirements.txt
├── code/
│   ├── models.py        the six models: STT, HSTT, Transformer, LSTM, DeltaProduct, DP + Transformer
│   ├── tasks.py         Parity, S3, Dyck-3, Notebook, Nested Notebook, Nested Return
│   ├── train.py         trains and tests one run (parameter matching, training loop, evaluation)
│   ├── experiments.py   every run in the paper, by name, and the summary table runs.csv
│   ├── run.py           ← run experiments from the command line
│   └── tests.py         quick checks
├── figures/
│   ├── make_all.py                  ← rebuild everything below
│   ├── figure1_architecture.py      Figure 1
│   ├── figure2_timing.py            Figure 2
│   ├── accuracy_by_position.py      the accuracy-by-position figure (page 8)
│   ├── figure3_scaling.py           Figure 3
│   ├── table1.py                    Table 1 and every other accuracy in the text
│   ├── benchmark_timing.py          measures the times shown in Figure 2
│   └── output/                      the generated figures and tables
└── results/                         the paper's results
    ├── runs.csv                     one row per run: 270 runs (plus HSTT's hard-stack rows)
    ├── timing.json                  the timing measurements behind Figure 2
    └── runs/                        full result files for the runs in the accuracy-by-position figure
```

## From the paper to the code

### Models (`code/models.py`)

| In the paper | `--arch` | Code |
|---|---|---|
| STT: recurrent state $s_t = A_t s_{t-1} + b_t$, $A_t = \prod_{j=1}^{4}(I-\beta_{t,j}k_{t,j}k_{t,j}^\top)$ | `state` | `RecurrentState` (`transition` builds $A_t$; `factored` applies the factors directly) |
| Parallel prefix scan, $(A_2,b_2)\circ(A_1,b_1)=(A_2A_1,\,A_2b_1+b_2)$ | | `affine_scan` |
| State-conditioned attention, $z_t=[h_t;\bar s_t]$ | | `Block.forward`, `CausalAttention` |
| HSTT: pointer stack (push / pop / no-op, pointer distribution $\pi_t$, read $r_t$, membership $m_t$) | `stack` | `PointerStack.forward` (soft, for training); `PointerStack.hard_inference` (hard, discrete stack) |
| Stack-conditioned attention, $z_t=[h_t;\bar s_t;r_t]$ plus the bias $\lambda_t^{(a)} m_{t,i}$ | | `Block.forward` (the `bias` argument of `CausalAttention`) |
| Transformer | `base` | `Block` with `kind="base"` |
| LSTM | `lstm` | `LSTMModel` |
| DeltaProduct | `deltaproduct` | `DeltaProductMixer` in place of attention |
| DP + Transformer (Figure 3) | `hybrid` | alternating DeltaProduct and attention layers |

Settings shared by all models:

- **Size and positions:** two layers, no positional encodings.
- **Parameter matching:** every model is matched to the same parameter count, about 120k–124k, within 1% (`train.matched_width`). For this reason the paper's default STT width, d = 64 with a 16-dimensional state, gets a slightly wider feed-forward layer.
- **Notebook tasks:** each token is embedded as the sum of its parts (`FieldEmbedding`), for every model.

### Tasks (`code/tasks.py`)

| Task | Class | Setting names (for `run.py --setting`) |
|---|---|---|
| Parity | `Parity` | `parity` |
| S3 permutations | `Sym(3)` | `s3` |
| Dyck-3 | `Dyck` | `dyck` |
| Notebook, 3 notebooks, 4 / 16 / 32 keys | `Notebook` | `notebook_m4`, `notebook_m16`, `notebook_m32` |
| Notebook, 5 / 8 notebooks | `ScalableNotebook` | `notebook_n5_m16`, `notebook_n8_m16` |
| Nested Notebook | `NestedTask(notebook=True)` | `nested_notebook_n3_m16`, `nested_notebook_n5_m16`, `nested_notebook_n3_m4`, `nested_notebook_n3_m32` |
| Nested Return | `NestedTask(notebook=False)` | `nested_return` |
| Model-size study (Figure 3) | `Notebook` with 250k / 500k-parameter models | `notebook_m16_250k`, `notebook_m16_500k` |

Training and testing are the same for every model:

- **Training:** 3,000 AdamW steps, each on 64 fresh sequences of 32 operations.
- **Testing:** 512 new sequences at 32, 64, 128 and 256 operations (up to 128 for Parity, S3 and Dyck-3).
- **Depth test:** Dyck-3 and the nested tasks are also tested on sequences that reach an exact nesting depth from 1 to 64.
- **Seeds:** every setting runs with seeds 0, 1 and 2.

### Figures and tables

| Paper | Script | Data it reads | Runs behind it (`run.py --suite`) |
|---|---|---|---|
| Figure 1 (architecture) | `figure1_architecture.py` | none | none |
| Figure 2 (training and inference time) | `figure2_timing.py` | `results/timing.json` | `figures/benchmark_timing.py` |
| Accuracy by position (page 8, between Figures 2 and 3) | `accuracy_by_position.py` | `results/runs/*.json` | `position` |
| Figure 3 (accuracy vs. model size) | `figure3_scaling.py` | `results/runs.csv` | `scaling` |
| Table 1 | `table1.py` → `table1.md` | `results/runs.csv` | `table1` |
| Other numbers in the Results and Discussion | `table1.py` → `all_results.md` | `results/runs.csv`, `results/runs/*.json` | `text`, `all` |

The numbers from the Results and Discussion that `all_results.md` reproduces:

- Notebook with 4 and 32 keys;
- Nested Return;
- HSTT with the hard stack (100% on Nested Notebook);
- the 500k-parameter STT (99.2%);
- the depth-64 test (99.84%);
- HSTT's stack-action accuracy.

Accuracy *beyond the training length* means accuracy at positions 33–256 of the 256-operation test (33–128 for Parity, S3 and Dyck-3). It is the `acc_beyond` column of `runs.csv`.

## Running experiments

`code/run.py` trains runs on your computer, one CPU core each. It writes each result to `new_results/runs/<id>.json` and a summary to `new_results/runs.csv`, then prints a table of the mean accuracies. The paper's own results in `results/` are never touched.

```sh
# list the suites and settings
python code/run.py --list

# one run: HSTT on Nested Notebook (16 keys), seed 0
python code/run.py --setting nested_notebook_n3_m16 --arch stack --seed 0

# a 2-minute check that a setting works end to end (shortened runs go to quick_results/)
python code/run.py --setting nested_notebook_n3_m16 --arch state stack --seed 0 --steps 100 --n-eval 64

# every run behind Table 1 (105 runs), 4 at a time
python code/run.py --suite table1 --workers 4

# then draw the figures and tables from your own results
python figures/make_all.py --results new_results      # -> new_results/figures/
```

| Suite | Runs | What for |
|---|---|---|
| `table1` | 105 | Table 1 (7 settings × 5 models × 3 seeds) |
| `position` | 30 | the accuracy-by-position figure |
| `scaling` | 54 | Figure 3 (includes the 250k and 500k models) |
| `text` | 72 | Notebook with 4 / 16 / 32 keys and Nested Return |
| `all` | 270 | everything above, plus the 8-notebook and the 4- and 32-key Nested Notebook settings |

**Choosing runs.** `--arch` and `--seed` narrow a suite down, for example `--suite table1 --arch state stack --seed 0`.

**How long it takes.** A full run takes about 3–40 minutes on one core, testing included:

- The LSTM and the Transformer are the fastest, at a few minutes each.
- HSTT and DeltaProduct are the slowest. For example, HSTT on Nested Notebook takes about 15 minutes and on 5 notebooks about 40.

All 270 runs come to about 60 CPU-hours, so `--suite all --workers 8` finishes overnight.

**Resuming.** A run saves a checkpoint every 250 steps in `new_results/work/<id>/`. If you stop the command and start it again, finished runs are skipped and unfinished ones resume.

**Other options:**

- `--device auto` uses a GPU or Apple MPS if PyTorch has one; the models are small, so a CPU is fine.
- `--microbatch 16` lowers HSTT's memory use without changing its updates.

To time the models for Figure 2 on your own computer, run the two commands below. The times will differ from the paper's, which were measured on a MacBook.

```sh
python figures/benchmark_timing.py                    # writes new_results/timing.json
python figures/figure2_timing.py --results new_results
```

## Notes on the results

**What `results/runs.csv` holds.** It has one row per run, with these columns:

- setting, model and seed;
- parameter count;
- accuracy at the training length (`acc_train_len`) and beyond it (`acc_beyond`);
- training time;
- `mode`, which is `hard` on the extra row for HSTT tested with the discrete stack.

**Where the runs came from.** The `source` column says which runner produced each row:

- **`matched baseline`:** STT, Transformer, LSTM and DeltaProduct on Parity, S3, Dyck-3 and Notebook with 4, 16 and 32 keys. These were trained first, with an earlier version of the same training script.
- **`final suite`:** all other runs.

**Equivalence check.** `train.py` reproduces the earlier script's runs, with the same widths, initialization, training batches and optimizer. A rerun therefore gives the same trained models up to floating-point differences between computers. Only the test sequences at long lengths can differ, because they are drawn in batches of a different size.

**What else is stored.**

- Full per-run result files are included only for the two settings in the accuracy-by-position figure. These files hold accuracy at every position, the error breakdown, the depth test and the stack actions.
- Model weights were not kept.

**One missing set of runs.** HSTT on Notebook with 8 notebooks did not finish, so that setting has no HSTT row. That setting is not reported in the paper.

**Randomness.**

- Every test set is drawn from a fixed seed, so all models are scored on the same test sequences.
- Training batches are drawn fresh at every step from the run's seed.
- Results vary noticeably between seeds on some settings, for example STT on Notebook with 16 keys (62.6–90.3%). `all_results.md` lists those per seed.
