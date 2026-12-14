# The notebook game: State-Tracking Transformer vs a transformer, DeltaNet, DeltaProduct, an LSTM and its recurrence alone

**Short answer to the reviewers' question.** On parity, S3 and Dyck the transformer is not needed: an LSTM, and our recurrence on its own without attention, match or beat the State-Tracking Transformer (the LSTM gets 100.0% on parity and on S3 at length 128). The notebook game needs both parts. At m = 4 and m = 16 keys per notebook, only the State-Tracking Transformer plays it: 100.0% at the training length, in all 3 seeds. The plain transformer finds the key but can't tell which notebook is on top, so it stops at the 45.3% that this allows. DeltaNet and DeltaProduct, recurrent models with a matrix memory, do exactly the same: perfect lookups, no tracking, even though DeltaProduct tracks S3 perfectly when that is the whole task. Both small RNNs fall further behind as the notebooks grow (21.6% and 20.4% at m = 16). At m = 32, our model escaped the same plateau within the 3,000-step budget in only one of three seeds. Given 10,000 steps, one run reached 100%.

## What was run

**The task.** There are three notebooks, each mapping keys 0 to m−1 to values 0 to 7, drawn fresh for every sequence. The sequence opens with their 3m entries ("notebook j, key k, value v", one token each) in random order. Then comes a stream of tokens, each holding a shuffle of the three-notebook stack (one of the 6 permutations, as in the S3 task) and a key. The label of each stream token is that key's value in whichever notebook is now on top. Only stream positions are scored. Answering needs both things at once: tracking the stack (S3 state tracking) and recalling an entry from the setup.

**Two useful levels.** Chance is 12.5% (1 in 8 values). A model that finds the key in all three notebooks but doesn't know which is on top does best by picking the most common of the three values. That scores 45.3% (worked out exactly, not fitted). Every error it makes takes a value from the wrong notebook.

**The models.** All six use width 64 and 2 layers, with no positional encoding.

| Model | What it is | Parameters (notebook, m = 16) | Parameters (parity) |
|---|---|---|---|
| State-Tracking Transformer (ours) | running state concatenated before Q, K, V (`kind="state"` in `code/models.py`) | 119,952 | 117,130 |
| Transformer | the same blocks without the state | 102,856 | 100,034 |
| DeltaNet | the transformer's blocks with attention replaced by the delta rule (Yang et al. 2024): per head a 16 × 16 memory, S ← S + β (v − S k) kᵀ, read as S q; β up to 2 so it can flip (Grazzi et al. 2025); short convolution on q, k, v (`kind="deltanet"`) | 104,944 | 102,122 |
| DeltaProduct | DeltaNet with 2 delta-rule steps per token, each with its own key, value and β (Siems et al. 2025), so each token's update is a product of 2 factors (`kind="deltaproduct"`) | 122,872 | 120,050 |
| Recurrence only (no attention) | our recurrent state, but [x ; s] goes through a linear layer instead of attention | 91,280 | 88,458 |
| LSTM | 2-layer LSTM, hidden size 88, chosen to match our model's size | 120,376 | 117,410 |

**Training and testing.** The settings are those of the earlier runs: 3,000 AdamW steps, batch 64, learning rate 1e-3 with 200 warm-up steps and cosine decay, training streams of 32 shuffles, and 3 seeds. Each trained model was tested on 512 new sequences at stream lengths 32, 64, 128 and 256. Each length has its own fixed test seed, shared by all models. The notebook grid used m = 4, 16 and 32 with 8 values per key. Parity, S3 and Dyck were rerun only for the two RNNs, DeltaNet and DeltaProduct. The transformer and State-Tracking Transformer numbers for those tasks are the earlier runs in `results/*.json`.

**Changes from the plan.**
1. *Field embeddings.* In the pilot (m = 8, one seed), each token had its own vector. There, our model and the transformer both stayed at the 45.3% level for all 3,000 steps (45.6% and 46.1%). Starting the state near "keep" (beta bias −3) didn't help (45.2%). With 10,000 steps, our model did break out, but its accuracy at length 32 first passed 90% only at step 6000. In the grid, a token is instead embedded as the sum of one vector per part (notebook, key and value; or shuffle and key; the key table is shared). With that, our model passed 90% by step 1000 in the same setting. All six models use field embeddings in the grid, so the comparison is unchanged.
2. *Step-by-step recurrence.* The state is computed one token at a time, applying each Householder factor directly (H s = s − β k (kᵀs)), instead of with the parallel scan. The states are the same: the maximum difference from the scan is 3e-15 in float64, and 6e-7 in the logits in float32. On a 2-core CPU it is 2.6–3 times faster. The earlier runs (`code/train.py`) used the scan, which is still the default in `code/models.py`; `code/exp.py` uses the step-by-step form unless given `--scan parallel`.
3. *One extra run.* Our model at m = 32, seed 0, with 10,000 steps, because two of three seeds hadn't escaped the 45% level in 3,000 steps.
4. *DeltaNet and DeltaProduct, added afterwards.* Same settings and field embeddings as the others. Both are computed in DeltaNet's standard chunked form (16 tokens at a time, via two triangular solves); DeltaProduct is run as DeltaNet on a sequence twice as long, reading the output after each token's second step. Both match the token-by-token formulas to within 7e-15 in float64.

Everything ran on a 2-core cloud machine, one thread per run.

## Results

### The notebook game

![Accuracy against stream length on the notebook game](../figures/notebook_results.png)

Accuracy on the notebook game against stream length, for m = 4, 16 and 32 keys per notebook. Each model was trained on streams of 32 shuffles for 3,000 steps, with 3 seeds, and tested on 512 sequences per length. Thick lines show the mean over seeds; thin lines show each seed. The dashed line (45.3%) is what a model gets if it finds the key in all three notebooks without knowing which is on top. The dotted line is chance (12.5%).

| m | Model | Length 32 (trained) | 64 | 128 | 256 |
|---|---|---|---|---|---|
| 4 | State-Tracking Transformer (ours) | 100.0 | 100.0 | 99.9 | 89.4 (77.0–97.1) |
| 4 | Transformer | 47.1 | 46.0 | 44.9 | 45.4 |
| 4 | DeltaNet | 46.1 | 45.5 | 44.7 | 45.2 |
| 4 | DeltaProduct | 46.1 | 45.5 | 44.8 | 45.2 |
| 4 | Recurrence only (no attention) | 41.7 (41.1–42.2) | 40.8 (40.2–41.3) | 39.0 | 34.0 (32.4–35.7) |
| 4 | LSTM | 39.7 (32.4–45.3) | 39.5 (32.0–44.7) | 38.5 (31.0–44.0) | 37.2 (28.0–44.6) |
| 16 | State-Tracking Transformer (ours) | 100.0 | 100.0 | 99.6 (98.8–100.0) | 88.0 (76.0–98.4) |
| 16 | Transformer | 46.9 | 46.3 | 45.6 | 45.3 |
| 16 | DeltaNet | 45.9 | 45.9 | 45.3 | 45.1 |
| 16 | DeltaProduct | 46.0 | 45.8 | 45.2 | 44.6 (43.8–45.1) |
| 16 | Recurrence only (no attention) | 21.6 (20.4–24.0) | 21.1 (20.1–23.0) | 20.4 (20.1–21.2) | 19.4 |
| 16 | LSTM | 20.4 | 20.1 | 20.0 | 18.6 (17.9–19.5) |
| 32 | State-Tracking Transformer (ours) | 71.5 (46.1–99.9) | 67.6 (46.1–96.7) | 56.5 (45.7–71.8) | 49.9 (45.4–56.9) |
| 32 | Transformer | 45.7 | 45.7 | 45.4 | 45.7 |
| 32 | DeltaNet | 38.9 (36.1–43.1) | 38.6 (35.6–43.7) | 38.7 (35.6–43.9) | 38.5 (35.7–43.7) |
| 32 | DeltaProduct | 28.0 (18.3–36.2) | 27.7 (18.5–36.2) | 27.6 (18.4–36.0) | 27.6 (18.3–35.9) |
| 32 | Recurrence only (no attention) | 17.8 | 17.8 | 17.6 | 17.3 |
| 32 | LSTM | 15.7 (14.8–16.9) | 15.6 (14.7–16.7) | 14.7 (13.9–15.3) | 13.8 (13.1–14.6) |

Accuracy in %, mean over 3 seeds, with the range over seeds where it is wider than 1 point. The table's rows are in

[`results/notebook_summary.csv`](../results/notebook_summary.csv)

- **Ours plays the game at m = 4 and m = 16.** It gets 100% at the training length in every seed, and stays at or above 98.8% up to 4 times that length. At 8 times the training length (256) it falls to 89.4 (77.0–97.1)% and 88.0 (76.0–98.4)%.
- **The transformer is stuck where tracking would start to matter,** at 44.9–47.1% for every m and every length. That is the 45.3% level.
- **DeltaNet behaves like the transformer:** 44.7–46.3% at m = 4 and 16, for every length and seed. At m = 32 it drops to 38.9% at the training length, below the 45.3% level, because its memory starts to lose entries (see the error split). It doesn't even use the shuffle in the current token: at the first stream position, where that shuffle alone decides the top notebook, it scores 47.5% at m = 4, against the transformer's 82.5%.
- **DeltaProduct is no better:** 43.8–46.3% at m = 4 and 16, for every length and seed, although it learns S3 on its own (below). At m = 32 it falls to 28.0% at the training length (18.3–36.2% by seed), also below the 45.3% level.
- **Both RNNs lose ground as the notebooks grow.** At m = 4 they reach 41.7 (41.1–42.2)% and 39.7 (32.4–45.3)%. At m = 32 they get 17.8% and 15.7 (14.8–16.9)%, close to chance.
- **At m = 32, ours depends on the seed:** 46.1, 99.9, 68.4% at length 32 for seeds 0, 1 and 2. Seed 1 escaped the plateau. Seed 2 had started to escape: 45% on the training check at step 2,000, 68% at the end. With 10,000 steps, seed 0 passed 90% at step 2000 and scored 100.0, 100.0, 95.5 and 71.0% at lengths 32, 64, 128 and 256.

### Where the errors come from

The split counts only lookups whose key has three different values in the three notebooks, so that every answer can be traced to its source. At stream length 256:

| m | Model | Right | Wrong notebook | Another value |
|---|---|---|---|---|
| 4 | State-Tracking Transformer (ours) | 87.8 | 12.2 | 0.0 |
| 4 | Transformer | 33.6 | 66.4 | 0.0 |
| 4 | DeltaNet | 33.3 | 66.7 | 0.0 |
| 4 | DeltaProduct | 33.2 | 66.8 | 0.0 |
| 4 | Recurrence only (no attention) | 27.8 | 55.7 | 16.5 |
| 4 | LSTM | 27.7 | 55.3 | 17.0 |
| 16 | State-Tracking Transformer (ours) | 86.1 | 13.9 | 0.0 |
| 16 | Transformer | 33.5 | 66.5 | 0.0 |
| 16 | DeltaNet | 33.3 | 66.6 | 0.1 |
| 16 | DeltaProduct | 33.2 | 66.7 | 0.1 |
| 16 | Recurrence only (no attention) | 17.0 | 33.8 | 49.1 |
| 16 | LSTM | 16.5 | 33.0 | 50.5 |
| 32 | State-Tracking Transformer (ours) | 40.7 | 59.3 | 0.0 |
| 32 | Transformer | 33.7 | 66.3 | 0.0 |
| 32 | DeltaNet | 28.1 | 56.6 | 15.3 |
| 32 | DeltaProduct | 21.5 | 43.0 | 35.4 |
| 32 | Recurrence only (no attention) | 15.6 | 31.3 | 53.1 |
| 32 | LSTM | 13.4 | 26.9 | 59.7 |

Percent of those lookups, mean over 3 seeds. The rows are in

[`results/notebook_summary.csv`](../results/notebook_summary.csv)

- **The transformer never answers with a value outside the three notebooks.** Every one of its errors is the right key in the wrong notebook. Its lookup is perfect and its tracking absent.
- **DeltaNet's errors look the same at m = 4 and 16** (0.0–0.1% other values): its matrix memory stores the notebooks, but it doesn't track the stack. At m = 32, 15.3% of its answers are values from no notebook, so 3 × 32 = 96 entries are more than it holds reliably.
- **DeltaProduct's split matches DeltaNet's at m = 4 and 16** (0.0–0.1% other values). At m = 32 it loses more entries: 35.4% of its answers are values from no notebook.
- **Our model's errors at long lengths are also all wrong-notebook errors.** It loses track of the stack over long streams; its lookup never fails.
- **The RNNs' errors are mostly values from no notebook at all** at m = 16 and 32: that's 49–60% of their answers. They can't hold the notebooks.

### Parity, S3 and Dyck, with the recurrent baselines added

| Task | Model | Length 32 (trained) | 64 | 128 |
|---|---|---|---|---|
| Parity | State-Tracking Transformer (ours) | 100.0 | 99.7 | 88.5 (78.8–100.0) |
| Parity | Transformer | 96.1 (93.6–98.2) | 74.6 (72.2–77.1) | 62.1 (61.3–63.2) |
| Parity | DeltaNet | 100.0 | 100.0 | 98.0 (96.1–100.0) |
| Parity | DeltaProduct | 100.0 | 100.0 | 99.1 (98.2–99.6) |
| Parity | Recurrence only (no attention) | 100.0 | 100.0 | 96.2 (94.7–97.5) |
| Parity | LSTM | 100.0 | 100.0 | 100.0 |
| S3 | State-Tracking Transformer (ours) | 100.0 | 100.0 | 98.7 (96.2–99.9) |
| S3 | Transformer | 37.6 (35.1–39.3) | 27.2 (26.0–27.9) | 21.9 |
| S3 | DeltaNet | 67.8 (53.5–87.9) | 54.8 (43.5–72.7) | 44.7 (37.7–56.0) |
| S3 | DeltaProduct | 100.0 | 100.0 | 97.5 (94.4–99.8) |
| S3 | Recurrence only (no attention) | 100.0 | 100.0 | 99.8 |
| S3 | LSTM | 100.0 | 100.0 | 100.0 |
| Dyck | State-Tracking Transformer (ours) | 100.0 | 99.7 | 97.9 |
| Dyck | Transformer | 99.9 | 98.1 | 92.0 (90.5–93.4) |
| Dyck | DeltaNet | 99.9 | 99.1 | 96.3 |
| Dyck | DeltaProduct | 99.9 | 99.0 | 96.3 |
| Dyck | Recurrence only (no attention) | 100.0 | 99.7 | 98.2 |
| Dyck | LSTM | 100.0 | 99.4 | 97.5 |

Accuracy in %, mean over 3 seeds, with the range over seeds where it is wider than 1 point. The transformer and State-Tracking Transformer rows are the earlier runs (`results/*.json`); the DeltaNet and two RNN rows are new. The table's rows are in

[`results/earlier_tasks_summary.csv`](../results/earlier_tasks_summary.csv)

On these three tasks the RNNs are as good as our model or better. The LSTM is the best of the six on parity and S3. DeltaNet does well on parity (98.0% at length 128) and Dyck (96.3%) but not on S3 (67.8% even at the training length). That fits what its update can do: one factor I − β k kᵀ per token can be a reflection, which swaps two items, but a rotation of three items needs two. Our model uses four factors per token; DeltaProduct, with two, gets 100.0% on S3 at the training length and 97.5% at length 128, which bears this out. That limit also holds DeltaNet back on the notebook game, whose shuffles are the same six rearrangements as S3. But DeltaProduct shows it isn't the whole story: it can track S3 alone and store the notebooks alone, yet within 3,000 steps it doesn't learn to do both at once.

## What this says about the reviewers' question

The reviewers were right about the earlier tasks. Parity, S3 and Dyck are state-tracking tasks with no recall, and a recurrent network solves them without attention. The notebook game separates the two abilities. Attention without a running state (the transformer) gets the recall but not the tracking. A small fixed-size state without attention (both RNNs) gets neither once the notebooks hold more than a few entries. DeltaNet's and DeltaProduct's matrix memories get the recall up to m = 16, but not the tracking, even though DeltaProduct tracks S3 perfectly when that is the whole task. The State-Tracking Transformer, which has both, is the only one of the six that solves the game, at m = 4 and 16 in every seed. So for a task that needs both, the transformer part is what makes recall possible, and the running state is what makes tracking possible.

## Limitations

- **m = 32 is not settled.** Within the planned budget, our model escaped the plateau in one seed of three. One longer run succeeded, but that is a single seed, and the other models were not given 10,000 steps.
- **The field embeddings were chosen after the pilot.** With one vector per token, our model still learned the game at m = 8, but it needed about twice the 3,000-step budget.
- **Length generalization is limited.** At 8 times the training length, our model loses track of the stack in a share of the lookups (12–14% wrong-notebook answers at m = 4 and 16).
- **The RNNs are small.** The LSTM has 88 hidden units and the recurrence 16 state dimensions. A much larger LSTM could store more entries; this compares models of about the same size, not unlimited memory.
- **DeltaNet and DeltaProduct were tested in one form each,** with the same 3,000 steps as the others. DeltaProduct used 2 steps per token; more steps per token, or longer training, might let it combine tracking and lookup. Both have a short convolution, which gives them local word-order information that the other models don't have.
- **No layer-wise hybrid was tested.** A stack of attention layers and DeltaProduct-style layers (the most direct competitor) was left out, as planned.
- **The earlier-task rows mix two sets of runs.** The transformer and State-Tracking Transformer rows used the parallel scan and one test seed for all lengths. The new rows used per-length test seeds. Both use the same test distribution.

## Files and how to rerun

| What | Where |
|---|---|
| The figure | [`figures/notebook_results.png`](../figures/notebook_results.png), drawn by `code/plot_notebook.py` |
| Notebook-game table (accuracy and error split) | [`results/notebook_summary.csv`](../results/notebook_summary.csv), made by `code/summarize.py` |
| Parity, S3 and Dyck table | [`results/earlier_tasks_summary.csv`](../results/earlier_tasks_summary.csv), made by `code/summarize.py` |
| One JSON per notebook-game run (54) | [`results/notebook_game/`](../results/notebook_game) |
| One JSON per recurrent-baseline run on parity, S3 and Dyck (36: recurrence only, LSTM, DeltaNet, DeltaProduct) | [`results/rnn_baselines/`](../results/rnn_baselines) |
| Pilot, diagnostic and extra runs | [`results/notebook_pilot/`](../results/notebook_pilot) |

To rerun everything, work from the top folder of the repository:

```sh
python code/make_jobs.py                        # writes jobs.txt (90 runs)
python code/run_jobs.py jobs.txt --workers 4    # on one machine, or:
mkdir -p logs && sbatch --array=1-90 code/grid.slurm   # on a Slurm cluster
python code/summarize.py                        # the two CSV tables
python code/plot_notebook.py                    # the figure
```

Each run is single-core. Here they took 1.4–27 minutes each, two at a time on 2 cores. `run_jobs.py` skips runs whose result file already exists, so you can stop it and restart it.
