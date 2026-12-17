# Parameter-matched rerun, with training and inference times

108 runs: 6 models × 6 task settings × 3 seeds (0, 1, 2), every model widened or narrowed so that, within a task, all six have the same parameter count (120k–124k; the target is DeltaProduct's original size). Same training as before: 3,000 steps, batch 64, length 32, one CPU thread per run. Parity, S3, Dyck-3 and the 4-key notebook game (seeds 0, 1) ran on the PC (Claude's virtual machine on an Intel i7-13700H laptop, 4 cores, PyTorch 2.12.1+cu130); the 16- and 32-key notebook game and the 4-key game's seed 2 ran on the MacBook Air (10 cores, 8 runs at a time, PyTorch 2.15.0).

## Accuracy past the training length

Share of correct answers at positions 33–128 (parity, S3, Dyck-3) or 33–256 (notebook game), mean of 3 seeds, in %. Each cell gives matched size, then the original size in brackets.

| Task | Ours | Transformer | DeltaNet | DeltaProduct | Recurrence | LSTM |
|---|---|---|---|---|---|---|
| Parity | 86.5 (84.7) | 51.1 (50.8) | 97.7 (97.3) | 99.3 (98.8) | 94.9 (95.0) | 100.0 (100.0) |
| S3 | 96.1 (98.2) | 16.8 (16.7) | 31.1 (36.8) | 96.9 (96.7) | 100.0 (99.7) | 100.0 (100.0) |
| Dyck-3 | 97.1 (97.2) | 89.1 (89.4) | 94.3 (95.0) | 95.2 (95.0) | 97.8 (97.6) | 96.7 (96.7) |
| Notebook, 4 keys | 77.9 (87.9) | 45.2 (45.2) | 45.2 (45.3) | 45.1 (45.1) | 32.5 (33.0) | 40.0 (36.8) |
| Notebook, 16 keys | 76.0 (86.2) | 45.2 (45.2) | 45.1 (45.2) | 44.6 (44.6) | 19.2 (19.1) | 19.1 (18.4) |
| Notebook, 32 keys | 50.6 (46.8) | 45.6 (45.7) | 42.2 (38.5) | 27.5 (27.5) | 17.2 (17.2) | 13.2 (13.5) |

Reference levels: chance is 50% on parity and 16.7% on S3; a notebook-game model that never tracks the order of the notebooks scores 45.3% (29/64).

![Notebook game, original and matched widths](notebook_matched.png)

Figure 1. Notebook game: accuracy past the training length against the number of keys per notebook, at the original widths (a) and at matched widths (b). Small dots are single seeds, large markers their mean; the dashed line is the no-tracking level (45.3%).

## Time per training step and per test sequence

From the benchmark: every model timed on the PC, one thread, nothing else running; median of 20 repeats after 5 untimed ones. Training step: forward, backward and AdamW update on a batch of 64 sequences of length 32. Inference: one test sequence at the longest test length (128 for parity, S3 and Dyck-3; 256 for the notebook game). Matched size, then original size in brackets.

| Task | Ours | Transformer | DeltaNet | DeltaProduct | Recurrence | LSTM |
|---|---|---|---|---|---|---|
| Parity, train ms/step | 57 (56) | 37 (32) | 90 (75) | 119 (120) | 51 (42) | 27 (26) |
| S3, train ms/step | 56 (56) | 38 (33) | 87 (77) | 127 (122) | 52 (42) | 27 (26) |
| Dyck-3, train ms/step | 58 (57) | 38 (33) | 88 (80) | 124 (122) | 52 (42) | 27 (25) |
| Notebook, 4 keys, train ms/step | 80 (78) | 52 (46) | 106 (92) | 143 (144) | 70 (56) | 38 (35) |
| Notebook, 16 keys, train ms/step | 150 (154) | 111 (91) | 199 (176) | 272 (277) | 123 (100) | 64 (61) |
| Notebook, 32 keys, train ms/step | 289 (279) | 216 (185) | 311 (272) | 455 (451) | 196 (161) | 121 (116) |
| Parity, test ms/sequence | 1.89 (1.69) | 1.34 (1.19) | 1.47 (1.29) | 1.92 (1.97) | 0.83 (0.70) | 0.55 (0.50) |
| S3, test ms/sequence | 1.88 (1.87) | 1.69 (1.58) | 1.54 (1.29) | 1.98 (1.95) | 0.87 (0.69) | 0.54 (0.50) |
| Dyck-3, test ms/sequence | 1.94 (1.88) | 1.55 (1.59) | 1.49 (1.33) | 1.89 (1.88) | 0.87 (0.70) | 0.55 (0.49) |
| Notebook, 4 keys, test ms/sequence | 6.71 (6.71) | 6.34 (6.06) | 3.20 (2.87) | 3.95 (4.35) | 1.83 (1.48) | 1.21 (1.11) |
| Notebook, 16 keys, test ms/sequence | 8.38 (8.32) | 7.03 (6.66) | 3.55 (3.14) | 5.33 (5.38) | 2.07 (1.70) | 1.36 (1.25) |
| Notebook, 32 keys, test ms/sequence | 10.90 (10.82) | 10.36 (9.94) | 4.03 (3.62) | 6.19 (6.05) | 2.42 (1.99) | 1.57 (1.47) |

![Accuracy against training-step time](accuracy_vs_step_time.png)

Figure 2. Accuracy past the training length against the time of one training step, at matched size, for each task. Markers are the mean of 3 seeds and bars span the lowest to the highest seed; the step time is from the benchmark (log scale).

## Notes

- Each run's own timings (train_step_ms, test_ms_per_seq, train_time_min in matched_runs.csv) depend on the machine and on how many runs shared it (the Mac ran 8 at once, the PC 2–3), so compare models with the benchmark columns instead.
- Our model's notebook-game results vary a lot from seed to seed at both sizes (16 keys, matched: 62.6–90.3%), so the change in its mean between the two sizes is within that spread rather than an effect of the 2–3% more parameters.
- Files: matched_summary.csv (one row per task and model, every column described at the top of code/summarize_matched.py), matched_runs.csv (one row per run), timing_benchmark.csv (all benchmark timings, both sizes, every test length).
