# Nested modular arithmetic, + and − only (mod 5)

The easier variant of `results/arith/`: task `arith_pm` in `code/tasks.py`, the same
generator with `*` removed (same vocabulary, so the same matched widths, 120.6k–120.8k
parameters). Run with `python code/run_arith.py --task arith_pm --workers 4` on the MacBook
Air VM; 3 seeds, 3,000 steps, train length 31.

Accuracy over scored tokens, mean of 3 seeds (%), and accuracy on the whole expression's value:

| Model | len 31 | 63 | 127 | 255 | whole value, len 31 | whole value, len 63 |
|---|---|---|---|---|---|---|
| State-Tracking Transformer | 93.2 | 84.7 | 75.4 | 66.7 | 62.9 | 32.1 |
| Transformer | 60.1 | 47.7 | 34.3 | 25.8 | 19.9 | 19.5 |
| Recurrence only (`rnn`) | 90.1 | 80.2 | 71.6 | 65.8 | 52.7 | 24.8 |
| LSTM | 84.7 | 75.1 | 69.2 | 66.8 | 32.6 | 21.7 |

Chance is 20%. Without `*`, STT is the best model up to length 127 and ties at 255; no model
solves the task outright, and all fall back toward chance on the whole value at longer lengths.

![Full vs + and − only](../../figures/arith_compare.png)
