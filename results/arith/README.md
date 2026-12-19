# Nested modular arithmetic (mod 5)

Task `arith` in `code/tasks.py`: infix expressions over digits 0–4 with `+ - *` (mod 5,
`*` before `+ -`) and brackets nested to any depth, e.g. `3 * ( 4 + ( 2 - 1 ) * 3 ) + 2`.
After every digit or `)`, the model predicts the value of the innermost open bracket so far;
the last label is the value of the whole expression. Chance is 20%.

Setup: 4 models matched to 120.6k–120.8k parameters (DeltaProduct's default count on this
task), 3 seeds, 3,000 AdamW steps, batch 64, train length 31, test lengths 31–255
(512 test expressions each). Run with `python code/run_arith.py --workers 4` on the
MacBook Air (Claude Science VM, 4 cores, PyTorch 2.5.1 CPU, 1 thread per run).

Accuracy over scored tokens, mean of 3 seeds (%):

| Model | len 31 | 63 | 127 | 255 | whole-expression value, len 31 |
|---|---|---|---|---|---|
| State-Tracking Transformer | 74.0 | 66.4 | 60.6 | 55.2 | 23.5 |
| Transformer | 60.9 | 51.7 | 39.7 | 30.6 | 20.7 |
| Recurrence only (`rnn`) | 77.0 | 68.9 | 63.7 | 60.1 | 23.1 |
| LSTM | 77.4 | 69.9 | 66.0 | 64.0 | 23.9 |

No model learned the task within 3,000 steps: the final value is at chance for all four.
The running state lifts the Transformer by 13 points at the training length and 25 points
at length 255, but STT stays 3–9 points behind the two recurrent models.

![Accuracy vs length and nesting depth](../../figures/arith_results.png)
