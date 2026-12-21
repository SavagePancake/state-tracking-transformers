# Stack transformer (HSTT) vs the paper's RNN and our STT on Modular Arithmetic

Task: Delétang et al. (ICLR 2023), Modular Arithmetic with brackets (mod 5, + − ×). Training lengths
U(1, 40), batch 128, 100k steps, AdamW lr 1e-3 with cosine decay. Test: a fixed set of 512 expressions
per length for lengths 41..500 (seed 2023, the paper's generator). Its md5 is `ef44b371…`, the same set the
RNN and STT were scored on. Score = accuracy averaged over test lengths.

Models, all about 70k parameters (sized to the paper's RNN):

| Model | Params | Notes |
|---|---:|---|
| Paper RNN | 70,405 | vanilla RNN, 256 hidden, their JAX code |
| STT | 70,093 | d = 48, `--kind state` |
| HSTT | 70,467 | d = 44, d_ff = 160, `--kind stack`; STT plus the pointer stack (push / pop / no-op) |

HSTT trains with the soft stack. It is scored twice: with the soft stack, as trained, and with the hard,
discrete stack (arg-max actions).

## Results (3 seeds each)

| Model | Mean | Best | Lengths 41–60 | 100–200 | 400–500 | Train acc (end) |
|---|---:|---:|---:|---:|---:|---:|
| Paper RNN | 31.4% | 34.1% | 63.7% | 31.5% | 27.4% | 93% |
| **HSTT, soft stack** | **27.8%** | **31.7%** | **63.5%** | **27.5%** | **23.6%** | **96%** |
| HSTT, hard stack | 24.1% | 27.5% | 29.1% | 24.7% | 22.8% | 96% |
| STT | 24.9% | 27.0% | 59.3% | 25.7% | 20.2% | 95% |
| Always answer 0 | 31.1% | | | | | |

Per seed: `summary.csv`. Per length: `hstt_s*.json` (`eval.soft` / `eval.hard`).

- The stack adds about 3 points over the STT on average, and HSTT's best seed (31.7%) matches the RNN's mean.
  Just past training length (41–60) it matches the RNN.
- None of the models generalizes. All fall to about chance (20–30%) by length 100, and
  none clearly beats always answering 0.
- The hard stack loses most of the accuracy just past training length (63% → 29%). The trained controller does
  not make clean push / pop decisions: the model depends on blended (soft) stack states.

## Files

- `hstt_s{0,1,2}.json`: config, training log, per-length accuracy (soft and hard).
  Seed 1's original scoring was killed for lack of memory. It was rescored from its saved weights with the
  same code (two chunks of lengths), so its `train_log` comes from the log file.
- `hstt_s*.log`: training logs. `quick/`: an early score on 24 of the lengths.
- `rnn_stt_h2h_100k_summary.csv`: the earlier RNN and STT head-to-head (same test set).
- Code: `code/modarith_h2h.py` (train and score), `code/modarith_h2h_summary.py` (this table).
  Weights (`hstt_s*.pt`) are in the project files archive `HSTT head-to-head/hstt_results.tgz`.

Ran on a MacBook Air VM, 3 runs in parallel at 1 thread each: about 0.21 s per step, 6 h per 100k-step run.
Scoring to length 500 took about 1.4 h with the soft stack and 0.5 h with the hard stack.
