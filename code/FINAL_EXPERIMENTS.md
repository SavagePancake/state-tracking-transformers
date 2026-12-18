# Final report: distributed experiment suite

This is the new runner for the shared experiment plan. It leaves the original
training and results intact. The core architecture labels are Transformer (`base`),
LSTM, DeltaProduct, alternating DeltaProduct + Transformer (`hybrid`, DP first),
STT (`state`), and HSTT (`stack`, hierarchical state-tracking Transformer).

## What runs

The uploaded `match_params/matched_runs_1.csv` contains all 108 earlier
parameter-matched records, of which 72 are relevant to these six architectures.
These are included in the live summary without retraining. The older *unmatched*
stack results are not mixed into the matched comparison.

| Group | Work | New runs |
|---|---|---:|
| Core | Nested Notebook (3 notebooks, 16 keys) | 18 |
| Core | Nested Return | 18 |
| Core | Hybrid + HSTT on all three original notebook sizes | 18 |
| Core | Hybrid + parameter-matched HSTT on Parity, S3 and Dyck-3 | 18 |
| Scaling | Nested Notebook: (3,4), (3,32), (5,16) | 54 |
| Scaling | Original-style Notebook: (5,16), (8,16) | 36 |
| **Default** | | **162** |

The original plan was 153 new runs, but the new matched baseline archive motivates
9 additional matched classical HSTT runs. Each setting uses the same per-task
parameter target as the uploaded rerun (the default-width DeltaProduct count,
roughly 120k–124k), within 1%, not an arbitrary new 150k budget. The new task
targets are calculated the same way. All training uses three seeds, 3,000 AdamW
updates, effective batch 64, stream length 32, no positional encodings. HSTT uses
soft training and smaller microbatches with exact gradient accumulation. All
models use field embeddings on notebook tasks. No true stack-action labels are
provided to the training loss.

The **optional** `--diagnostics` adds 21 core jobs: nine matched STT Notebook
retrain + long evaluations (32 through 4096 operations, 128 sequences per long
length, identity/inverse-pair controls), plus twelve matched Dyck baseline
retrain + controlled-depth evaluations. This allows comparison across the full
depth suite even if earlier weights were not saved. It does not overwrite the
original matched records. If you still have the trusted matched weights, use
`final_train.py --weights PATH` with the corresponding diagnostic job JSON
instead of retraining (see below). The 21 extras are separate from the 162.
Every worker shares one queue. Lower numbers run first. Existing job IDs,
saved job dictionaries, checkpoints, and active leases stay unchanged. The
original core/scaling labels are for reporting. The original local priorities
remain in the immutable job files. Global dispatch adds 7 to scaling priorities.

| Global priority | Tasks |
|---|---|
| 1 | Nested Notebook 3×16 |
| 2 | Nested Return |
| 3 | Notebook 3×16 |
| 4 | Optional long diagnostics |
| 5 | Notebook 3×4 and 3×32 |
| 6 | Parity, S3 and Dyck |
| 7 | Optional depth diagnostics |
| 8–10 | Nested Notebook 3×4, 3×32, 5×16 in order |
| 11–12 | Notebook 5×16, 8×16 in order |
| 13 | Default for extra runs |

Within a priority the existing manifest order breaks ties (seed, setting,
architecture for built-in jobs). A worker takes the first pending job even if
higher-priority jobs are still running. Retries return to their original rank.
There is no memory-based reordering. Limit concurrency on low-memory hosts.

### Upgrade from a83feecb07

Apply the patch to the running revision without committing it. This keeps
the existing SHA check intact. Stop only the server, back up the coordinator
directory, then promptly restart with the same token, host, port, directory
and diagnostics flag. Existing numbered clients can stay running. Restart any
clients that have already exited. Keep downtime below the lease timeout.
For new clients on the original revision, apply the patch before using the
new CLI. Use the same revision everywhere when committing the upgrade later.

### Optional additions

In another terminal on the coordinator computer, from the repository root,
run `python3 code/distributed.py add --file extra.json` while the server runs.
For a custom queue directory, pass the same `--dir` to both commands. The
server writes a private submission key to `submit.json` in that directory.
Do not share it. The ordinary worker token cannot submit jobs.

Install the update with one coordinator restart. Add `--keep-workers` to
`serve` to let connected workers wait for future batches even after all jobs
finish. Stop idle workers manually with Ctrl+C when the project is done.
Without this option workers still exit when the queue drains. Relaunch
workers that already exited using their usual command.

The old `serve --extra extra.json` startup option remains available.
Here is a file that would add a single run if supplied.

```json
[{"task":"nested_notebook","n":4,"m":8,"arch":"stack","seed":0,"priority":13}]
```

Use one entry per seed and model. Supported tasks are parity, s3, dyck,
notebook, nested_return and nested_notebook. Architecture IDs are base,
lstm, deltaproduct, hybrid, state and stack. Notebook sizes default to 3×16.
New runs inherit the matched training protocol. Repeating an identical
addition is safe, omitting the file preserves it, and conflicting IDs are
rejected. Validation covers the entire file before adding any jobs. Jobs
already running continue. Pending jobs follow global priority, with new jobs
last among ties. If submission times out, retry the same file safely.
New model or task code
requires deploying compatible training code to all workers.

### Optional language and model-size studies

After updating the code, restart the coordinator once with the existing
directory, diagnostics settings, address and token. Include `--keep-workers`.
The immediate parent live-add release can finish original jobs. Only updated
workers receive study jobs. Keep the same worker commands and update at least
one machine, ideally all. If every worker is old the new jobs wait.

From the coordinator repo root, choose a command. Pilot means seed zero only.
Submitting the full set after a pilot skips every job already in the manifest.

```sh
python3 code/distributed.py add --suite both --pilot
python3 code/distributed.py add --suite language
python3 code/distributed.py add --suite sizes
python3 code/distributed.py add --suite both
```

The six models and seeds 0–2 produce 18 language and 36 size runs (54 total).
Default global priorities 13–21 follow the original suite. Each seed runs
language, 250k, then 500k. Existing jobs and old results retain their IDs.
All new jobs use two layers, matched trainable parameters within 1%, AdamW,
3000 updates, learning rate 0.001, 200 warmup steps, then cosine decay.

**Language.** Each worker fetches [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
on first use. Run `python3 code/language.py` to prefetch and check the SHA-256
in advance. For offline workers copy the verified .cache/tinyshakespeare.txt.
Split the text contiguously 90/5/5 percent into training, validation and test.
Use the shared 65-character alphabet. Each batch samples 32 training windows
with replacement, each predicting the next 64 characters. All models receive
sinusoidal position signals here only. HSTT uses soft inference. Target 120k
parameters. Score the final checkpoint on disjoint target blocks of up to 64
characters, resetting context for each block and scoring all transitions within
each split once. Character PPL = exp(total negative log likelihood / character
count). The live summary gives the arithmetic mean and sample SD of seed PPLs.
See language.csv for per-seed validation/test PPL, bits per character and device.
Compare only under this tokenization and context protocol. This measures local
text prediction, not general reasoning or instruction following.

**Size.** Compare the original Notebook 3×16 rows (~123k, including existing
hybrid and HSTT results as available) with two larger widths, 250k and 500k.
The larger models use the same 64 sequences per update, 32 training operations
and 512 evaluation examples per length (32, 64, 128 and 256). The comparison
uses scored accuracy at positions 33–256 in the 256-operation test. Equal
training data budgets imply unequal compute. Recurrent state size, stack read
width and layer count stay fixed. See summary.md for side-by-side accuracy and
runs.csv for the underlying size runs. Language has its own CSV.

**Devices.** Worker `--device auto` chooses CUDA, Apple MPS, then CPU according
to what the installed PyTorch build exposes. An automatic accelerator runtime
error triggers a CPU retry using the latest local checkpoint. Explicit
`--device cpu`, `--device cuda` or `--device mps` pins the backend. The
automatic worker count is one for GPUs to limit contention. CPU workers
retain calibration. Inspect the worker startup line, train.log and the result
JSON env.device for selection, fallback and final backend. Small models can
run faster on CPU. Use the same backend across models for timing comparisons.

### Task details

- The three-notebook game is exactly the original task. Five/eight notebooks use
  identity with probability 1/6, uniformly sampled transposition with probability
  1/2, and left/right rotations with probability 1/6 each. This distribution
  reduces to uniform S3 at three notebooks, though the larger settings have a
  different operation vocabulary.
- Nested Return: anonymous POP, PUSH of one of three symbols, READ, NOOP. A
  valid balanced random path reaches a sampled peak between 1 and 8. Each POP
  is followed by a READ; additional READ/NOOP tokens are interleaved. Only READ
  positions incur task loss.
- Nested Notebook: same path, but pushes notebook IDs and READ queries a key
  from the active notebook; initially notebook 0. Eight random values per key,
  independently regenerated per example. Setup entries have no loss.
- Dyck-3 retains its original training generator. Controlled-depth stress
  tests are separate balanced paths of fixed length 256 at peaks 1, 2, 4, 8,
  16, 32, 64 (128 sequences per depth). The two nested tasks additionally
  sweep length at the training depth cap. Primary length evaluation uses 512
  sequences and independently seeded, matched test sets. New nested tasks
  use 32, 64, 128, 256 operations. Classical uses 32, 64, 128.
- HSTT reports soft and hard inference separately; hard integer pointers
  produce the same discrete forward result as the old dense hard stack. Depth
  stress tests use hard HSTT evaluation to avoid cubic dense predecessor costs.
  Soft training is still expensive; microbatching limits its memory footprint.
  Stack action accuracy, post-return reads, candidate-value errors, exact
  sequence accuracy and depth-conditioned outcomes are recorded where applicable.
  Candidate-value errors are only an indirect tracking/lookup diagnostic, not
  proof of a particular internal error.

## 1. Set up on all computers

Use the **same Git commit** on every machine. This upgrade also accepts
the previous shared-priority worker commit if it is the direct parent and
only the scheduler, its documentation and its live-add test changed.
On each computer, in a terminal:

```sh
git clone https://github.com/SavagePancake/state-tracking-transformers.git
cd state-tracking-transformers
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy
```

If the repo already exists, check the revision before changing it. On Windows
activate with `.venv\Scripts\Activate.ps1` in PowerShell. All models can run on CPU
with one PyTorch thread per job by default; no CUDA or MPS is required.

## 2. Start the coordinator

Choose a computer that will remain awake and reachable by all workers (the
coordinator can also run a worker). The machines must be able to reach it
over a trusted LAN or a private Tailscale network. Prefer binding to its private
IP, not the public internet. The HTTP protocol is bearer-token authenticated
but not independently TLS-encrypted; do not expose the port publicly. Tailscale
encrypts private traffic. Firewalls may need to allow the private connection.

```sh
# Replace PRIVATE_IP with the coordinator's private LAN or Tailscale IP.
python code/distributed.py serve --host PRIVATE_IP --port 8765
```

The server prints a randomly generated session token. Copy it privately to
the other computers, and keep it for restarts. Or set `STT_TOKEN` to a strong
random secret before starting:

```sh
export STT_TOKEN="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"
python code/distributed.py serve --host PRIVATE_IP --port 8765 --diagnostics
```

Use `--diagnostics` only if you want the extra 21 runs; the default is 162.
Restart with the same options and directory (and token). A different manifest
requires a different `--dir`, to avoid mixing incompatible experiments.

## 3. Start the workers

On each computer, set the same token privately. Use a separate terminal
for the coordinator's own worker.

```sh
export STT_TOKEN='PASTE_SESSION_TOKEN'
python3 code/distributed.py worker --url http://PRIVATE_IP:8765
```

Optionally add `--name "Helen"`. The default is the hostname. Each worker
installation persists a random ID in its local cache. Keep that cache local
and run one worker command per computer. A returning legacy hostname
retains its score. Legacy workers keep their old checkpoint directories.

By default each CPU worker installation benchmarks 1, 2 and a RAM/CPU-capped maximum worker count
(up to 4) on concurrent effective-batch STT updates, then chooses the highest
measured throughput. Increase the maximum on machines with more RAM with
`--max-workers 8`, lengthen calibration with `--benchmark-steps 50`, or bypass
calibration with `--workers 3`. HSTT microbatches are automatically
chosen from 8/16/32/64 based on memory per worker. Large microbatches dramatically
reduce Python/autograd overhead while preserving the effective batch of 64. Use
`--microbatch 2` to lower memory consumption further, at the cost of speed.
These are heuristics, not guaranteed memory bounds. A short local Linux CPU
benchmark of the largest HSTT setting (161 total tokens) measured about 1.61 s
per optimizer step at microbatch 64 (peak RSS ~1.7 GiB), or about 80 minutes
for 3,000 training steps before evaluation. Microbatch 32 measured 2.09 s
(~105 minutes). This is not a MacBook benchmark or a convergence estimate;
the soft HSTT jobs dominate the schedule and earlier overall time estimates
should be treated as provisional.

## 4. Watch results as they arrive

On the coordinator, run this from the repository root. Local mode reads the
atomically saved queue without writing anything or requiring a token.

```sh
python3 code/distributed.py status --watch 15
```

Green counts completed jobs. Red includes running, pending and failed jobs.
The leaderboard credits each accepted job once to its final owner. Busy shows
leased jobs / configured slots. A computer can remain listed after it goes
offline. Avg step/s is effective optimizer steps per busy wall second across
the machine. It includes evaluation and startup overhead, excludes idle gaps,
and counts overlapping time once. Progress updates arrive in chunks, and
retried jobs and stale in-flight jobs are excluded from the rate. A dash
means insufficient data. This differs from the startup STT benchmark.
The shared ETA simulates free slots across recently active computers, using
observed durations, active progress and available benchmark speeds.
Treat this as approximate, especially before
the first expensive jobs finish. A failed job blocks a finish estimate until
retried. Ctrl-C closes only the viewer.

On another joined computer, use the authenticated endpoint. Older coordinators
lack completion history and ETA over HTTP, so use local mode for those runs.

```sh
python3 code/distributed.py status --url http://PRIVATE_IP:8765 --watch 15
```

Add `--summary` for accuracy tables or `--json` for individual jobs, training
steps, validation accuracy, hardware measurements and errors. Use `--no-color`
or `NO_COLOR=1` for plain output. On the coordinator inspect:

```text
.cache/final_coordinator/
  queue.json        # durable leases and job manifest (internal, don't publish)
  results/*.json   # one completed result per immutable job ID
  runs.csv         # per-seed records including the matched baseline CSV
  summary.csv      # grouped means and number of completed seeds
  summary.md       # priority-ordered comparisons, refreshed after each upload
```

Each worker keeps local checkpoints, logs and results under
`.cache/final_workers/worker_HASH/JOB_ID/`. The coordinator receives the final
result JSON, not the model weights. Checkpoints are written after step 1, every
250 steps and the final training step, using an atomic save. Restarting a worker
on the same computer resumes from its own checkpoint. A different computer
that claims an expired job restarts it unless you copy a trusted compatible
checkpoint into the corresponding local directory. Graceful worker stop
releases the job; ungraceful disconnect expires after 15 minutes. Stale results
are not allowed to overwrite completed jobs. Three failed attempts mark a job
failed; stop the server and restart it with `--retry-failed` after fixing the cause.

The coordinator is the single source of truth; workers never push directly
to GitHub. To preserve experiment results in the repo, copy **only** completed
result files and reports from the coordinator to a new tracked results folder
and commit/push them yourself:

```sh
mkdir -p results/final_suite
cp .cache/final_coordinator/{runs.csv,summary.csv,summary.md} results/final_suite/
cp -r .cache/final_coordinator/results results/final_suite/
git add results/final_suite
git commit -m "Add final suite experiment results"
git push
```

Do not commit `.cache`, session tokens or lease state. The current scripts
do not automatically push results to GitHub or keep the coordinator online.

## Preflight smoke test / standalone jobs

Try the regression tests before launching:

```sh
python -m unittest discover -s code -p test_final_suite.py -v
```

To test network connectivity and result uploading with tiny jobs, start a
separate coordinator `serve --smoke --dir .cache/final_smoke --port 8766 --host PRIVATE_IP`
and use worker commands with port 8766, `--workers 1 --dir .cache/smoke_workers`.
There are three tiny jobs per group; do not mix smoke results with real runs.

To inspect the real manifest or create a standalone training job:

```sh
python code/final_plan.py --diagnostics --out .cache/final_jobs.json
python -c 'import json; from pathlib import Path; j=next(j for j in json.load(open(".cache/final_jobs.json")) if j["id"]=="notebook_m16_state_s0_long_v1"); Path(".cache/job.json").write_text(json.dumps(j))'
python code/final_train.py --job .cache/job.json --out .cache/standalone
# If you have a matching, trusted saved model state_dict:
python code/final_train.py --job .cache/job.json --out .cache/standalone_from_weights --weights /path/to/matched_weights.pt
```

Only load weights you trust; check they were trained on the exact matched
setting and seed. These standalone results are not automatically uploaded.
The new runner implements the agreed training matrix, extended evaluation and
diagnostic controls; proposed STT architectural repair variants (e.g.
operation-only transition inputs or enforcing group composition) remain
separate future ablations, as do 10k-step and 500k-parameter comparisons.
