# Final report: distributed experiment suite

This is the new runner for the six-machine experiment plan. It leaves the original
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
| Core (machines 1–3) | Nested Notebook (3 notebooks, 16 keys) | 18 |
| Core | Nested Return | 18 |
| Core | Hybrid + HSTT on all three original notebook sizes | 18 |
| Core | Hybrid + parameter-matched HSTT on Parity, S3 and Dyck-3 | 18 |
| Scaling (machines 4–6) | Nested Notebook: (3,4), (3,32), (5,16) | 54 |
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
Core and scaling groups can start simultaneously.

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

## 1. Set up on all six computers

Use the **same Git commit** on every machine (the coordinator rejects mismatches).
On each computer, in a terminal:

```sh
git clone https://github.com/SavagePancake/state-tracking-transformers.git
cd state-tracking-transformers
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy
```

If the repo already exists, use `git pull` instead of cloning. On Windows
activate with `.venv\Scripts\Activate.ps1` in PowerShell. All models run on CPU
with one PyTorch thread per job by default; no CUDA or MPS is required.

## 2. Start the coordinator

Choose a computer that will remain awake and reachable by the other five (the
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

On **each** computer, set the same token in the terminal session and run its
numbered command. Substitute the coordinator's address. Do not commit the token.

```sh
export STT_TOKEN='PASTE_SESSION_TOKEN'
# On computer 1:
python code/distributed.py worker --machine 1 --url http://PRIVATE_IP:8765
# On computer 2:
python code/distributed.py worker --machine 2 --url http://PRIVATE_IP:8765
# On computer 3:
python code/distributed.py worker --machine 3 --url http://PRIVATE_IP:8765
# On computer 4:
python code/distributed.py worker --machine 4 --url http://PRIVATE_IP:8765
# On computer 5:
python code/distributed.py worker --machine 5 --url http://PRIVATE_IP:8765
# On computer 6:
python code/distributed.py worker --machine 6 --url http://PRIVATE_IP:8765
```

Only run the command matching that computer's number. In PowerShell use
`$env:STT_TOKEN = 'PASTE_SESSION_TOKEN'`. If the coordinator is itself one of
the six machines, start its worker in a second terminal.

By default each machine benchmarks 1, 2 and a RAM/CPU-capped maximum worker count
(up to 4) on concurrent effective-batch STT updates, then chooses the highest
measured throughput. Increase the maximum on machines with more RAM with
`--max-workers 8`, lengthen calibration with `--benchmark-steps 50`, or bypass
calibration with `--workers 3`. A machine with at least 4 GiB per concurrent slot
gets preference for the large stack runs. Less capable machines can take such
runs when no high-memory worker is active; HSTT microbatches are automatically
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

The coordinator dispatches priority comparisons before lower-priority work
within each group. It sends seed 0 across models before seeds 1/2 of that
priority. Each worker takes the next available job on completion, so faster
machines automatically run more work. There is no fixed equal-count partition,
and no need to transfer jobs between machines manually.

## 4. Watch results as they arrive

On any joined computer:

```sh
python code/distributed.py status --url http://PRIVATE_IP:8765 --watch 15 --summary
```

Status includes pending/leased/done/failed counts, active job, training step and
last validation accuracy, hardware measurements, and failures. On the
coordinator inspect:

```text
.cache/final_coordinator/
  queue.json        # durable leases and job manifest (internal, don't publish)
  results/*.json   # one completed result per immutable job ID
  runs.csv         # per-seed records including the matched baseline CSV
  summary.csv      # grouped means and number of completed seeds
  summary.md       # priority-ordered comparisons, refreshed after each upload
```

Each worker keeps local checkpoints, logs and results under
`.cache/final_workers/machine_N/JOB_ID/`. The coordinator receives the final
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
