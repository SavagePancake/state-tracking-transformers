"""Write jobs.txt: one training command per line for the notebook-game grid and the RNN
DeltaNet and DeltaProduct runs of parity, S3 and Dyck (90 runs).  Seed 0 of everything comes first, then seed 1,
then seed 2, so that partial results are already useful.

Run from the top folder of the repository:

    python code/make_jobs.py                       # writes jobs.txt
    python code/run_jobs.py jobs.txt --workers 4   # on one machine
    mkdir -p logs && sbatch --array=1-90 code/grid.slurm   # or on a Slurm cluster

The notebook runs use field embeddings (--embed fields): in the pilot, with one vector
per whole token, no model got past 45% at m = 8 within 3,000 steps
(see docs/notebook_game_report.md)."""
import itertools

ARCHS = ["state", "base", "deltanet", "deltaproduct", "rnn", "lstm"]
lines = []
for seed in [0, 1, 2]:
    for m, arch in itertools.product([4, 16, 32], ARCHS):
        lines.append(f"python code/exp.py --task notebook --m {m} --embed fields --arch {arch} "
                     f"--seed {seed} --out results/notebook_game --ckpt .cache/ckpt")
    for task, arch in itertools.product(["parity", "s3", "dyck"], ["deltanet", "deltaproduct", "rnn", "lstm"]):
        lines.append(f"python code/exp.py --task {task} --arch {arch} --seed {seed} "
                     f"--out results/rnn_baselines")

with open("jobs.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print(len(lines), "jobs written to jobs.txt")
