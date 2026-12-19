"""Nested modular arithmetic experiment: State-Tracking Transformer vs Transformer vs RNN
(recurrence only) vs LSTM, parameter-matched, 3 seeds each.  From the repository root:

python code/run_arith.py --workers 4                 # all 12 runs, 4 at a time, 1 thread each
python code/run_arith.py --dry                       # print the matched widths only

Widths follow the matched rerun: every model is matched (within 1%) to the parameter count
of DeltaProduct at default width on the same task.  Results go to results/arith/, which is
new, so nothing earlier is overwritten; a run whose JSON already exists is skipped."""
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import build_model
from tasks import make_task

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def count(arch, task, **kw):
    return sum(p.numel() for p in build_model(arch, task.vocab, task.n_out, **kw).parameters())


def matched(arch, task, target):
    if arch == "lstm":
        h = min(range(40, 200), key=lambda h: abs(count(arch, task, hidden=h) - target))
        kw = {"hidden": h}
    else:
        d = min(range(32, 129, 4), key=lambda d: abs(count(arch, task, d=d) - target))
        kw = {"d": d}
        n = count(arch, task, **kw)
        if abs(n - target) > .01 * target:
            kw["d_ff"] = max(d, min(8 * d, round(4 * d + (target - n) / (2 * (2 * d + 1)))))
    n = count(arch, task, **kw)
    assert abs(n - target) <= .01 * target, (arch, n, target)
    return kw, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="arith", choices=["arith", "arith_pm"],
                    help="arith: + - * with precedence; arith_pm: + and - only")
    ap.add_argument("--archs", default="state,base,rnn,lstm")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="default results/<task>")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    a.out = a.out or os.path.join(ROOT, "results", a.task)
    task = make_task(a.task)
    target = count("deltaproduct", task)
    jobs = []
    for arch in a.archs.split(","):
        kw, n = matched(arch, task, target)
        print(f"{arch:6s} {kw} params {n} (target {target})", flush=True)
        for s in a.seeds.split(","):
            if os.path.exists(os.path.join(a.out, f"{task.name}_{arch}_s{s}.json")):
                continue
            cmd = [sys.executable, os.path.join(ROOT, "code", "exp.py"), "--task", a.task,
                   "--arch", arch, "--seed", s, "--train_len", "31", "--out", a.out]
            for k, v in kw.items():
                cmd += [f"--{k}", str(v)]
            jobs.append((f"{arch}_s{s}", cmd))
    if a.dry:
        return
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)

    def run(job):
        name, cmd = job
        with open(os.path.join(a.out, "logs", name + ".log"), "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                               env={**os.environ, "OMP_NUM_THREADS": "1"})
        print(name, "done" if r.returncode == 0 else f"FAILED ({r.returncode})", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, jobs))


if __name__ == "__main__":
    main()
