"""Run the lines of jobs.txt on this machine, N at a time, each on one thread.
Skips a job whose result JSON already exists, so it can be restarted after a stop.
Each run's printed progress goes to logs/<run name>.log.

From the top folder of the repository:
python code/run_jobs.py jobs.txt --workers 4 [--only notebook_m4]"""
import argparse, os, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor


def result_path(cmd):
    a = shlex.split(cmd)
    get = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    task = get("--task")
    name = f"notebook_m{get('--m', '16')}" if task == "notebook" else task
    if task == "notebook" and get("--embed", "token") == "fields":
        name += "_fields"
    return os.path.join(get("--out", "results"), f"{name}_{get('--arch')}_s{get('--seed', '0')}.json")


def run(cmd):
    if os.path.exists(result_path(cmd)):
        return cmd, 0, "skipped (done)"
    t0 = time.time()
    log = os.path.join("logs", os.path.basename(result_path(cmd)).replace(".json", ".log"))
    os.makedirs("logs", exist_ok=True)
    with open(log, "w") as f:
        rc = subprocess.call(shlex.split(cmd.replace("python ", sys.executable + " ", 1)),
                             stdout=f, stderr=subprocess.STDOUT)
    return cmd, rc, f"{time.time() - t0:.0f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", default="", help="run only lines containing this text")
    a = ap.parse_args()
    cmds = [l.strip() for l in open(a.jobs) if l.strip() and a.only in l]
    with ThreadPoolExecutor(a.workers) as ex:
        for cmd, rc, msg in ex.map(run, cmds):
            print(("OK  " if rc == 0 else f"FAIL({rc}) ") + msg + "  " + cmd, flush=True)
