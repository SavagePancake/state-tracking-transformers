"""Run experiments from the paper on this computer, then summarize them.

Examples (from the top folder of the repository):

    # one run: HSTT on Nested Notebook (16 keys), seed 0
    python code/run.py --setting nested_notebook_n3_m16 --arch stack --seed 0

    # a quick check that everything works (200 steps instead of 3,000)
    python code/run.py --setting parity --arch state --seed 0 --steps 200

    # every run behind Table 1, four at a time
    python code/run.py --suite table1 --workers 4

    # see the suites and settings
    python code/run.py --list

Each run trains in its own process with one CPU thread. Results go to OUT/runs/<id>.json
(default OUT = new_results; quick_results for shortened runs, so they never mix with full
ones) and the summary table to OUT/runs.csv; the figure scripts
read that folder with --results OUT. Finished runs are skipped, and an interrupted run
resumes from its last checkpoint (in OUT/work/<id>/), so the command can simply be
started again.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiments as ex


def run_one(job, out, args, live):
    work = out/"work"/job["id"]
    final = out/"runs"/(job["id"]+".json")
    if final.exists():
        return job["id"], 0, 0., "already done"
    work.mkdir(parents=True, exist_ok=True)
    (work/"job.json").write_text(json.dumps(job, indent=2))
    cmd = [sys.executable, str(HERE/"train.py"), "--job", str(work/"job.json"), "--out", str(work),
           "--threads", str(args.threads), "--device", args.device]
    if args.microbatch:
        cmd += ["--microbatch", str(args.microbatch)]
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
    t0 = time.time()
    if live:                                  # a single run: show its progress here
        rc = subprocess.call(cmd, env=env)
    else:
        with (work/"train.log").open("a") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    if rc == 0 and (work/"result.json").exists():
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work/"result.json", final)
    return job["id"], rc, time.time()-t0, "" if live or rc == 0 else f"see {work/'train.log'}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", nargs="+", default=[], choices=list(ex.SUITES), help="named group(s) of runs")
    p.add_argument("--setting", nargs="+", default=[], choices=list(ex.SETTINGS), metavar="SETTING",
                   help="task setting(s); see --list")
    p.add_argument("--arch", nargs="+", default=[], choices=list(ex.ARCHS),
                   help="model(s): state (STT), stack (HSTT), base (Transformer), lstm, deltaproduct, "
                        "hybrid (DP + Transformer); default: all models of the suite")
    p.add_argument("--seed", nargs="+", type=int, default=[], help="default: 0 1 2")
    p.add_argument("--steps", type=int, default=3000, help="training steps (paper: 3000)")
    p.add_argument("--n-eval", type=int, default=512, help="test sequences per length (paper: 512)")
    p.add_argument("--workers", type=int, default=1, help="runs at the same time (one CPU core each)")
    p.add_argument("--out", type=Path, help="output folder (default new_results, or quick_results "
                                            "when --steps or --n-eval differ from the paper)")
    p.add_argument("--threads", type=int, default=1, help="CPU threads per run")
    p.add_argument("--device", default="cpu", choices=["cpu", "auto", "cuda", "mps"])
    p.add_argument("--microbatch", type=int, help="HSTT only: smaller microbatches use less memory")
    p.add_argument("--list", action="store_true", help="list suites and settings, then exit")
    p.add_argument("--dry-run", action="store_true", help="print the runs without starting them")
    a = p.parse_args()

    if a.list:
        print("Suites (each run 3 seeds):")
        for name, (sts, models) in ex.SUITES.items():
            print(f"  {name:9s} {len(sts)*len(models)*3:4d} runs  models: {' '.join(models)}")
            print(f"            settings: {' '.join(sts)}")
        print("\nSettings:")
        for s in ex.SETTINGS:
            print(f"  {s:24s} {ex.LABELS[s]}")
        return
    if not (a.suite or a.setting):
        p.error("choose --suite or --setting (see --list)")
    if a.out is None:
        a.out = Path("new_results" if (a.steps, a.n_eval) == (3000, 512) else "quick_results")
    if a.out.resolve() == (HERE.parent/"results").resolve():
        p.error("results/ holds the paper's results; write new runs to another folder")
    jobs = ex.select(a.suite, a.setting, a.arch, a.seed, steps=a.steps, n_eval=a.n_eval)
    print(f"{len(jobs)} run(s) -> {a.out}/runs/")
    if a.dry_run:
        for j in jobs:
            print(" ", j["id"])
        return
    a.out.mkdir(parents=True, exist_ok=True)
    live = a.workers <= 1                     # one at a time: show each run's progress
    t0 = time.time(); failed = 0
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        futures = pool.map(lambda j: run_one(j, a.out, a, live), jobs)
        for i, (uid, rc, secs, note) in enumerate(futures, 1):
            failed += rc != 0
            status = "done" if rc == 0 else f"FAILED (exit {rc})"
            print(f"[{i}/{len(jobs)}, {(time.time()-t0)/60:.1f} min] {uid}: {status} "
                  f"after {secs/60:.1f} min {note}".rstrip(), flush=True)
    rows = ex.summarize(a.out)
    print(f"\nWrote {a.out/'runs.csv'} ({len(rows)} rows).")
    ex.print_summary(rows)
    if failed:
        sys.exit(f"{failed} run(s) failed")


if __name__ == "__main__":
    main()
