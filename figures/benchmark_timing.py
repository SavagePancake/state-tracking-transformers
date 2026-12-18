"""Measure the training and inference times behind Figure 2 and write RESULTS/timing.json.

Each model is timed alone on one CPU thread, at its parameter-matched width, on
Nested Notebook (16 keys), Notebook (16 keys) and S3. Training time = 3,000 x the median
time of 5 optimizer steps (batch 64, 32 operations); inference = median time per
sequence at length 256 (128 for S3), batches of 16. HSTT is timed with the soft stack
for training and with both stacks for inference (Figure 2 shows the hard stack).
Times depend on the computer: the paper's were measured on a MacBook. Takes under a minute.

    python figures/benchmark_timing.py            # writes new_results/timing.json
    python figures/figure2_timing.py --results new_results
"""
import argparse
import json
import statistics
import time

import numpy as np
import torch
from pathlib import Path

from common import ROOT
import experiments as ex
import train as tr

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--results", type=Path, default=ROOT/"new_results", help="folder for timing.json")
RESULTS = p.parse_args().results
torch.set_num_threads(1)
out = []
for setting in ("s3", "notebook_m16", "nested_notebook_n3_m16"):
    for arch in ("state", "stack", "base", "lstm", "deltaproduct"):
        job = ex.make_job(setting, arch, 0)
        tr.set_scan("factored")
        task = tr.task_from(job)
        kw, n_params, _ = tr.matched_width(arch, task)
        torch.manual_seed(0); rng = np.random.default_rng(0)
        model = tr.make_model(arch, task, **kw, stack_mode="soft")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        mb = 64
        if arch == "stack":           # the same microbatch train.py uses
            total = 33 + (48 if "notebook" in setting else 0)
            mb = 64 if total <= 100 else 32
        ts = []
        for i in range(7):
            t = time.perf_counter(); model.train()
            tr.training_step(model, task, opt, 32, 64, mb, rng)
            if i >= 2: ts.append(time.perf_counter() - t)
        step = statistics.median(ts)
        L = 128 if setting == "s3" else 256
        inf = {}
        for mode in (["soft", "hard"] if arch == "stack" else [None]):
            model.eval(); its = []
            with torch.no_grad():
                for i in range(4):
                    tok, lab, info = tr.sample(task, 16, L, rng)
                    t = time.perf_counter(); model(tok, stack_mode=mode)
                    if i >= 1: its.append((time.perf_counter() - t) / 16 * 1000)
            inf[mode or "primary"] = statistics.median(its)
        row = {"setting": setting, "arch": arch, "n_params": n_params, "train_s_per_step": step,
               "train_min_3000": step * 3000 / 60, "test_len": L, "infer_ms_per_seq": inf}
        print(json.dumps(row), flush=True); out.append(row)
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS/"timing.json").write_text(json.dumps(out, indent=1))
print("wrote", RESULTS/"timing.json")
