"""Every run in the paper, and the summary table (runs.csv) built from their results.

A run is one (setting, model, seed). All settings use 3 seeds (0, 1, 2) and the same
training protocol (see train.py). Settings, with the name used on the command line:

  parity, s3, dyck                  classic state-tracking tasks (Table 1)
  notebook_m4/_m16/_m32             Notebook, 3 notebooks, 4 / 16 / 32 keys (Table 1, text)
  notebook_n5_m16, notebook_n8_m16  Notebook, 5 or 8 notebooks, 16 keys (Table 1, position figure)
  nested_notebook_n3_m16            Nested Notebook, 16 keys (Table 1, position figure, depth test)
  nested_notebook_n5_m16            Nested Notebook, 5 notebooks (Table 1)
  nested_notebook_n3_m4/_m32        Nested Notebook, 4 / 32 keys
  nested_return                     Nested Return (text)
  notebook_m16_250k/_500k           Notebook, 16 keys, with models of 250k / 500k parameters (Figure 3)
"""
import csv
import statistics
from pathlib import Path

ARCHS = ("state", "stack", "base", "lstm", "deltaproduct", "hybrid")
NAMES = {"state": "STT", "stack": "HSTT", "base": "Transformer", "lstm": "LSTM",
         "deltaproduct": "DeltaProduct", "hybrid": "DP + Transformer"}
TABLE_ARCHS = ("state", "stack", "base", "lstm", "deltaproduct")     # the five columns of Table 1
SEEDS = (0, 1, 2)

# name -> task parameters (n notebooks, m keys; target_params only for the size study)
SETTINGS = {
    "parity":                 dict(task="parity"),
    "s3":                     dict(task="s3"),
    "dyck":                   dict(task="dyck"),
    "notebook_m4":            dict(task="notebook", m=4),
    "notebook_m16":           dict(task="notebook", m=16),
    "notebook_m32":           dict(task="notebook", m=32),
    "notebook_n5_m16":        dict(task="notebook", n=5),
    "notebook_n8_m16":        dict(task="notebook", n=8),
    "nested_return":          dict(task="nested_return"),
    "nested_notebook_n3_m4":  dict(task="nested_notebook", m=4),
    "nested_notebook_n3_m16": dict(task="nested_notebook"),
    "nested_notebook_n3_m32": dict(task="nested_notebook", m=32),
    "nested_notebook_n5_m16": dict(task="nested_notebook", n=5),
    "notebook_m16_250k":      dict(task="notebook", target_params=250000),
    "notebook_m16_500k":      dict(task="notebook", target_params=500000),
}
LABELS = {
    "parity": "Parity", "s3": "S3", "dyck": "Dyck-3",
    "notebook_m4": "Notebook, 4 keys", "notebook_m16": "Notebook, 16 keys",
    "notebook_m32": "Notebook, 32 keys", "notebook_n5_m16": "Notebook, 5 notebooks",
    "notebook_n8_m16": "Notebook, 8 notebooks", "nested_return": "Nested Return",
    "nested_notebook_n3_m4": "Nested Notebook, 4 keys", "nested_notebook_n3_m16": "Nested Notebook, 16 keys",
    "nested_notebook_n3_m32": "Nested Notebook, 32 keys", "nested_notebook_n5_m16": "Nested Notebook, 5 notebooks",
    "notebook_m16_250k": "Notebook, 16 keys, 250k parameters",
    "notebook_m16_500k": "Notebook, 16 keys, 500k parameters",
}
TABLE1 = ["parity", "s3", "dyck", "notebook_m16", "notebook_n5_m16", "nested_notebook_n3_m16", "nested_notebook_n5_m16"]

# Named groups of runs for run.py --suite. Each entry: (settings, models).
SUITES = {
    "table1":   (TABLE1, TABLE_ARCHS),
    "position": (["notebook_n5_m16", "nested_notebook_n3_m16"], TABLE_ARCHS),
    "scaling":  (["notebook_m16", "notebook_m16_250k", "notebook_m16_500k"], ARCHS),
    "text":     (["notebook_m4", "notebook_m16", "notebook_m32", "nested_return"], ARCHS),
    "all":      (list(SETTINGS), ARCHS),
}


def make_job(setting, arch, seed, steps=3000, n_eval=512):
    """The job dict that train.py runs. Changing steps or n_eval gives a different id,
    so quick test runs never mix with full ones."""
    if setting not in SETTINGS:
        raise ValueError(f"unknown setting {setting!r}; choose from {', '.join(SETTINGS)}")
    if arch not in ARCHS:
        raise ValueError(f"unknown model {arch!r}; choose from {', '.join(ARCHS)}")
    spec = dict(SETTINGS[setting])
    job = {"id": f"{setting}_{arch}_s{seed}", "setting": setting, "task": spec.pop("task"),
           "arch": arch, "seed": int(seed), "n": spec.pop("n", 3), "m": spec.pop("m", 16),
           "V": 8, "depth": 8, "steps": steps, "batch": 64, "train_len": 32, "n_eval": n_eval}
    job.update(spec)
    if steps != 3000 or n_eval != 512:
        job["id"] += f"_steps{steps}_eval{n_eval}"
    return job


def select(suites=(), settings=(), archs=(), seeds=(), **kw):
    """Jobs in the chosen suites and/or settings, optionally limited to some models and seeds."""
    pairs = []
    for name in suites:
        sts, models = SUITES[name]
        pairs += [(s, a) for s in sts for a in models]
    pairs += [(s, a) for s in settings for a in ARCHS]
    if archs:
        pairs = [(s, a) for s, a in pairs if a in archs]
    seen, jobs = set(), []
    for seed in (seeds or SEEDS):          # seed 0 of everything first
        for s, a in pairs:
            if (s, a, seed) not in seen:
                seen.add((s, a, seed))
                jobs.append(make_job(s, a, seed, **kw))
    return jobs


# ------------------------------------------------------------------ results
def beyond(record, train_len=32):
    """Accuracy at the positions after the training length (33-256 for the notebook and
    nested tasks, 33-128 for the classic ones), weighted by scored tokens per position."""
    acc = record["pos_acc"][train_len:]; counts = record.get("pos_counts", [1]*len(record["pos_acc"]))[train_len:]
    pairs = [(v, n) for v, n in zip(acc, counts) if v is not None and n]
    total = sum(n for _, n in pairs)
    return sum(v*n for v, n in pairs)/total if total else None


# runs.csv columns. acc_train_len: accuracy at the training length (32 operations);
# acc_beyond: accuracy at positions beyond it (the number in Table 1 and Figure 3);
# last_acc: accuracy on the last answer of the longest test; source: "matched baseline"
# (STT, Transformer, LSTM, DeltaProduct on parity/S3/Dyck/Notebook 3x4,16,32: trained
# earlier with the same protocol), "final suite" (all other paper runs) or "rerun" (yours).
FIELDS = ["id", "setting", "arch", "mode", "seed", "n_params", "longest", "acc_train_len",
          "acc_beyond", "last_acc", "train_time_min", "source"]


def result_row(result, mode="primary", uid=None):
    """One runs.csv row. mode 'primary' = the normal test (soft stack for HSTT);
    'hard' = HSTT tested with the discrete stack."""
    job = result["job"]
    evals = result["eval_hard"] if mode == "hard" else result["eval"]
    longest = max(map(int, evals)); record = evals[str(longest)]
    return {"id": uid or job["id"], "setting": job["setting"], "arch": job["arch"], "mode": mode, "seed": job["seed"],
            "n_params": result["n_params"], "longest": longest,
            "acc_train_len": evals[str(job["train_len"])]["token_acc"],
            "acc_beyond": beyond(record, job["train_len"]), "last_acc": record["last_acc"],
            "train_time_min": result["train_time_s"]/60 if result["train_time_s"] is not None else None,
            "source": "rerun"}


def summarize(results_dir):
    """Rebuild results_dir/runs.csv from every results_dir/runs/*.json. Returns the rows."""
    import json
    results_dir = Path(results_dir)
    rows, protocols = [], set()
    for path in sorted((results_dir/"runs").glob("*.json")):
        r = json.loads(path.read_text())
        protocols.add((r["job"].get("steps", 3000), r["job"].get("n_eval", 512)))
        rows.append(result_row(r, uid=path.stem))
        if r.get("eval_hard"):
            rows.append(result_row(r, "hard", uid=path.stem))
    if len(protocols) > 1:
        raise SystemExit(f"{results_dir} mixes runs with different --steps/--n-eval {sorted(protocols)}; "
                         "keep them in separate folders")
    with (results_dir/"runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    return rows


def read_runs(results_dir):
    with (Path(results_dir)/"runs.csv").open() as fh:
        return list(csv.DictReader(fh))


def mean_table(rows, column="acc_beyond", mode="primary"):
    """{(setting, arch): (mean over seeds, number of seeds)}"""
    groups = {}
    for r in rows:
        if r["mode"] == mode and r.get(column) not in (None, ""):
            groups.setdefault((r["setting"], r["arch"]), []).append(float(r[column]))
    return {k: (statistics.mean(v), len(v)) for k, v in groups.items()}


def print_summary(rows):
    """Mean accuracy beyond the training length, in %, for the settings present in rows."""
    table = mean_table(rows)
    hard = mean_table(rows, mode="hard")
    settings = [s for s in SETTINGS if any(k[0] == s for k in table)]
    print(f"\n{'Accuracy beyond training length (%)':38s}" + "".join(f"{NAMES[a]:>17s}" for a in ARCHS) + f"{'HSTT (hard)':>13s}")
    for s in settings:
        cells = "".join(f"{100*table[s, a][0]:16.1f}{'*' if table[s, a][1] < 3 else ' '}" if (s, a) in table
                        else f"{'-':>16s} " for a in ARCHS)
        h = f"{100*hard[s, 'stack'][0]:12.1f}" if (s, "stack") in hard else f"{'-':>12s}"
        print(f"{LABELS[s]:38s}{cells}{h}")
    print("(* = fewer than 3 seeds so far)")


if __name__ == "__main__":
    for name, (sts, models) in SUITES.items():
        print(f"{name:9s} {len(sts)*len(models)*len(SEEDS):4d} runs: {', '.join(sts)}")
