"""Collect the run JSONs into the two summary tables.

From the top folder of the repository:

    python code/summarize.py

writes
  results/notebook_summary.csv       per model, m and test length: mean / min / max accuracy over
                                     seeds, the number of seeds, and the error split (share of
                                     lookups on keys whose three values differ that were right,
                                     took the wrong notebook's value, or gave another value)
  results/earlier_tasks_summary.csv  parity, S3 and Dyck, per model and length, mean / min / max
                                     over seeds: the transformer and State-Tracking Transformer
                                     runs in results/*.json plus the recurrent baselines
                                     (RNN, LSTM, DeltaNet, DeltaProduct) in results/rnn_baselines/
"""
import glob, json, os
import pandas as pd

NAMES = {"base": "Transformer", "state": "State-Tracking Transformer",
         "rnn": "Recurrence only (no attention)", "deltanet": "DeltaNet", "deltaproduct": "DeltaProduct", "lstm": "LSTM"}
ORDER = {"state": 0, "base": 1, "deltanet": 2, "deltaproduct": 3, "rnn": 4, "lstm": 5}


def load(folder):
    """One row per (run, test length)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        r = json.load(open(f))
        a = r["args"]
        for L, e in r["eval"].items():
            row = {"task": r.get("task", a["task"]), "arch": a["arch"], "seed": a["seed"],
                   "m": a.get("m") if a["task"] == "notebook" else None, "length": int(L),
                   "acc": e["token_acc"], "last_acc": e["last_acc"], "n_params": r.get("n_params"),
                   "train_time_s": r.get("train_time_s"), "file": os.path.basename(f)}
            if "split" in e:
                s = e["split"]
                row.update(distinct=s["distinct"], right=s["distinct_correct"] / s["distinct"],
                           wrong_notebook=s["tracking_err"] / s["distinct"],
                           other_wrong=s["lookup_err"] / s["distinct"])
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df, keys, extra=()):
    """Mean / min / max accuracy over seeds (and the mean of any `extra` columns)."""
    agg = {"acc": ["mean", "min", "max", "count"]}
    for c in extra:
        agg[c] = "mean"
    out = df.groupby(keys).agg(agg)
    out.columns = ["acc_mean", "acc_min", "acc_max", "n_seeds"] + [f"{c}_mean" for c in extra]
    out = out.reset_index()
    out["model"] = out["arch"].map(NAMES)
    return out


def _sort(df, keys):
    return df.sort_values(keys, key=lambda s: s.map(ORDER) if s.name == "arch" else s)


def notebook_table(folder="results/notebook_game"):
    nb = load(folder)
    t = summarize(nb, ["m", "arch", "length"], extra=("right", "wrong_notebook", "other_wrong", "last_acc"))
    t["n_params"] = t.apply(lambda r: int(nb[(nb.m == r.m) & (nb.arch == r.arch)].n_params.iloc[0]), axis=1)
    cols = ["model", "arch", "m", "length", "n_seeds", "acc_mean", "acc_min", "acc_max",
            "right_mean", "wrong_notebook_mean", "other_wrong_mean", "n_params"]
    return _sort(t[cols], ["m", "arch", "length"])


def earlier_tasks_table(earlier="results", rnn="results/rnn_baselines"):
    prev = load(earlier)
    prev = prev[prev.arch.isin(["base", "state"])]          # the stack model is left out
    df = pd.concat([prev, load(rnn)], ignore_index=True)
    t = summarize(df, ["task", "arch", "length"])
    t["n_params"] = t.apply(lambda r: int(df[(df.task == r.task) & (df.arch == r.arch)].n_params.iloc[0]), axis=1)
    t["source"] = t.arch.map({"base": "results/", "state": "results/",
                              "rnn": "results/rnn_baselines/", "deltanet": "results/rnn_baselines/", "deltaproduct": "results/rnn_baselines/",
                              "lstm": "results/rnn_baselines/"})
    cols = ["task", "model", "arch", "length", "n_seeds", "acc_mean", "acc_min", "acc_max", "n_params", "source"]
    return _sort(t[cols], ["task", "arch", "length"])


if __name__ == "__main__":
    notebook_table().round(4).to_csv("results/notebook_summary.csv", index=False)
    earlier_tasks_table().round(4).to_csv("results/earlier_tasks_summary.csv", index=False)
    print("wrote results/notebook_summary.csv and results/earlier_tasks_summary.csv")
