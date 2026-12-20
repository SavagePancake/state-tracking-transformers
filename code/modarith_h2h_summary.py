"""Summarise modarith_h2h.py results next to the first head-to-head (paper RNN and STT).

python modarith_h2h_summary.py RESULTS_DIR h2h_100k_summary.csv OUT.csv
Adds one row per HSTT seed and stack mode, with the same columns as h2h_100k_summary.csv."""
import csv, glob, json, os, sys
import numpy as np


def rows_for(path):
    r = json.load(open(path))
    late = r["train_log"][-5:]
    for mode, ev in r["eval"].items():
        acc = {int(k): v for k, v in ev["acc_by_len"].items()}
        band = lambda lo, hi: np.mean([v for L, v in acc.items() if lo <= L <= hi])
        name = {"stack": "hstt", "state": "stt"}[r["model"]] + ("" if mode == "none" else f"_{mode}")
        yield {"model": name, "params": r["n_params"], "seed": r["args"]["seed"],
               "steps": r["args"]["steps"], "score_41_500": round(ev["score"], 3),
               "acc_41_60": round(band(41, 60), 3), "acc_100_200": round(band(100, 200), 3),
               "acc_400_500": round(band(400, 500), 3),
               "late_train_acc": round(float(np.mean([e["train_acc"] for e in late])), 3)}


def main(res_dir, base_csv, out_csv):
    base = list(csv.DictReader(open(base_csv)))
    new = [row for p in sorted(glob.glob(os.path.join(res_dir, "*.json"))) for row in rows_for(p)]
    fields = list(base[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in base + new:
            w.writerow(row)
    groups = {}
    for row in base + new:
        if row["score_41_500"] != "":
            groups.setdefault(row["model"], []).append(float(row["score_41_500"]))
    for m, v in groups.items():
        print(f"{m:26s} mean {np.mean(v):.3f}  best {max(v):.3f}  n={len(v)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
