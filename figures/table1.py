"""Table 1 and every other accuracy quoted in the paper.

Writes two Markdown files:
  table1.md       Table 1: accuracy beyond the training length, mean of 3 seeds, best in bold
  all_results.md  every setting and model (at and beyond the training length, seeds, HSTT
                  with the hard stack), plus the depth stress test and stack-action accuracy
                  (the "nesting depth 64" and "learns to reproduce stack operations" claims)
Data: RESULTS/runs.csv and, for the depth test, RESULTS/runs/*.json.

    python figures/table1.py                      ->  figures/output/table1.md, all_results.md
"""
import json
import re
import statistics

from common import folders, missing, NAMES, LABELS, TABLE1, read_runs, mean_table

RESULTS, OUT = folders(__doc__)
if not (RESULTS/"runs.csv").exists():
    missing(f"no {RESULTS/'runs.csv'}")
rows = read_runs(RESULTS)
beyond, at_train = mean_table(rows), mean_table(rows, "acc_train_len")
hard_beyond, hard_train = mean_table(rows, mode="hard"), mean_table(rows, "acc_train_len", "hard")
COLS = ["state", "stack", "base", "lstm", "deltaproduct"]
ALL = COLS + ["hybrid"]
pct = lambda x: f"{100*x:.1f}"

# ---------------------------------------------------------------- Table 1
lines = ["# Table 1", "",
         "Accuracy (%) beyond the training length (positions 33-128 for Parity, S3 and Dyck-3; "
         "33-256 for the notebook tasks), mean of 3 seeds. HSTT uses the soft stack. Best in bold.", "",
         "| Task | " + " | ".join(NAMES[a] for a in COLS) + " |", "|---" * (len(COLS)+1) + "|"]
done = 0
for s in TABLE1:
    vals = {a: beyond[s, a][0] for a in COLS if (s, a) in beyond}
    if not vals:
        continue
    done += 1
    best = max(round(100*v, 1) for v in vals.values())
    cells = [("-" if a not in vals else f"**{pct(vals[a])}**" if round(100*vals[a], 1) == best else pct(vals[a]))
             for a in COLS]
    lines.append(f"| {LABELS[s]} | " + " | ".join(cells) + " |")
if not done:
    missing(f"none of Table 1's settings are in {RESULTS/'runs.csv'}")
(OUT/"table1.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("wrote", OUT/"table1.md")

# ----------------------------------------------------------- all results
def cell(table, s, a):
    if (s, a) not in table:
        return "-"
    v, n = table[s, a]
    return pct(v) + ("" if n == 3 else f" ({n} seeds)")

settings = [s for s in LABELS if any(k[0] == s for k in beyond)]
out = ["# All results", "",
       "Mean of 3 seeds, in %. *Beyond* = positions after the 32 training operations (as in Table 1); "
       "*at 32* = test sequences of the training length. HSTT (hard) = HSTT tested with the discrete stack.", ""]
for title, table, hard in (("Accuracy beyond the training length", beyond, hard_beyond),
                           ("Accuracy at the training length (32 operations)", at_train, hard_train)):
    out += [f"## {title}", "", "| Setting | " + " | ".join(NAMES[a] for a in ALL) + " | HSTT (hard) |",
            "|---" * (len(ALL)+2) + "|"]
    for s in settings:
        out.append(f"| {LABELS[s]} | " + " | ".join(cell(table, s, a) for a in ALL) + f" | {cell(hard, s, 'stack')} |")
    out.append("")

# per-seed values for the settings the text discusses seed by seed
out += ["## Per seed (beyond the training length)", "", "| Setting | Model | Seeds 0, 1, 2 |", "|---|---|---|"]
for s, a in (("notebook_m32", "state"), ("nested_return", "stack"), ("notebook_m16", "state"),
             ("notebook_m16_500k", "state")):
    v = sorted(((int(r["seed"]), float(r["acc_beyond"])) for r in rows
                if r["setting"] == s and r["arch"] == a and r["mode"] == "primary"))
    if v:
        out.append(f"| {LABELS[s]} | {NAMES[a]} | " + ", ".join(pct(x) for _, x in v) + " |")
out.append("")

# depth stress test and stack actions, from the per-run files
runs = {}
for f in sorted((RESULTS/"runs").glob("*.json")):
    m = re.fullmatch(r"(.+)_(state|stack|base|lstm|deltaproduct|hybrid)_s(\d+)(_steps\d+_eval\d+)?\.json", f.name)
    if m:
        runs.setdefault((m[1], m[2]), []).append(json.loads(f.read_text()))
depth = sorted(((k, v) for k, v in runs.items() if all(r.get("depth_eval") for r in v)),
               key=lambda kv: (list(LABELS).index(kv[0][0]) if kv[0][0] in LABELS else 99, ALL.index(kv[0][1])))
if depth:
    ds = sorted({int(d) for _, v in depth for r in v for d in r["depth_eval"]})
    out += ["## Depth stress test", "",
            "Test sequences of 256 operations in which every sequence reaches exactly the given nesting "
            "depth (training sequences reach at most 8). HSTT uses the hard stack here. Accuracy in %, mean of 3 seeds.", "",
            "| Setting | Model | " + " | ".join(f"depth {d}" for d in ds) + " |", "|---" * (len(ds)+2) + "|"]
    for (s, a), v in depth:
        accs = [f'{100*statistics.mean(r["depth_eval"][str(d)]["token_acc"] for r in v):.2f}' if all(str(d) in r["depth_eval"] for r in v)
                else "-" for d in ds]
        out.append(f"| {LABELS.get(s, s)} | {NAMES[a]} | " + " | ".join(accs) + " |")
    out.append("")
stack = [(k, v) for k, v in runs.items() if k[1] == "stack" and all("stack_action_acc" in r["eval_hard"].get("256", {}) for r in v)]
if stack:
    out += ["## HSTT stack actions", "",
            "How often each layer's stack controller chooses the true push / pop / no-op (hard stack, "
            "length 256). The controller is never told the true actions.", "",
            "| Setting | Seed | Layer 1 | Layer 2 |", "|---|---|---|---|"]
    for (s, a), v in stack:
        for r in v:
            acc = r["eval_hard"]["256"]["stack_action_acc"]
            out.append(f"| {LABELS.get(s, s)} | {r['job']['seed']} | {pct(acc['0'])} | {pct(acc['1'])} |")
    out.append("")
(OUT/"all_results.md").write_text("\n".join(out))
print("wrote", OUT/"all_results.md")
