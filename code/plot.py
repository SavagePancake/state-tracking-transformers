"""Aggregate results/*.json into a summary table and a comparison figure.

python plot.py results/ figures/
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

ARCH = {"base": "Transformer", "state": "State-Tracking Transformer",
        "stack": "Stack + State Transformer"}
COLOR = {"base": "#9E9E9E", "state": "#3C78D8", "stack": "#E69138"}
TASK = {"parity": "Parity", "s3": "S3 permutations", "dyck": "Dyck-3 brackets"}
CHANCE = {"parity": 0.5, "s3": 1 / 6, "dyck": None}

# serif face that matches the deck (Tinos / Times New Roman metrics)
for f in ["Tinos", "Liberation Serif", "Times New Roman", "DejaVu Serif"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#B7B7B7", "axes.labelcolor": "#1A1A1A",
                     "xtick.color": "#4D4D4D", "ytick.color": "#4D4D4D"})

runs = defaultdict(list)
for fn in glob.glob(os.path.join(RES, "*.json")):
    r = json.load(open(fn))
    runs[(r["args"]["task"], r["args"]["arch"])].append(r)

lengths = [32, 64, 128]
summary = {}
for (task, arch), rs in sorted(runs.items()):
    for key in ["eval", "eval_hard"]:
        if key not in rs[0]:
            continue
        accs = np.array([[r[key][str(L)]["token_acc"] for L in lengths] for r in rs])
        summary[f"{task}|{arch}|{key}"] = {
            "n_seeds": len(rs), "lengths": lengths,
            "mean": accs.mean(0).round(4).tolist(), "min": accs.min(0).round(4).tolist(),
            "max": accs.max(0).round(4).tolist(), "n_params": rs[0]["n_params"],
            "train_time_s": float(np.mean([r["train_time_s"] for r in rs]))}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

# ---- table
lines = ["| Task | Model | params | seeds | acc @32 (train) | acc @64 | acc @128 |", "|---|---|---|---|---|---|---|"]
for task in TASK:
    for arch in ARCH:
        k = f"{task}|{arch}|eval"
        if k not in summary:
            continue
        s = summary[k]
        cells = [f"{m*100:.1f} ({lo*100:.1f}–{hi*100:.1f})" for m, lo, hi in zip(s["mean"], s["min"], s["max"])]
        lines.append(f"| {TASK[task]} | {ARCH[arch]} | {s['n_params']:,} | {s['n_seeds']} | " + " | ".join(cells) + " |")
        kh = f"{task}|{arch}|eval_hard"
        if kh in summary:
            s = summary[kh]
            cells = [f"{m*100:.1f} ({lo*100:.1f}–{hi*100:.1f})" for m, lo, hi in zip(s["mean"], s["min"], s["max"])]
            lines.append(f"| {TASK[task]} | {ARCH[arch]}, hard arg-max stack at test time | | | " + " | ".join(cells) + " |")
open(os.path.join(OUT, "results_table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- figure 1: accuracy vs test length, one panel per task
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, task in zip(axes, TASK):
    ax.axvspan(28, 36, color="#C9DAF8", alpha=0.5, lw=0)
    ax.text(32, 0.02, "train\nlength", ha="center", va="bottom", fontsize=9, color="#4D4D4D")
    if CHANCE[task]:
        ax.axhline(CHANCE[task], color="#B7B7B7", lw=1, ls=(0, (4, 3)))
        ax.text(38, CHANCE[task] + 0.015, "chance", ha="left", fontsize=9, color="#4D4D4D")
    for arch in ARCH:
        k = f"{task}|{arch}|eval"
        if k not in summary:
            continue
        s = summary[k]
        ax.fill_between(lengths, s["min"], s["max"], color=COLOR[arch], alpha=0.15, lw=0)
        ax.plot(lengths, s["mean"], "-o", color=COLOR[arch], lw=2, ms=6, label=ARCH[arch])
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [str(L) for L in lengths])
    ax.set_xlim(26, 140)
    ax.set_ylim(0, 1.04)
    ax.set_title(TASK[task], fontsize=13, color="#1A1A1A")
    ax.set_xlabel("test sequence length")
    ax.grid(axis="y", color="#EEEEEE", lw=0.8)
axes[0].set_ylabel("per-token accuracy")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11,
           bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "accuracy_vs_length.png"), dpi=200, bbox_inches="tight")

# ---- figure 2: grouped bars at 4x the training length (the slide graph)
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(len(TASK))
w = 0.26
for i, arch in enumerate(ARCH):
    vals, err_lo, err_hi = [], [], []
    for task in TASK:
        s = summary.get(f"{task}|{arch}|eval")
        vals.append(s["mean"][-1]); err_lo.append(s["mean"][-1] - s["min"][-1]); err_hi.append(s["max"][-1] - s["mean"][-1])
    bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=COLOR[arch], label=ARCH[arch])
    ax.errorbar(x + (i - 1) * w, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#4D4D4D", lw=1, capsize=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, 0.03, f"{v*100:.0f}", ha="center", va="bottom",
                fontsize=10, color="white" if arch == "state" else "#1A1A1A", fontweight="bold")
ax.set_xticks(x, list(TASK.values()))
ax.set_ylim(0, 1.05)
ax.set_ylabel("accuracy at 4× training length")
ax.grid(axis="y", color="#EEEEEE", lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12), fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "length_generalization_bars.png"), dpi=200, bbox_inches="tight")
print("saved figures to", OUT)
