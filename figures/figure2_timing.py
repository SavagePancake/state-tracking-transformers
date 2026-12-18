"""Figure 2: (a) training time for 3,000 steps and (b) inference time per sequence of
length 256, each model on one CPU thread, Nested Notebook (16 keys). HSTT trains with the
soft stack and is timed at inference with the hard stack. Data: RESULTS/timing.json,
written by figures/benchmark_timing.py (times depend on the computer).

    python figures/figure2_timing.py              ->  figures/output/figure2_timing.png
"""
import json

from common import folders, missing, plt, NAMES

RESULTS, OUT = folders(__doc__)
path = RESULTS/"timing.json"
if not path.exists():
    missing(f"no {path}; run figures/benchmark_timing.py --results {RESULTS}")
rows = json.loads(path.read_text())
by = {r["arch"]: r for r in rows if r["setting"] == "nested_notebook_n3_m16"}
ORDER = ["state", "stack", "base", "lstm", "deltaproduct"]
names = [NAMES[a] for a in ORDER]
train = [by[a]["train_min_3000"] for a in ORDER]
infer = [by[a]["infer_ms_per_seq"].get("hard", by[a]["infer_ms_per_seq"].get("primary")) for a in ORDER]
colors = ["#4a4a4a" if a in ("state", "stack") else "#bdbdbd" for a in ORDER]

fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
x = range(len(names))
for ax, vals, label, tag in [(axes[0], train, "Training time (min)", "(a)"),
                             (axes[1], infer, "Inference time (ms / sequence)", "(b)")]:
    ax.bar(x, vals, width=0.6, color=colors, edgecolor="black", linewidth=0.6)
    for xi, v in zip(x, vals):
        ax.text(xi, v + max(vals) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel(label); ax.set_ylim(0, max(vals) * 1.15)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_title(tag, loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "figure2_timing.png", dpi=300)
print("wrote", OUT / "figure2_timing.png")
