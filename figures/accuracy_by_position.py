"""Accuracy by position in the sequence (models trained on 32 operations), for
(a) Notebook with 5 notebooks and (b) Nested Notebook with 16 keys; mean of 3 seeds.
This is the figure on page 8 between Figures 2 and 3. Data: the per-run files
RESULTS/runs/<setting>_<model>_s<seed>.json (their accuracy at every position).

    python figures/accuracy_by_position.py        ->  figures/output/accuracy_by_position.png
"""
import json
import re
import statistics

from common import folders, missing, plt, NAMES

RESULTS, OUT = folders(__doc__)
STYLE = {"state": ("black", "-", "o"), "stack": ("black", "--", "s"), "base": ("#8a8a8a", "-", "^"),
         "deltaproduct": ("#8a8a8a", ":", "v"), "lstm": ("#b5b5b5", "-", "x")}
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]


def curve(setting, arch):
    files = sorted(f for f in (RESULTS/"runs").glob(f"{setting}_{arch}_s*.json")
                   if re.fullmatch(rf"{setting}_{arch}_s\d+(_steps\d+_eval\d+)?\.json", f.name))
    if not files:
        missing(f"no runs of {arch} on {setting} in {RESULTS/'runs'}")
    per_seed = []
    for f in files:
        e = json.loads(f.read_text())["eval"]["256"]
        acc, n = e["pos_acc"], e.get("pos_counts", [1] * len(e["pos_acc"]))
        row = []
        for a, b in BINS:
            pairs = [(v, c) for v, c in zip(acc[a:b], n[a:b]) if v is not None and c]
            row.append(100 * sum(v * c for v, c in pairs) / sum(c for _, c in pairs))
        per_seed.append(row)
    return [statistics.mean(col) for col in zip(*per_seed)]


fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
xs = [32, 64, 128, 256]
for ax, (setting, title) in zip(axes, [("notebook_n5_m16", "(a) Notebook, 5 notebooks"),
                                       ("nested_notebook_n3_m16", "(b) Nested Notebook, 16 keys")]):
    ax.axvline(45, color="#9a9a9a", lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.text(47, 3, "beyond training length →", fontsize=7.5, color="#666666")
    for arch, (c, ls, m) in STYLE.items():
        ax.plot(xs, curve(setting, arch), color=c, ls=ls, marker=m, ms=5, lw=1.3,
                mfc="white" if m != "x" else c, label=NAMES[arch])
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels(["1–32", "33–64", "65–128", "129–256"])
    ax.set_xlim(22, 300); ax.set_ylim(0, 105)
    ax.set_xlabel("Position in sequence")
    ax.set_title(title, loc="left", fontsize=10)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.03, 0.42), handlelength=2.4)
fig.tight_layout()
fig.savefig(OUT / "accuracy_by_position.png", dpi=300)
print("wrote", OUT / "accuracy_by_position.png")
