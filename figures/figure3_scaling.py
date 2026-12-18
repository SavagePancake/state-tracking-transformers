"""Figure 3: accuracy beyond the training length against model size (about 120k, 250k
and 500k parameters) on the Notebook task with 16 keys. Markers: mean of 3 seeds; bars:
lowest to highest seed. Data: RESULTS/runs.csv.

    python figures/figure3_scaling.py             ->  figures/output/figure3_scaling.png
"""
import statistics

from common import folders, missing, plt, NAMES, read_runs

RESULTS, OUT = folders(__doc__)
if not (RESULTS/"runs.csv").exists():
    missing(f"no {RESULTS/'runs.csv'}")
rows = [r for r in read_runs(RESULTS) if r["mode"] == "primary"]
sizes = [("notebook_m16", 120), ("notebook_m16_250k", 250), ("notebook_m16_500k", 500)]
style = {"state": ("black", "-", "o"), "stack": ("black", "--", "s"),
         "base": ("#8a8a8a", "-", "^"), "hybrid": ("#8a8a8a", "--", "D"),
         "deltaproduct": ("#8a8a8a", ":", "v"), "lstm": ("#b5b5b5", "-", "x")}
fig, ax = plt.subplots(figsize=(4.6, 3.1))
ax.axhline(45.3, color="#9a9a9a", lw=0.8, ls=(0, (4, 3)), zorder=0)
ax.text(160, 48.5, "no tracking (45.3%)", fontsize=7.5, color="#6a6a6a", ha="left")
ends = {}
for arch, (c, ls, m) in style.items():
    xs, ys, lo, hi = [], [], [], []
    for setting, p in sizes:
        v = [100 * float(r["acc_beyond"]) for r in rows if r["setting"] == setting and r["arch"] == arch]
        if not v:
            missing(f"no runs of {arch} on {setting} in {RESULTS/'runs.csv'} (run: python code/run.py --suite scaling)")
        xs.append(p); ys.append(statistics.mean(v)); lo.append(min(v)); hi.append(max(v))
    ax.errorbar(xs, ys, yerr=[[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]],
                color=c, ls=ls, marker=m, ms=5, lw=1.3, capsize=2, elinewidth=0.7, mfc="white" if m != "x" else c)
    ends[arch] = ys[-1]
# direct labels at the right end, nudged apart
placed = []
for arch, y in sorted(ends.items(), key=lambda kv: kv[1]):
    yy = y
    while any(abs(yy - p) < 4.2 for p in placed): yy += 4.2
    placed.append(yy)
    ax.text(515, yy + (2.5 if arch in ("base", "hybrid", "deltaproduct") else 0), NAMES[arch], va="center", fontsize=8)
ax.set_xticks([120, 250, 500]); ax.set_xticklabels(["120k", "250k", "500k"])
ax.set_xlim(100, 640); ax.set_ylim(0, 105)
ax.set_xlabel("Parameters"); ax.set_ylabel("Accuracy beyond training length (%)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "figure3_scaling.png", dpi=300)
print("wrote", OUT / "figure3_scaling.png")
