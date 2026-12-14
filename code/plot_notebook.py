"""Draw figures/notebook_results.png: accuracy on the notebook game against stream length,
one panel per m, for all six models (thick line = mean of 3 seeds, thin lines = each seed).

From the top folder of the repository:

    python code/plot_notebook.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from summarize import load

ORDER = ["state", "base", "deltanet", "deltaproduct", "rnn", "lstm"]
LABEL = {"state": "State-Tracking Transformer (ours)", "base": "Transformer",
         "deltanet": "DeltaNet", "deltaproduct": "DeltaProduct", "rnn": "Recurrence, no attention", "lstm": "LSTM"}
COLOR = {"state": "#1b6ca8", "base": "#a98261", "deltanet": "#7d5ba6", "deltaproduct": "#c0508a", "rnn": "#476a47", "lstm": "#855050"}
MARK = {"state": "o", "base": "s", "deltanet": "v", "deltaproduct": "P", "rnn": "^", "lstm": "D"}
CHANCE = 1 / 8                    # 8 values per key
NO_TRACK = 0.453125               # find the key in all 3 notebooks, pick the most common value

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
    "legend.fontsize": 8, "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "savefig.dpi": 400, "savefig.bbox": "tight",
})


def main(folder="results/notebook_game", path="figures/notebook_results.png"):
    nb = load(folder)
    ms, Ls = sorted(nb.m.unique()), sorted(nb.length.unique())
    fig, axes = plt.subplots(1, len(ms), figsize=(7.2, 3.2), sharey=True)
    for i, (ax, m) in enumerate(zip(axes, ms)):
        d = nb[nb.m == m]
        for arch in ORDER[::-1]:
            da = d[d.arch == arch]
            lw, z = (2.0, 4) if arch == "state" else (1.3, 3)
            for _, ds in da.groupby("seed"):
                ds = ds.sort_values("length")
                ax.plot(ds.length, 100 * ds.acc, color=COLOR[arch], lw=0.7, alpha=0.45, zorder=z - 1)
            mean = da.groupby("length").acc.mean()
            ax.plot(mean.index, 100 * mean.values, color=COLOR[arch], lw=lw, marker=MARK[arch],
                    ms=3.4, zorder=z)
        ax.axhline(100 * NO_TRACK, color="0.5", lw=0.8, ls="--", zorder=1)
        ax.axhline(100 * CHANCE, color="0.5", lw=0.8, ls=":", zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ls)
        ax.set_xticklabels([str(L) for L in Ls])
        ax.minorticks_off()
        ax.set_ylim(0, 104)
        ax.set_xlim(Ls[0] / 1.15, Ls[-1] * 1.15)
        ax.set_title(f"m = {m} keys per notebook")
        if i == 0:
            ax.set_ylabel("Correct lookups (%)")
        ax.text(-0.16, 1.04, "abc"[i], transform=ax.transAxes, fontsize=10, fontweight="bold",
                ha="left", va="bottom")
    fig.supxlabel("Stream length (shuffles; trained on 32)", fontsize=9)
    handles = [Line2D([], [], color=COLOR[a], lw=2.0 if a == "state" else 1.3, marker=MARK[a], ms=3.4)
               for a in ORDER]
    handles += [Line2D([], [], color="0.5", lw=0.8, ls="--"), Line2D([], [], color="0.5", lw=0.8, ls=":")]
    labels = [LABEL[a] for a in ORDER] + ["Key found, top unknown (45.3%)", "Chance (12.5%)"]
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
