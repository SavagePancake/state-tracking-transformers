"""Shared settings for the figure scripts: command-line folders, names and style."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
from experiments import NAMES, LABELS, TABLE1, read_runs, mean_table  # noqa: E402,F401

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 10, "axes.linewidth": 0.8})


def folders(description):
    """--results: folder with runs.csv, runs/ and timing.json (default: the paper's results/).
    --out: where to save the output (default figures/output for the paper's results,
    otherwise RESULTS/figures, so the paper's figures are never overwritten)."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out is None:
        paper = a.results.resolve() == (ROOT/"results").resolve()
        a.out = ROOT/"figures"/"output" if paper else a.results/"figures"
    a.out.mkdir(parents=True, exist_ok=True)
    return a.results, a.out


def missing(what):
    """Stop with a clear message when the results folder lacks the runs a figure needs."""
    sys.exit(f"skipped: {what}")
