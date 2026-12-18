"""Rebuild every figure and table of the paper from a results folder (takes seconds).

    python figures/make_all.py                          # from the paper's results -> figures/output/
    python figures/make_all.py --results new_results    # from your own runs -> new_results/figures/

A figure whose runs are missing from the folder is skipped with a message.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["figure1_architecture.py", "figure2_timing.py", "accuracy_by_position.py",
           "figure3_scaling.py", "table1.py"]
failed = 0
for script in SCRIPTS:
    print(f"--- {script}", flush=True)
    rc = subprocess.call([sys.executable, str(HERE/script), *sys.argv[1:]])
    failed += rc != 0
sys.exit(1 if failed == len(SCRIPTS) else 0)
