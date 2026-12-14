#!/bin/bash
# One line of jobs.txt per array task, one CPU each.  From the top folder of the repository:
#
#   python code/make_jobs.py
#   mkdir -p logs
#   sbatch --array=1-$(wc -l < jobs.txt) code/grid.slurm
#
# Add --partition=... (or other options) if your cluster needs them.
# Results land in results/notebook_game and results/rnn_baselines.
#SBATCH --job-name=notebook-grid
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_%A_%a.out

CMD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" jobs.txt)
echo "$CMD"
python code/run_jobs.py <(echo "$CMD") --workers 1
