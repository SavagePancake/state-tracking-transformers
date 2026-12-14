#!/bin/sh
# Reproduce every run (3 architectures x 3 tasks x 3 seeds) and the figures.
# Run from the top folder of the project:  P=4 sh code/run_all.sh
# CPU only; about 1.5 CPU-hours in total. P = number of parallel jobs.
P=${P:-4}
mkdir -p results logs
for a in stack state base; do for s in 0 1 2; do for t in parity s3 dyck; do echo "$t $a $s"; done; done; done |
  xargs -P "$P" -L 1 sh -c 'python code/train.py --task $0 --arch $1 --seed $2 --out results > logs/$0_$1_s$2.log 2>&1'
python code/plot.py results figures
