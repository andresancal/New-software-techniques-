#!/usr/bin/env bash
# St Lucia, several views per keyframe: all four traverses in training, parts of each held out, two splits, 3 seeds.
# Needs: bash get_stlucia.sh 100909_0845 100909_1000 100909_1210 100909_1410
# Usage: bash run_stlucia_mv.sh [parallel trainings, default 3]      (about 1 hour on 4 CPU cores)
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
N=${1:-3}
mkdir -p runs/v3/logs
echo "== 1. segments, labels, leakage test, map and contact sheets (runs/label_check/stlucia_mv_*.png)"
$PY stlucia_mv_check.py
echo "== 2. splits A and B, seeds 0, 1, 2; steps scaled with the number of training images"
for F in A B; do for K in 0 1 2; do echo "$F $K"; done; done | xargs -P "$N" -L 1 bash -c '
  O=runs/v3/stlucia_mv_$0/seed$1
  [ -f $O/train_report.json ] || '"$PY"' train_gate.py --dataset stlucia_mv --fold $0 --seed $1 --scale-steps --out $O > runs/v3/logs/stlucia_mv_$0_seed$1.log 2>&1 || echo "FAILED $0 $1"'
echo "== 3. the gates, SAD and HOG on the held-out frames of every traverse"
$PY stlucia_mv_eval.py
