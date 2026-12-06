#!/usr/bin/env bash
# COLD, several real views per keyframe: labels and leakage test, 3 view settings x 3 seeds, all gates on the held-out runs.
# Needs the data: bash get_cold.sh     Usage: bash run_cold.sh     (about 50 minutes on 4 CPU cores)
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "== 1. runs, views per keyframe, labels, leakage test, contact sheets (runs/label_check/cold_*.png)"
$PY prep_cold.py --check
echo "== 2. the same network with 1, 2 and all views per keyframe, 3 seeds each"
for V in 1 2 all; do for K in 0 1 2; do
  $PY train_gate.py --dataset cold --views $V --seed $K --out runs/v2/cold_v$V/seed$K
done; done
echo "== 3. all gates on the held-out runs"
$PY cold_eval.py
