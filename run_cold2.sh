#!/usr/bin/env bash
# COLD, second protocol: every light condition in training, two splits of the rooms, 3 settings x 3 seeds, scaled steps.
# Needs: bash get_cold.sh   and
#   bash get_cold.sh cold-freiburg/part_a/seq2_cloudy1 cold-freiburg/part_a/seq2_sunny1 \
#        cold-freiburg/part_b/seq3_cloudy1 cold-freiburg/part_b/seq3_sunny1 cold-saarbruecken/part_a/seq1_night1
# Usage: bash run_cold2.sh [parallel trainings, default 4]      (about 3 hours on 4 CPU cores)
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
N=${1:-4}
mkdir -p runs/v2/logs
echo "== 1. labels, leakage test, map and contact sheets (runs/label_check/cold2_*.png)"
$PY cold2_check.py
echo "== 2. settings 1, all, all_notmap; splits A and B; seeds 0, 1, 2; steps scaled with the number of training images"
for V in all_notmap all 1; do for F in A B; do for K in 0 1 2; do echo "$F $V $K"; done; done; done | xargs -P "$N" -L 1 bash -c '
  O=runs/v2/cold2_$0_$1/seed$2
  [ -f $O/train_report.json ] || '"$PY"' train_gate.py --dataset cold2 --fold $0 --views $1 --seed $2 --scale-steps --out $O > runs/v2/logs/cold2_$0_$1_seed$2.log 2>&1 || echo "FAILED $0 $1 $2"'
echo "== 3. all gates on the held-out runs and on the extended path"
$PY cold2_eval.py
