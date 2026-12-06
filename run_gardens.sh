#!/usr/bin/env bash
# GardensPoint, mapped framing: reproduction check of the draft first, then all gates.
# Needs data/gardenspoint/{day_left,day_right,night_right}/Image000.jpg ... Image199.jpg
# Usage: bash run_gardens.sh        (about 45 minutes on a laptop CPU)
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "== 1. do the draft's numbers reproduce? (saved models, no training)"
$PY check_reproduction.py --saved-models || echo "== the reproduction check did not pass: read its output before using the numbers below"
echo "== 2. the gate trained from scratch, 3 seeds per fold"
for F in A B; do for K in 0 1 2; do
  $PY train_gate.py --dataset gardens --fold $F --seed $K --out runs/v2/gardens_$F/seed$K
done; done
echo "== 3. the pretrained gate, 3 repeats per fold (it has no seed)"
for F in A B; do for K in 1 2 3; do
  $PY gate_pretrained.py --dataset gardens --fold $F --out runs/v2/gardens_$F/pretrained_224_r$K
done; done
echo "== 4. all gates, mapped framing, day_right and night_right (the hard case)"
$PY gardens_eval.py
