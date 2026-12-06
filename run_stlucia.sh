#!/usr/bin/env bash
# St Lucia, mapped framing: all gates, 3 seeds, bootstrap intervals. Get the data first: bash get_stlucia.sh ...
# Needs data/stlucia/<traverse>/frames.csv (get_stlucia.sh), or one video and one GPS text file per traverse.
# Usage: bash run_stlucia.sh        (estimate: 1.5 to 2 hours on a laptop CPU with the default 4 km of route)
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "== 1. videos and GPS files -> frames and positions"
$PY prep_stlucia.py
echo "== 2. labels: counts and contact sheets (look at runs/label_check/stlucia_*.png before trusting any number)"
$PY prep_stlucia.py --check
echo "== 3. the gate trained from scratch, 3 seeds per fold"
for F in A B; do for K in 0 1 2; do
  $PY train_gate.py --dataset stlucia --fold $F --seed $K --out runs/v2/stlucia_$F/seed$K
done; done
echo "== 4. the pretrained gate, 3 repeats per fold (it has no seed)"
for F in A B; do for K in 1 2 3; do
  $PY gate_pretrained.py --dataset stlucia --fold $F --out runs/v2/stlucia_$F/pretrained_224_r$K
done; done
echo "== 5. all gates on every query traverse that is present, mapped framing"
$PY stlucia_eval.py
