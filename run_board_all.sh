#!/usr/bin/env bash
# Everything that needs the AKD1000, in one command. Stops at the first step that fails.
#   1. check_board.py           the board is visible and its power meter can be read
#   2. board_runs.py check      the five gates load and map (AKD1000 device model, MapMode.Minimal)
#   3. board_runs.py software   only if a software dry run is missing (the thresholds come from the dry runs)
#   4. board_runs.py board      GardensPoint folds A and B, COLD protocol 2 splits A and B, St Lucia several views
#                               split A, on the board
#                               -> runs/v2/board_<name>/  (name: gardens_A gardens_B cold2_A cold2_B stlucia_mv_A)
#   5. energy_report.py         per run; uses runs/v2/salad_<name>/salad_results.json (GPU) if it is there
# Usage: bash run_board_all.sh        Details and what to check when a step fails: BOARD_CHECKLIST.md
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
NAMES="gardens_A gardens_B cold2_A cold2_B stlucia_mv_A"
mkdir -p runs/v2/logs
echo "== 1. the board"
$PY check_board.py
echo "== 2. the five gates"
$PY board_runs.py check
echo "== 3. software dry runs (thresholds)"
if [ -f runs/v2/dry_gardens_A/results.json ] && [ -f runs/v2/dry_gardens_B/results.json ] \
   && [ -f runs/v3/dry_cold2_A/results.json ] && [ -f runs/v3/dry_cold2_B/results.json ] \
   && [ -f runs/v3/dry_stlucia_mv_A/results.json ]; then
  echo "all five are there"
else
  $PY board_runs.py software
fi
echo "== 4. the five runs on the board"
$PY board_runs.py board 2>&1 | tee runs/v2/logs/board_runs.log
[ "${PIPESTATUS[0]}" = 0 ] || exit 1
echo "== 5. energy reports"
for N in $NAMES; do
  echo "-- $N"
  if [ -f runs/v2/salad_$N/salad_results.json ]; then
    $PY energy_report.py --gate-run runs/v2/board_$N --salad runs/v2/salad_$N --out runs/v2/board_$N
  else
    $PY energy_report.py --gate-run runs/v2/board_$N --out runs/v2/board_$N
  fi
done
echo "done: runs/v2/board_{gardens_A,gardens_B,cold2_A,cold2_B,stlucia_mv_A}/"
