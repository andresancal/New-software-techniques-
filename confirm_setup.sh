#!/usr/bin/env bash
# Confirms, before the board is used, that this machine gives the stored software-backend numbers.
# Usage: bash confirm_setup.sh                    data, self-test, the draft's table, the five board gates
#        bash confirm_setup.sh tables             the above, then the tables of GardensPoint, COLD and St Lucia again
#        bash confirm_setup.sh gardens cold2 stlucia_mv stlucia cold     the above, then only the tables named
# Runtimes and expected numbers: HANDOFF.md, "Confirm the setup".
# A table is made again by its evaluation script and compared with the stored one, line by line. Lines of the
# pretrained gate and of SALAD are left out of the comparison: their files are not in git. The stored result files are put
# back afterwards, so nothing under runs/ changes except the dry runs of step 4 (their timing columns).
set -e -o pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || { echo "no .venv here: run  bash setup_env.sh  first"; exit 1; }
FAIL=0
TABLES=""
for A in "$@"; do case "$A" in
  tables) TABLES="gardens cold2 stlucia_mv" ;;
  gardens|cold2|stlucia_mv|stlucia|cold) TABLES="$TABLES $A" ;;
  *) echo "unknown argument: $A (tables, gardens, cold2, stlucia_mv, stlucia, cold)"; exit 1 ;;
esac; done

again() {   # again <folder with the stored results> <evaluation script>
  local D=$1 S=$2 T N
  T=$(mktemp -d)
  cp -a "$D" "$T/stored"
  echo "-- $S (log: $T/log)"
  if $PY "$S" > "$T/log" 2>&1; then
    for F in "$T"/stored/*.md; do
      N=$(basename "$F")
      if diff <(grep -v -i -E "pretrained|salad" "$F" | grep -v '^$') <(grep -v -i -E "pretrained|salad" "$D/$N" | grep -v '^$') > "$T/$N.diff"; then
        echo "SAME       $D/$N"
      else
        echo "DIFFERENT  $D/$N"; head -20 "$T/$N.diff"; FAIL=1
      fi
    done
  else
    echo "FAILED     $S"; tail -5 "$T/log"; FAIL=1
  fi
  rm -rf "$D" && cp -a "$T/stored" "$D"          # the stored files back in place
}

echo "== 1. data"
$PY check_data.py
echo "== 2. self-test (no data needed)"
$PY selftest.py | tail -1
echo "== 3. GardensPoint, the draft's table from the saved models"
$PY check_reproduction.py --saved-models | tail -2 || { echo "the draft's table is NOT reproduced"; FAIL=1; }
echo "== 4. the five board gates: they map, and their software runs give the stored scores"
$PY board_runs.py check
$PY board_runs.py software || { echo "NOT five times MATCH"; FAIL=1; }
for W in $TABLES; do
  echo "== table: $W"
  case "$W" in
    gardens)    again runs/v2/gardens    gardens_eval.py ;;
    cold2)      again runs/v2/cold2      cold2_eval.py ;;
    stlucia_mv) again runs/v3/stlucia_mv stlucia_mv_eval.py ;;
    stlucia)    again runs/v2/stlucia    stlucia_eval.py ;;
    cold)       again runs/v2/cold       cold_eval.py ;;
  esac
done
if [ "$FAIL" = 0 ]; then echo "SETUP CONFIRMED"; else echo "SETUP NOT CONFIRMED: see the lines DIFFERENT, FAILED or MISMATCH above"; exit 1; fi
