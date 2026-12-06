#!/usr/bin/env bash
# COLD-Freiburg, part A, standard path: stream one run at a time, keep only the perspective camera images
# (reduced, with their poses), never store the archive. About 300 MB read and 35 MB kept per run.
# Usage: bash get_cold.sh                       the ten runs of the standard path (3 cloudy, 3 night, 4 sunny)
#        bash get_cold.sh seq1_cloudy1 seq1_sunny2
#        bash get_cold.sh cold-freiburg/part_a/seq2_cloudy1 cold-saarbruecken/part_a/seq1_night1
#          (other paths, parts and laboratories; saved as seq2_cloudy1 and saarbruecken_seq1_night1)
set -e
cd "$(dirname "$0")"
BASE=https://www.cas.kth.se/COLD/db/cold-freiburg/part_a
RUNS=${@:-seq1_cloudy1 seq1_cloudy2 seq1_cloudy3 seq1_night1 seq1_night2 seq1_night3 seq1_sunny1 seq1_sunny2 seq1_sunny3 seq1_sunny4}
for R in $RUNS; do
  URL="$BASE/$R.tar"
  case "$R" in */*)                             # <lab>/<part>/<run>: a run of another part or another laboratory
    URL="https://www.cas.kth.se/COLD/db/$R.tar"
    case "$R" in cold-freiburg/*) R="${R##*/}" ;; *) L="${R%%/*}"; R="${L#cold-}_${R##*/}" ;; esac ;;
  esac
  if [ -f "data/cold/$R/frames.csv" ]; then echo "$R: already extracted"; continue; fi
  # the reader stops after the camera images, which ends the download early: curl's exit code 23 is expected.
  # A stream that breaks before that (connection reset) is started again, up to 3 times.
  for TRY in 1 2 3; do
    (curl -sSL --retry 3 --retry-delay 15 "$URL" || true) | .venv/bin/python -I prep_cold.py --extract "$R" && break
    rm -rf "data/cold/$R"
    if [ "$TRY" = 3 ]; then echo "$R: the download broke 3 times. Run the same command again later."; exit 1; fi
    echo "$R: the download broke (attempt $TRY of 3), starting it again in 20 s"; sleep 20
  done
done
du -sh data/cold
