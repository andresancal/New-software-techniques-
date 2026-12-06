#!/usr/bin/env bash
# St Lucia Multiple Times of Day: download one traverse at a time from the Hugging Face mirror, keep only the
# frames the pipeline needs (prep_stlucia.py: first 4 km, every 2nd frame, 320x240) and the GPS file, delete the video.
# Usage: bash get_stlucia.sh 100909_0845 100909_1410        (about 160 MB download and 35 MB kept per traverse)
# Traverses in the mirror: 100909_0845 100909_1000 100909_1210 100909_1410 110909_1545 180809_1545 190809_0845
#                          190809_1410 210809_1000 210809_1210   (DDMMYY_HHMM)
set -e
cd "$(dirname "$0")"
BASE=https://huggingface.co/datasets/medwa126/UQStLuciaMultipleToD/resolve/main
for T in "$@"; do
  D=data/stlucia/$T
  if [ -f "$D/frames.csv" ]; then echo "$T: already extracted"; continue; fi
  mkdir -p "$D"
  curl -fSL --retry 3 --retry-delay 15 -o "$D/fGPS.txt" "$BASE/$T/fGPS.txt"
  curl -fSL --retry 3 --retry-delay 15 -o "$D/webcam_video.avi" "$BASE/$T/webcam_video.avi"
  .venv/bin/python prep_stlucia.py --traverse "$T" --delete-video
done
du -sh data/stlucia
