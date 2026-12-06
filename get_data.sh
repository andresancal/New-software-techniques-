#!/usr/bin/env bash
# Downloads the three datasets the board runs and the result tables need, into data/ (never committed).
# Usage: bash get_data.sh                      all three: about 5 GB read, 690 MB kept, about 22 minutes (HANDOFF.md, section 5)
#        bash get_data.sh gardens              GardensPoint Walking: 31 MB download, 32 MB kept
#        bash get_data.sh cold                 COLD, 15 runs: about 4.5 GB read as streams, 434 MB kept
#        bash get_data.sh stlucia              St Lucia, 4 traverses: about 640 MB download, 221 MB kept
# Needs .venv (bash setup_env.sh) and curl. Then: .venv/bin/python check_data.py
set -e
cd "$(dirname "$0")"
WHAT=${@:-gardens cold stlucia}
for W in $WHAT; do case "$W" in
  gardens)
    if [ -f data/gardenspoint/night_right/Image199.jpg ]; then echo "gardens: already extracted"; else
      mkdir -p data/gardenspoint
      curl -fSL --retry 3 --retry-delay 15 -o data/gardenspoint/GardensPoint_Walking.zip.part \
           https://www.tu-chemnitz.de/etit/proaut/datasets/GardensPoint_Walking.zip
      mv data/gardenspoint/GardensPoint_Walking.zip.part data/gardenspoint/GardensPoint_Walking.zip
      .venv/bin/python -I -m zipfile -e data/gardenspoint/GardensPoint_Walking.zip data/gardenspoint/
      rm data/gardenspoint/GardensPoint_Walking.zip
    fi
    du -sh data/gardenspoint ;;
  cold)
    bash get_cold.sh
    bash get_cold.sh cold-freiburg/part_a/seq2_cloudy1 cold-freiburg/part_a/seq2_sunny1 \
         cold-freiburg/part_b/seq3_cloudy1 cold-freiburg/part_b/seq3_sunny1 cold-saarbruecken/part_a/seq1_night1 ;;
  stlucia)
    bash get_stlucia.sh 100909_0845 100909_1000 100909_1210 100909_1410 ;;
  *) echo "unknown dataset: $W (gardens, cold, stlucia)"; exit 1 ;;
esac; done
