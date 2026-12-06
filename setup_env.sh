#!/usr/bin/env bash
# Creates .venv with Python 3.11 and the pinned Akida stack, then runs the self-test.
# Usage: bash setup_env.sh                     exact versions of every package (requirements.lock.txt; Linux x86_64)
#        bash setup_env.sh requirements.txt    only the top-level pins (another platform, e.g. an ARM host of the board)
#        PYTHON=/path/to/python3.11 bash setup_env.sh
set -e
cd "$(dirname "$0")"
REQ=${1:-requirements.lock.txt}
PY=${PYTHON:-python3.11}
command -v "$PY" >/dev/null || { echo "Python 3.11 not found. Install it or set PYTHON=/path/to/python3.11"; exit 1; }
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), "need Python 3.11, got " + sys.version.split()[0]'
[ -f "$REQ" ] || { echo "requirements file not found: $REQ"; exit 1; }
"$PY" -m venv .venv
.venv/bin/python -m pip install -q -r "$REQ"
.venv/bin/python selftest.py
echo "Environment ready ($REQ). Activate it with: source .venv/bin/activate"
