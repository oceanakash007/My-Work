#!/usr/bin/env bash
# The whole story, in one command. Read the output top to bottom.
#
# `pipefail` matters here: without it the exit status of `fsctl eval | tee` is
# tee's, and a failing gate would look like a passing demo.
set -euo pipefail

cd "$(dirname "$0")/.."
export FS_ENV="${FS_ENV:-test}"
export COLUMNS="${COLUMNS:-110}"

echo
echo "=============================================================="
echo " fstore — what was knowable, and when"
echo "=============================================================="

fsctl demo --env "$FS_ENV"

echo
echo "=============================================================="
echo " and the reason all of it matters"
echo "=============================================================="
python scripts/leakage_demo.py
