#!/usr/bin/env bash
# The whole story, in one command. Read the output top to bottom.
#
# `pipefail` matters here: without it the exit status of `mg eval | tee` is tee's, and
# a failing gate would look like a passing demo.
set -euo pipefail

cd "$(dirname "$0")/.."
export MG_ENV="${MG_ENV:-test}"
export COLUMNS="${COLUMNS:-110}"

echo
echo "=============================================================="
echo " mgate — routing is easy, deciding is not"
echo "=============================================================="

mg demo --env "$MG_ENV"

echo
echo "=============================================================="
echo " the rule, measured against models known to be identical"
echo "=============================================================="
python scripts/aa_demo.py

echo
echo "=============================================================="
echo " and against models known to differ, which is the other half"
echo "=============================================================="
python scripts/ab_demo.py
