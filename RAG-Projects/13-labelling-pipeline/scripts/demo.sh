#!/usr/bin/env bash
# The whole story, in one command. Read the output top to bottom.
#
# `pipefail` matters here: without it the exit status of `lq eval | tee` is tee's, and a failing
# gate would look like a passing demo.
set -euo pipefail

cd "$(dirname "$0")/.."
export LQ_ENV="${LQ_ENV:-dev}"
export COLUMNS="${COLUMNS:-96}"

echo
echo "=============================================================="
echo " labelq — what an agreement number is worth"
echo "=============================================================="

lq demo --env "$LQ_ENV"

echo
echo "=============================================================="
echo " why raw agreement cannot be used: annotators who guess"
echo "=============================================================="
python scripts/prevalence_demo.py

echo
echo "=============================================================="
echo " and why 'agreement with gold' per annotator cannot either"
echo "=============================================================="
python scripts/circularity_demo.py
