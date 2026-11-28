#!/usr/bin/env bash
# The live-update story end to end, with no API key and no broker.
set -euo pipefail
cd "$(dirname "$0")/.."
export LIVE_ENV="${LIVE_ENV:-dev}"

echo
echo "── The whole story in one process (ask → publish → ask again)"
lr demo

echo
echo "── The decay policy, in operator units"
lr freshness

echo
echo "── Why a chunk ranked where it did"
lr explain "What is the status of the Helios rollout?"

echo
echo "── Sources, queue, cache"
lr status

echo
echo "── The golden set and its gate"
lr eval
