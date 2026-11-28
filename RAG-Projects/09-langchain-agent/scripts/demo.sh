#!/usr/bin/env bash
# The five-minute tour. Offline: no API key, no network, no spend.
set -euo pipefail

cd "$(dirname "$0")/.."
export LCA_ENV=test

python=${PYTHON:-python3}

echo "==> installing (editable, with dev extras)"
$python -m pip install -q -e ".[dev]"

echo
echo "==> the installed LangChain/LangGraph versions"
lca versions

echo
echo "==> what was indexed"
lca status --env test --json | python -c 'import json,sys; d=json.load(sys.stdin); print(d["index"]); print(d["memory"])'

echo
echo "==> a direct answer"
lca ask "What does retention cost per GB per month beyond the included days?" --env test

echo
echo "==> retrieval only, with the branch that found each result"
lca search "50,000 active series" --env test

echo
echo "==> the compiled graph"
lca graph --env test

echo
echo "==> every path through it, end to end"
lca demo --env test

echo
echo "==> the quality gate"
lca eval --env test
