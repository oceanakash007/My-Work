#!/usr/bin/env bash
# The five-minute tour. Offline: no API key, no network, no spend.
set -euo pipefail

cd "$(dirname "$0")/.."
export MM_ENV=test

python=${PYTHON:-python3}

echo "==> installing (editable, with dev extras)"
$python -m pip install -q -e ".[dev]"

echo
echo "==> rebuilding the corpus (six PDFs, deterministic)"
$python scripts/make_corpus.py

echo
echo "==> what the layout parser found"
mr ingest --env test

echo
echo "==> the six figures, and what was read from their pixels"
mr figures --env test

echo
echo "==> the two tables, one ruled and one whitespace-aligned"
mr tables --env test

echo
echo "==> a question only a chart can answer"
mr ask "Which storage technology has the lowest levelised cost?" --env test

echo
echo "==> why that figure was retrieved (pixels, or caption?)"
mr explain "which storage technology is cheapest" --env test

echo
echo "==> the whole story, end to end"
mr demo --env test

echo
echo "==> the quality gate"
mr eval --env test
