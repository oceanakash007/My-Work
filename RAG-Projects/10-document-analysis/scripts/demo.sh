#!/usr/bin/env bash
# The five-minute tour. Offline: no API key, no network, no spend.
set -euo pipefail

cd "$(dirname "$0")/.."
export DI_ENV=test

python=${PYTHON:-python3}

echo "==> installing (editable, with dev extras)"
$python -m pip install -q -e ".[dev]"

echo
echo "==> regenerating the synthetic corpus"
$python scripts/make_corpus.py

echo
echo "==> what was ingested"
di ingest --env test

echo
echo "==> a contract, field by field, with pages and clauses"
di extract msa-northwind --env test

echo
echo "==> what needs a human, and why"
di queue --env test

echo
echo "==> why one field has the confidence it has"
di explain msa-brightline termination_notice_days --env test

echo
echo "==> a structured question, answered from the store"
di ask "which contracts have a termination notice shorter than 30 days" --env test

echo
echo "==> an open question, answered with an exact citation"
di ask "What happens to confidential information on termination?" --env test

echo
echo "==> every anchor still resolves to its quoted text"
di verify --env test

echo
echo "==> the audit chain"
di audit --env test --verify

echo
echo "==> the whole story, end to end"
di demo --env test

echo
echo "==> the quality gate"
di eval --env test
