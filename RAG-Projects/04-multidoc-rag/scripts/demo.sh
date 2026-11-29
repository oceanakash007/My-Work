#!/usr/bin/env bash
# End-to-end demo on the bundled corpus, fully offline. ~10 seconds.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== ingest (idempotent; run it twice and the second is all 'unchanged')"
dr ingest --quiet | tail -2
dr ingest --quiet | tail -2

echo; echo "== a single-document question"
dr query "What is the cure period for material breach in the Fathom Legal agreement?"

echo; echo "== the same question, two filters, two answers"
# Full answers, not first lines: each is several cited sentences, and showing
# one of them as if it were the answer is exactly the misrepresentation this
# system is built to avoid.
dr query "What is the termination notice period?" --counterparty "Granite Facilities"
dr query "What is the termination notice period?" --counterparty "Iris Design"

echo; echo "== a cross-document comparison: one sub-question per contract, every claim cited"
dr query "Compare the termination-for-convenience notice periods across all vendor contracts"

echo; echo "== an enumeration whose answer hides behind a near-duplicate"
dr query "Which vendor provides payment processing services?" | head -6

echo; echo "== refusals"
dr query "What is the notice period in the Juniper Networks agreement?" | head -2
dr query "What was third-party spend in fiscal 2023?" | head -2

echo; echo "== duplicate families"
dr dedup-report --top 5

echo; echo "== delete and confirm"
dr delete vendor-iris
dr ingest --quiet | tail -1

echo; echo "== the quality gate"
dr eval
