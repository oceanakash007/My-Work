#!/usr/bin/env bash
# End-to-end demo: bring the stack up and run a cited query.
# This is the exact sequence the README promises and CI asserts.
set -euo pipefail

BASE="${BASE:-http://localhost:8000}"

echo "==> waiting for ${BASE}/health"
for _ in $(seq 1 60); do
  if curl -fsS "${BASE}/health" >/dev/null 2>&1; then break; fi
  sleep 2
done
curl -fsS "${BASE}/health" | python3 -m json.tool

echo
echo "==> exact-match query (the one pure-dense retrieval gets wrong)"
curl -fsS -X POST "${BASE}/query" \
  -H 'content-type: application/json' \
  -d '{"query":"What is the stated accuracy of the MX-4471-B flow sensor?","stream":false}' \
  | python3 -m json.tool

echo
echo "==> streaming query (server-sent events)"
curl -fsS -N -X POST "${BASE}/query" \
  -H 'content-type: application/json' \
  -d '{"query":"What should an operator do about error code E-306?","stream":true}'

echo
echo "==> a question the corpus cannot answer (must abstain)"
curl -fsS -X POST "${BASE}/query" \
  -H 'content-type: application/json' \
  -d '{"query":"What is the CEO'"'"'s annual salary?","stream":false}' \
  | python3 -c 'import json,sys; a=json.load(sys.stdin); print("abstained:", a["abstained"]); print(a["text"])'
