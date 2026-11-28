#!/usr/bin/env bash
# The demo that shows what this platform is for: the same question, asked by
# different callers, correctly answered different ways.
set -uo pipefail

ask() {
  local tenant="$1" roles="$2" question="$3" out
  printf '\n\033[1m%-8s %-7s\033[0m %s\n' "$tenant" "$roles" "$question"
  # Captured rather than piped to head: `head` closing the pipe raises SIGPIPE
  # in ragctl, which under `set -e` silently kills the whole demo.
  out="$(ragctl query "$question" --tenant "$tenant" --roles "$roles" 2>/dev/null || true)"
  printf '%s\n' "$out" | sed -n '1,3p' | sed 's/^/    /'
}

echo "=== Same question, two tenants ==="
ask acme   reader "How many days of annual leave do employees get?"
ask globex reader "How many days of annual leave do employees get?"

echo
echo "=== Same question, two roles in one tenant ==="
ask acme reader "What is the median engineering band?"
ask acme hr     "What is the median engineering band?"

echo
echo "=== A document only the legal role may read ==="
ask acme reader "What is the liability cap in the Northwind agreement?"
ask acme legal  "What is the liability cap in the Northwind agreement?"

echo
echo "=== A question about another tenant ==="
ask acme reader "How many days of annual leave do Globex employees get?"

echo
echo "=== Tamper-evident audit chain ==="
ragctl audit verify
