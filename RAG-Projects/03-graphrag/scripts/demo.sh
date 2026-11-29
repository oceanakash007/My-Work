#!/usr/bin/env bash
# The worked example from the README, runnable.
#
# Builds the graph from the sample corpus, then answers the SAME question in
# local and global mode so the difference is visible rather than asserted.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== building the graph ==="
kg build --quiet

echo
echo "=== graph health ==="
kg stats

echo
echo "=== LOCAL: a question about one entity's neighbourhood ==="
kg query "Who supplies Helion Dynamics and what do they make?" --mode local

echo
echo "=== LOCAL: two hops -- no document states this join ==="
kg query "Which chip company does Orinoco AI ultimately depend on?" --mode local

echo
echo "=== GLOBAL: a question no single document answers ==="
kg query "What are the major risks discussed across all of these articles?" --mode global

echo
echo "=== THE SAME QUESTION IN BOTH MODES ==="
kg compare "How is Calder Minerals connected to the rest of the industry?"

echo
echo "=== the router chooses for itself ==="
for q in \
  "Who is the chief executive of Calder Minerals?" \
  "What themes recur across the whole corpus?" \
  "What is the capital of France?"
do
  printf '\n--- %s\n' "$q"
  kg query "$q"
done

echo
echo "=== quality gates ==="
kg eval-resolution
echo
kg eval
