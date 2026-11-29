#!/usr/bin/env bash
# The story the README tells, executed end to end. No network, no API key.
set -euo pipefail

cd "$(dirname "$0")/.."
RA="${RA:-ra}"

echo "== 1. the research library it reads =="
$RA sources --env test

echo
echo "== 2. plan first, research second =="
$RA plan "How should a team evaluate a production RAG system, and what does it cost?" --env test

echo
echo "== 3. the scripted demo: checkpoint, research, disagreement, gate =="
$RA demo --env test

echo
echo "== 4. the golden set =="
$RA eval --env test

echo
echo "== 5. a full report, written to var/demo_report.md =="
mkdir -p var
$RA research "How should a team evaluate a production RAG system, and what does it cost?" \
  --env test --quiet --out var/demo_report.md
echo "wrote var/demo_report.md"
