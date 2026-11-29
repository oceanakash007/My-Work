#!/usr/bin/env bash
# Rough timings for each stage and each retrieval mode, for capacity planning.
set -euo pipefail
cd "$(dirname "$0")/.."

python - <<'PY'
import time
from kgrag.models import RetrievalMode
from kgrag.service import GraphRagService
from kgrag.settings import build_settings

settings = build_settings("test")
started = time.perf_counter()
service, result = GraphRagService.build(settings)
build_seconds = time.perf_counter() - started

print(f"corpus          {len(result.documents)} documents, {len(result.chunks)} chunks")
print(f"graph           {result.stats.entities} entities, {result.stats.relations} relations")
print(f"build           {build_seconds:.3f}s total ({build_seconds / max(len(result.chunks), 1) * 1000:.2f} ms/chunk)")
print()

QUESTIONS = {
    RetrievalMode.LOCAL: "Who supplies Helion Dynamics?",
    RetrievalMode.GLOBAL: "What are the major risks across all of these articles?",
    RetrievalMode.VECTOR: "How much will the Drift cost at launch?",
}
for mode, question in QUESTIONS.items():
    service.answer(question, mode)  # warm the caches
    timings = []
    for _ in range(25):
        started = time.perf_counter()
        service.answer(question, mode)
        timings.append((time.perf_counter() - started) * 1000)
    timings.sort()
    print(f"{mode.value:<8} p50 {timings[12]:6.2f} ms   p95 {timings[23]:6.2f} ms")
PY
