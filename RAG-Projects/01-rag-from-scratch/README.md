# RAG From Scratch

A production-grade Retrieval-Augmented Generation system in Python, built
**without orchestration frameworks** — no LangChain, no LlamaIndex, no Haystack.
Every stage is an explicit, tested, readable module: hybrid BM25 + dense
retrieval, Reciprocal Rank Fusion, Maximal Marginal Relevance, cross-encoder
reranking, citation-validated generation, and an evaluation harness that gates CI.

The constraint is the point. Chunking strategy, fusion maths and reranking are
the three highest-leverage decisions in a RAG system and the three most often
left at a framework default. Here they are written out, derived in comments, and
covered by tests that assert the *properties* they claim.

> **Runs with no API keys.** The default configuration is fully offline and
> deterministic, so the quickstart below and the whole CI pipeline work on a
> fresh clone. It is explicitly not a production retrieval configuration — see
> [Offline defaults](#offline-defaults) for exactly what it is and is not.

---

## Quickstart

### Docker (the 2-minute path)

```bash
git clone <this repo> && cd 01-rag-from-scratch
docker compose up --wait          # builds, ingests the demo corpus, serves on :8000
./scripts/demo.sh                 # health + a cited query + streaming + abstention
```

### Local (the 5-minute path)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

rag ingest data                   # → indexed 8/8 documents, 46 chunks in 48 ms
rag serve                         # → http://localhost:8000
```

---

## A worked example, end to end

The demo corpus is eight synthetic documents about a fictional company,
**Meridian Systems** — a handbook, a product catalogue dense with part numbers
and error codes, an incident runbook, a security policy, an SLA, engineering
practices, a retention schedule and a glossary. Everything below is real output
from a fresh ingest.

### 1. A query that pure-dense retrieval gets wrong

```bash
curl -s -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"query":"What is the stated accuracy of the MX-4471-B flow sensor?","stream":false}'
```

```
It measures volumetric flow from 0.5 to 240 litres per minute with a stated
accuracy of ±1.2% of reading. [1] The MX-4471-B is the current-generation 50mm
inline flow sensor. [1]

  [1] 02-product-catalog.md  p.1, lines 1-20  score=1.5506

dense=40 lexical=12 fused=41 reranked=True low_conf=False
latency_ms: {'dense_ms': 1.05, 'lexical_ms': 0.12, 'fusion_ms': 0.13,
             'mmr_ms': 1.21, 'rerank_ms': 3.54, 'total_ms': 6.86}
```

`MX-4471-B` and `MX-4471-C` are near-identical vectors in any embedding space —
the string carries almost no variance. BM25 separates them exactly. That
complementary failure mode is the entire argument for hybrid retrieval, and
`tests/eval/test_golden_gate.py::test_hybrid_is_at_least_as_good_as_either_retriever_alone`
asserts it rather than asserting it in prose.

### 2. Streaming, with sources before the first token

```bash
curl -N -s -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"query":"What should an operator do about error code E-306?","stream":true}'
```

```
event: citations
data: [{"marker": 1, "chunk_id": "02-product-catalog.md::00004::46a2c28bd2fd",
        "source_path": ".../02-product-catalog.md", "page_start": 1,
        "line_start": 49, "line_end": 62, "score": 1.248395, "preview": "..."}]

event: token
data: {"text": "Error codes — Code E-306; "}
...
event: done
data: {"query": "...", "text": "...", "citations": [...], "diagnostics": {...}}
```

Citations arrive **before** the tokens so a UI can render sources while the
answer is still streaming.

### 3. Refusing to answer

```bash
curl -s -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"query":"What is the CEO annual salary?","stream":false}'
```

```
abstained: True
I don't know based on the provided documents.
citations: []
```

A RAG system that always answers is worse than one that says it cannot. Three of
the golden examples exist purely to assert this.

### 4. Why did that chunk win?

```bash
rag explain "what is the MX-4471-B accuracy" '02-product-catalog.md::00001::...'
```

```json
{
  "chunk_id": "02-product-catalog.md::00001::...",
  "pages": [1, 1],
  "cosine": 0.6841,
  "bm25_terms": {"mx-4471-b": 5.212, "accuracy": 3.118, "flow": 1.904},
  "preview": "### MX-4471-B — Inline Flow Sensor, 50mm ..."
}
```

---

## The pipeline

```
              ┌──────────────┐
              │  documents   │  .txt .md .pdf
              └──────┬───────┘
                     │  chunking: fixed | recursive | semantic
                     │  (page + line spans preserved on every chunk)
              ┌──────▼───────┐
              │    chunks    │──► SQLite store (text, spans, content hash)
              └──────┬───────┘
          ┌──────────┴──────────┐
          ▼                     ▼
   ┌─────────────┐       ┌─────────────┐
   │ FAISS HNSW  │       │    BM25     │   hand-rolled inverted index
   │ (dense)     │       │  (lexical)  │
   └──────┬──────┘       └──────┬──────┘
          │  top-40              │  top-40
          └──────────┬───────────┘
                     ▼
          ┌────────────────────┐   rank-only fusion; no score calibration
          │ Reciprocal Rank    │
          │ Fusion  (k = 60)   │
          └─────────┬──────────┘
                    ▼
          ┌────────────────────┐   drops near-duplicates from the context
          │  MMR  (λ = 0.5)    │
          └─────────┬──────────┘
                    ▼
          ┌────────────────────┐   joint (query, passage) scoring
          │  cross-encoder     │   top-20 → top-5
          └─────────┬──────────┘
                    ▼
          ┌────────────────────┐   citation markers, token budget,
          │ prompt + generate  │   edge ordering, marker validation
          └─────────┬──────────┘
                    ▼
              cited, streamed answer
```

Each stage narrows the candidate set and raises the per-candidate cost. That
ordering is the whole economic argument: you never pay cross-encoder prices on a
candidate a five-microsecond posting-list lookup could have eliminated.

[ARCHITECTURE.md](docs/ARCHITECTURE.md) derives every one of these choices,
including the alternatives that were rejected and why.

---

## What is actually implemented

| Requirement | Where | Notes |
| --- | --- | --- |
| Three chunking strategies, from scratch | `ingestion/chunking.py` | Fixed, recursive (markdown-aware), semantic (embedding-distance breakpoints) |
| Chunk metadata: source, page/line span, index, content hash | `models.py`, `chunking.py` | Whitespace-normalised hash, so a reflow does not force a re-embed |
| Pluggable embedding provider | `embeddings/` | hashing (offline default) / OpenAI / sentence-transformers — swap with one env var |
| Persistent FAISS **HNSW** index | `index/vector.py` | With a documented exact-search fallback below 2k vectors |
| BM25 inverted index, from scratch | `index/bm25.py` | Full derivation of k₁, b and the IDF smoothing in the module docstring |
| Manifest tracking embedding + chunking version | `index/store.py` | **Refuses to serve** an incompatible index rather than mixing embedding spaces |
| RRF, implemented not imported | `retrieval/fusion.py` | Derivation, plus the exact k crossover: agreement wins when `k > rank − 2` |
| MMR diversification | `retrieval/mmr.py` | λ configurable; diversifies against the *fused* score, not dense-only |
| Cross-encoder reranking | `retrieval/rerank.py` | Degrades to un-reranked results rather than failing the request |
| Citation markers mapped to chunk metadata | `generation/prompt.py` | Numbered by relevance; invented markers stripped and logged |
| Pluggable LLM (OpenAI / Anthropic / Ollama) | `generation/providers.py` | Plus an offline extractive baseline |
| Abstention when confidence is low | `generation/generator.py` | Golden set includes negatives that assert it |
| Token-by-token streaming | `api/app.py`, `cli.py` | SSE; a client disconnect still finalises and costs the answer |
| Golden dataset ≥ 30 examples | `eval/golden/golden_set.yaml` | **47** examples, every expected answer verifiable against its source |
| From-scratch faithfulness + context precision | `eval/judges.py` | Both implemented directly; LLM-as-judge as an alternative |
| RAGAS as a cross-check | `eval/ragas_bridge.py` | Optional; disagreement above a tolerance is reported |
| CI fails on quality regression | `.github/workflows/ci.yml` | `rag eval` exits non-zero below threshold |
| FastAPI + Typer CLI | `api/app.py`, `cli.py` | One service object, two front doors |
| Structured logging, OTel, Prometheus | `logging_setup.py`, `telemetry.py` | Request-id on every line and every span |
| Retries + backoff + jitter, circuit breakers | `resilience.py` | Written from scratch, with the herd-decorrelation argument |
| Injection screening, PII redaction, rate limit, auth | `security.py` | Context screened at ingest: documents are untrusted input |
| Three distinct docs | `README.md`, `docs/` | This file, ARCHITECTURE, OPERATIONS |

---

## Quality gate

```bash
rag ingest data && rag eval
```

```
Golden set: 47 examples, judge=builtin
  faithfulness         1.000  (threshold 0.80)  PASS
  context_precision    1.000  (threshold 0.60)  PASS
  context_recall       0.894  (threshold 0.60)  PASS
  answer_relevancy     0.822  (threshold 0.60)  PASS
  source_hit_rate      1.000
```

Exits non-zero below any threshold, so CI blocks a quality-regressing PR even
when every unit test still passes. Reports are written to `var/eval/report.json`
(machine-readable) and `var/eval/report.md` (with per-example notes).

**Read `faithfulness = 1.000` correctly.** With the offline extractive provider
that number is 1.0 *by construction* — it only ever emits verbatim spans from the
context. Its value is regression detection, not proof of excellence. See
[ARCHITECTURE §12](docs/ARCHITECTURE.md#12-offline-defaults-stated-honestly).

### Test suite

```bash
pytest -q                      # 196 tests
pytest tests/unit -q           # 135 — the maths: BM25 by hand, RRF crossovers, MMR properties
pytest tests/integration -q    # 44  — full pipeline + HTTP surface
pytest tests/eval -q           # 17  — the quality gate and hybrid-vs-dense experiment
```

The unit tests assert *properties*, not smoke: that BM25 term frequency
saturates below `IDF·(k₁+1)`, that IDF is never negative, that RRF ignores score
magnitude entirely, that MMR evicts a near-duplicate for a diverse chunk, that
retries never exceed the delay cap, that a fabricated figure scores zero
faithfulness.

---

## Configuration

12-factor, layered lowest to highest:

```
code defaults  <  configs/base.yaml  <  configs/{RAG_ENV}.yaml  <  RAG_* env vars
```

Secrets are read from the environment only, never from YAML. See `.env.example`.

```bash
# Go from the offline defaults to real models:
export RAG_OPENAI_API_KEY=sk-...
export RAG_EMBEDDING__PROVIDER=openai RAG_EMBEDDING__MODEL=text-embedding-3-large
export RAG_LLM__PROVIDER=openai       RAG_LLM__MODEL=gpt-4o-mini
export RAG_RETRIEVAL__RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2   # needs .[local]

rag ingest data --force    # required: the embedding change invalidates the index
```

Settings that would invalidate the on-disk index — embedding model, dimensions,
chunking — are hashed into `index_fingerprint`. Change one and the service
**refuses to start** against the old index. That is deliberate: silently mixing
embedding spaces produces no error, plausible-looking scores, and a ~30% quality
drop. [OPERATIONS §7](docs/OPERATIONS.md#7-rolling-back-an-embedding-model-upgrade)
has the blue/green procedure.

---

## Offline defaults

| Component | Offline default | What it is | Production |
| --- | --- | --- | --- |
| Embeddings | `hashing` | Signed feature hashing over unigrams, bigrams and char 4-grams. A *lexical* embedding: matches "termination clause" ↔ "clause of termination", **not** "car" ↔ "automobile" | `openai` / `sentence_transformers` |
| Generation | `extractive` | Selects and emits the best context sentences verbatim. Faithful by construction; cannot synthesise or paraphrase | `openai` / `anthropic` / `ollama` |
| Reranking | `lexical` | IDF-weighted joint (query, passage) scoring with phrase and proximity bonuses. Not a cross-encoder, and does not claim to be | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

`/health` and the startup banner both report which providers are live, so this
configuration cannot reach production by accident.

---

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /ingest` | Index a file or directory. Idempotent — unchanged documents are skipped by content hash |
| `POST /query` | Answer a question. `stream: true` returns SSE (`citations` → `token`… → `done`) |
| `GET /explain` | Cosine + per-term BM25 contribution for one chunk against one query |
| `DELETE /documents/{doc_id}` | Purge a document from all three indexes |
| `GET /health` | Liveness, index readiness, active providers, degradation detail |
| `GET /metrics` | Prometheus text |

OpenAPI at `/docs`. `/health` and `/metrics` are never authenticated, so a
liveness probe cannot fail closed.

### CLI

```bash
rag ingest data [--force]        rag query "question" [--mode hybrid|dense|lexical] [--json]
rag eval [--with-ragas]          rag explain "question" CHUNK_ID
rag stats                        rag serve [--host] [--port]
```

---

## Repository layout

```
src/ragscratch/
  models.py            Pydantic contracts crossing every module boundary
  settings.py          YAML overlays + env; index fingerprinting
  service.py           RagService: owns the index lifecycle, wires the stages
  textutils.py         Shared lexical utilities (one notion of "overlap")
  resilience.py        Retries, backoff+jitter, circuit breaker
  security.py          Injection screening, PII redaction, rate limiting
  telemetry.py         OTel spans + Prometheus metrics
  ingestion/           loaders.py, chunking.py
  embeddings/          base.py, hashing.py, remote.py
  index/               bm25.py, vector.py, store.py
  retrieval/           fusion.py, mmr.py, rerank.py, pipeline.py
  generation/          base.py, providers.py, prompt.py, generator.py
  eval/                judges.py, harness.py, ragas_bridge.py, golden/
  api/app.py           FastAPI service
  cli.py               Typer CLI
tests/                 unit/ integration/ eval/
data/                  8 CC0 demo documents
configs/               base + dev/test/staging/prod overlays
docs/                  ARCHITECTURE.md, OPERATIONS.md
```

---

## Documentation

| Document | Read it when |
| --- | --- |
| **README.md** (this file) | Running it for the first time |
| [**docs/ARCHITECTURE.md**](docs/ARCHITECTURE.md) | Understanding *why*: the RRF derivation, HNSW vs IVF vs flat, bi- vs cross-encoder, complexity and cost, rejected alternatives |
| [**docs/OPERATIONS.md**](docs/OPERATIONS.md) | Operating it: monitoring, the retrieval-vs-generation decision tree, tuning, embedding-model rollback, a 20-row troubleshooting table, incident playbooks |

---

## Known limitations

Stated plainly, because a repo that hides these is not production-grade either:

- **Rate limiting is per-process.** Three replicas allow 3× the configured rate.
  Multi-replica deployments need Redis or gateway-level enforcement.
- **No response cache.** The highest-leverage missing optimisation; expect
  30–60% hit rates on real support traffic.
- **Two-column and scanned PDFs need preprocessing.** `pypdf` extracts linear
  text; the loader repairs hyphenation and hard wrapping but cannot reconstruct
  columns. Use `pdftotext -layout` or `ocrmypdf` first.
- **Injection screening is pattern-based** — defence in depth, not a boundary.
  The real controls are the grounding rule, tool restraint, and not indexing
  what the requester may not read.
- **The Docker build was authored but not executed in the environment where this
  repo was written** (no Docker daemon available). The equivalent flow —
  install, ingest, serve, query over HTTP — was verified end to end locally, and
  the compose smoke test runs in CI.

---

## License

MIT — see [LICENSE](LICENSE). The demo corpus under `data/` is separate: synthetic
content dedicated to the public domain under CC0 1.0.
