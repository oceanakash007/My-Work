# Operations Runbook

How this system behaves at runtime, how to run it day to day, how to debug it
when it misbehaves, how to change it safely, and how to scale it.

This is not the architecture document ([that is here](ARCHITECTURE.md)) and not
the quickstart ([that is here](../README.md)). This is what you read at 2am.

---

## Contents

1. [Runtime shape](#1-runtime-shape)
2. [Day-to-day operations](#2-day-to-day-operations)
3. [What to monitor, and what each signal means](#3-what-to-monitor-and-what-each-signal-means)
4. [Debugging a bad answer](#4-debugging-a-bad-answer-retrieval-or-generation)
5. [Reading the eval report](#5-reading-the-eval-report)
6. [Changing things safely](#6-changing-things-safely)
7. [Rolling back an embedding-model upgrade](#7-rolling-back-an-embedding-model-upgrade)
8. [Tuning guide](#8-tuning-guide)
9. [Scaling](#9-scaling)
10. [Troubleshooting table](#10-troubleshooting-table)
11. [Incident playbooks](#11-incident-playbooks)

---

## 1. Runtime shape

**Processes.** One stateless FastAPI process per replica. No background workers,
no queues, no scheduler. Ingestion is a separate invocation (`rag ingest`, or
`POST /ingest`), not a daemon.

**State on disk**, all under `RAG_INDEX__DIR` (default `var/index`, `/var/lib/rag/index`
in the container):

| File | Contents | Rebuildable? |
| --- | --- | --- |
| `manifest.json` | Embedding fingerprint, chunking config, counts | Yes, but it is the safety interlock |
| `vectors.npy` + `vector_meta.json` | Dense vectors and their ids | Only by re-embedding (costs money) |
| `bm25.json` | Inverted index | Yes, cheaply, from the chunk store |
| `chunks.sqlite3` | Chunk text, spans, metadata, document hashes | Only by re-reading the source corpus |

**The one thing to back up is this directory.** Losing it means re-embedding the
entire corpus. All writes are temp-file-plus-rename, so an interrupted save can
never leave a torn index that loads without error and returns garbage.

**Memory.** Roughly `N × d × 4` bytes for vectors, plus the HNSW graph at
`N × M × 4` bytes for neighbour links, plus the BM25 postings. At N=100k, d=1024,
M=32: ~410 MB of vectors + ~13 MB of graph. Plan for 1.5× that in RSS.

**Concurrency.** SQLite runs in WAL mode, so the API reads while an ingest
writes. Two *concurrent ingests* against the same index directory are not safe —
serialise them.

---

## 2. Day-to-day operations

### Ingesting new documents

```bash
rag ingest data                 # incremental: unchanged documents are skipped
rag ingest data/new-policy.md   # a single file
rag ingest data --force         # re-embed everything (after a chunking change)
```

Ingestion is idempotent. Unchanged documents cost a hash comparison and nothing
else, so running it on a cron or a file-watcher is fine. The log line to look
for:

```json
{"event":"ingest_complete","seen":8,"indexed":1,"skipped":7,"chunks_added":6}
```

`indexed` greater than expected means something is changing the source files —
check for trailing-whitespace churn from an editor, or a generator rewriting
timestamps into document headers.

### Removing a document

```bash
curl -X DELETE http://localhost:8000/documents/02-product-catalog.md
```

This purges the chunk store, the vector index and the BM25 index together, then
compacts BM25 and persists. **Verify the purge** — an orphan in one index but
not another is the classic drift bug:

```bash
rag stats    # "chunks" and "vectors" and "bm25 docs" must all agree
```

### Checking health

```bash
curl -s localhost:8000/health | jq
```

`status: "degraded"` is informational, not fatal — the service still answers.
Read `detail` for which condition fired:

| Detail line | Meaning | Action |
| --- | --- | --- |
| `index is empty` | Nothing ingested | Run `rag ingest data` |
| `reranker '...' unavailable` | Model missing or OOM | Answers are un-reranked; see §10 |
| `index/store drift: X vectors vs Y chunks` | Indexes disagree | **Investigate now**; see §11 |

### Inspecting the index

```bash
rag stats
rag explain "what is the MX-4471-B accuracy" '02-product-catalog.md::00001::abc123def456'
```

`explain` shows the cosine similarity and the per-term BM25 contribution for one
chunk against one query. It is the fastest way to answer "why on earth did that
rank first".

---

## 3. What to monitor, and what each signal means

All metrics are Prometheus text at `GET /metrics`.

### Page on these

| Metric | Alert when | Because |
| --- | --- | --- |
| `rag_query_latency_seconds` p99 | > 5s for 5 min | Users are timing out |
| `rag_external_errors_total{kind="permanent"}` | any increase | A 401/400 from a provider: expired key or a breaking API change |
| `rag_circuit_breaker_open` | == 1 for > 2 min | A dependency is down and being short-circuited |
| `rag_indexed_chunks` | drops unexpectedly | Something deleted documents |

### Watch these

| Metric | Healthy | What a change means |
| --- | --- | --- |
| `rag_abstentions_total / rag_queries_total` | Stable | **The single most informative ratio in the system.** A rise means retrieval quality fell or users changed what they ask. A *fall* to near zero is equally alarming: it usually means the abstain path broke and the system is now confidently answering questions it cannot. |
| `rag_empty_retrieval_total` | ~0 | Non-zero means queries are landing outside the corpus entirely |
| `rag_stage_latency_seconds{stage="retrieval.rerank"}` | Dominant but stable | Spikes mean model contention or a growing rerank pool |
| `rag_llm_cost_usd_total` | Linear in traffic | Superlinear growth means the context budget is being exceeded and retries are happening |
| `rag_retrieval_results_total{stage="lexical"}` | > 0 | Consistently 0 means tokenisation or stopwords are eating the queries |

### Tracing

Set `RAG_OBSERVABILITY__OTEL_EXPORTER=otlp` and an endpoint. Every stage emits a
span: `retrieval.dense`, `retrieval.lexical`, `retrieval.fusion`,
`retrieval.mmr`, `retrieval.rerank`, `generation.complete`, `ingest.chunk`,
`ingest.embed`. Span attributes mirror `RetrievalDiagnostics` field names, so a
trace and a log line join on `request_id`.

### Logs

Structured JSON, one line per event, every line carrying `request_id`. The
client's `x-request-id` header is honoured and echoed, so a user-reported
problem is traceable end to end:

```bash
jq -c 'select(.request_id=="a1b2c3d4e5f6")' /var/log/rag.jsonl
```

---

## 4. Debugging a bad answer: retrieval or generation?

**This is the question that matters, because the two have completely different
fixes.** Work it in this order.

### Step 1 — get the diagnostics

Every answer carries them. From the API:

```bash
curl -s -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"query":"YOUR QUERY","stream":false}' | jq '.diagnostics, .citations'
```

### Step 2 — read the decision tree

```
diagnostics.dense_candidates == 0 AND lexical_candidates == 0
  → nothing was retrieved at all. Index empty, or the query was screened.
    Check /health and the logs for `empty_retrieval`.

Did the CORRECT chunk appear in the citations at all?
  ├─ NO  → RETRIEVAL FAILURE. Go to step 3.
  └─ YES → the evidence was present.
        ├─ answer contradicts the cited chunk  → GENERATION FAILURE. Step 4.
        └─ answer is a true statement from the WRONG chunk → RANKING failure.
              The right chunk was retrieved but ranked below a plausible
              distractor. Check `ranks.rerank` vs `ranks.dense`/`ranks.lexical`.
```

### Step 3 — retrieval failure: which retriever should have found it?

Run the query in each mode and compare:

```bash
rag query "YOUR QUERY" --mode dense   --json | jq '.citations[].source_path'
rag query "YOUR QUERY" --mode lexical --json | jq '.citations[].source_path'
rag query "YOUR QUERY" --mode hybrid  --json | jq '.citations[].source_path'
```

| Observation | Diagnosis | Fix |
| --- | --- | --- |
| Lexical finds it, dense does not | Rare literal string. Expected — this is why hybrid exists | Nothing, unless hybrid *also* missed it: then raise `rrf_k` or weight lexical up |
| Dense finds it, lexical does not | Paraphrase / synonym. Expected | As above, weight dense up |
| Neither finds it | **The chunk is wrong, not the ranking** | Go to step 3b |
| Both find it, hybrid does not | Fusion or MMR bug | Check `mmr_lambda` — at low λ MMR can evict the best chunk for diversity |

### Step 3b — neither retriever found it

The chunk boundaries are the problem. Confirm by looking at what the chunk
actually contains:

```bash
rag stats                                    # chunk count sane?
python -c "
from ragscratch.service import RagService
from ragscratch.settings import build_settings
s = RagService(build_settings())
for c in s.store.iter_chunks():
    if 'THE FACT YOU EXPECTED' in c.text:
        print(c.chunk_id, c.span.line_start, c.span.line_end); break
else:
    print('the fact is not in ANY chunk — ingestion lost it')
"
```

If the fact is not in any chunk, ingestion lost it: a PDF extraction problem
(§10) or a document that was skipped. If it is in a chunk but split awkwardly
across two, raise `chunk_overlap` or switch to `semantic` chunking.

### Step 4 — generation failure

The evidence was retrieved and the answer still contradicts it. Check, in order:

1. **Was the chunk actually in the prompt?** Look for a `context_budget_exceeded`
   warning — the chunk may have been dropped by the token budget.
2. **Was it in the middle of a long context?** Attention is U-shaped (see
   ARCHITECTURE §9). Reduce `top_k`, or confirm `ordering="edges"` is active.
3. **Were citation markers invented?** Look for `hallucinated_citation_markers`
   in the logs. Frequent occurrences mean the model is not respecting the
   grounding rule; lower the temperature (already 0.0) or change model.
4. **Reproduce with the offline provider.** `RAG_LLM__PROVIDER=extractive`
   is faithful by construction. If the answer is right with `extractive` and
   wrong with the real model, it is definitively a generation problem.

---

## 5. Reading the eval report

```bash
rag ingest data && rag eval
# → var/eval/report.json  (machine-readable, for CI)
# → var/eval/report.md    (human-readable, with per-example notes)
```

The Markdown report's "Examples needing attention" section lists only examples
that produced a note, so an empty section means a clean run.

### What each note means

| Note | Meaning |
| --- | --- |
| `system abstained on an answerable question` | **Over-caution.** Retrieval or the abstain gate is too strict |
| `expected sources [...], cited [...]` | Retrieval ranked the wrong document first |
| `unsupported claim (overlap 0.xx): ...` | The answer asserted something the context does not say |
| `expected abstention but the system answered` | **The dangerous one.** The system answered an unanswerable question |
| `retrieval flagged low confidence` | The confidence gate fired but the system answered anyway |

### Interpreting the aggregate numbers

Use the 2×2 from ARCHITECTURE §10. In short:

- **faithfulness ↓, recall stable** → generation regressed. Look at prompt or
  model changes.
- **recall ↓** → retrieval regressed. Look at chunking, embedding or index
  changes. No prompt change will fix this.
- **precision ↓, recall stable** → the retriever is returning more noise.
  Usually a fusion or reranker change.
- **relevancy ↓, faithfulness stable** → the system is reciting correct but
  off-topic passages. Usually a query-understanding problem.

### A caution about the offline baseline

With the default `extractive` provider, `faithfulness` is 1.000 **by
construction** — it only emits verbatim context spans. Do not read that as
"the system is excellent". Its value is as a *regression detector*: if it ever
drops below 1.0 offline, retrieval or the judge has broken.

---

## 6. Changing things safely

### The promotion pipeline

```
PR  →  lint + mypy  →  unit + integration  →  quality gate  →  security  →  docker smoke
                                                   ↑
                                    this is what a quality regression fails
```

**Before merging any change to retrieval or generation, paste the eval delta in
the PR.** Not "it seems better" — the numbers:

```bash
git stash && rag ingest data --force && rag eval --no-fail-under \
  && cp var/eval/report.json /tmp/before.json
git stash pop && rag ingest data --force && rag eval --no-fail-under

python - <<'PY'
import json
b = json.load(open("/tmp/before.json")); a = json.load(open("var/eval/report.json"))
for m in ("faithfulness","context_precision","context_recall","answer_relevancy","source_hit_rate"):
    print(f"{m:<20} {b[m]:.3f} -> {a[m]:.3f}  ({a[m]-b[m]:+.3f})")
PY
```

### Changing chunking

Chunking settings are part of `index_fingerprint`. Changing them makes the
service **refuse to start** against the old index. That is deliberate. The
sequence:

```bash
# 1. Change configs/*.yaml
# 2. Re-index into a NEW directory so the old one survives a rollback
RAG_INDEX__DIR=var/index-v2 rag ingest data
# 3. Evaluate the new index before serving it
RAG_INDEX__DIR=var/index-v2 rag eval
# 4. Only if the numbers hold, point the service at it and restart
```

### Adding a config knob

1. Add the field to the right settings model in `settings.py`, with bounds.
2. **Decide whether it belongs in `index_fingerprint`.** Rule: does changing it
   make existing vectors or chunks invalid? Embedding model and chunking: yes.
   Log level, `top_k`, `mmr_lambda`: no. Getting this wrong in the "no"
   direction causes silent quality loss.
3. Document it in `configs/base.yaml` with a comment saying what moving it does
   in *both* directions.
4. Add a test asserting the fingerprint does or does not change.

---

## 7. Rolling back an embedding-model upgrade

Mixing embedding spaces is the nastiest failure in RAG because **nothing
crashes**: the index returns results, the scores look plausible, and answer
quality quietly drops ~30% with no error anywhere. The manifest makes this
impossible by refusing to start. The cost is that a rollback is a deliberate
procedure.

### Upgrading (blue/green)

```bash
# 1. Build the new index alongside the old one. The old one keeps serving.
RAG_INDEX__DIR=var/index-green \
RAG_EMBEDDING__PROVIDER=openai RAG_EMBEDDING__MODEL=text-embedding-3-large \
RAG_EMBEDDING__DIMENSIONS=1024 \
  rag ingest data

# 2. Evaluate the green index. Do not skip this.
RAG_INDEX__DIR=var/index-green RAG_EMBEDDING__... rag eval

# 3. Compare against the blue baseline. If context_recall dropped, stop.

# 4. Cut over: change the deployment's env to point at green, restart.
#    KEEP var/index-blue on disk for the rollback window.
```

### Rolling back

```bash
# Point the service back at the blue directory AND restore the old embedding env
# vars together. They must move as a pair.
RAG_INDEX__DIR=var/index-blue \
RAG_EMBEDDING__PROVIDER=hashing RAG_EMBEDDING__MODEL=local-hashing-v1 \
RAG_EMBEDDING__DIMENSIONS=512 \
  rag stats     # verify it loads before restarting the service
```

If you get `IndexFingerprintMismatch` on rollback, the env vars and the index
directory have been moved independently. Read the error: it names both
fingerprints. Reconcile them; do not delete the index to make the error go away.

**Retention:** keep the previous index for at least one full business cycle
after cutover. Re-embedding a large corpus to undo a bad upgrade is the
expensive, slow path you are trying to avoid.

---

## 8. Tuning guide

Change one thing, run `rag eval`, keep it only if the numbers improve.

| Knob | Default | Raise it when | Lower it when |
| --- | --- | --- | --- |
| `chunking.chunk_size` | 800 | Answers need more surrounding context; facts straddle boundaries | Retrieval returns big chunks mostly full of irrelevant text (precision ↓) |
| `chunking.chunk_overlap` | 120 | Facts are being split across boundaries | Index size and duplicate results are growing |
| `retrieval.candidates_per_retriever` | 40 | `context_recall` is low — the right chunk never becomes a candidate | Rerank latency is the bottleneck |
| `retrieval.rrf_k` | 60 | One retriever is noisy at the head and you want consensus to matter deeper | You trust head precision and want rank-1 to dominate |
| `retrieval.mmr_lambda` | 0.5 | Answers miss the single best chunk (narrow factual QA → 0.7) | Context is full of near-duplicates (broad questions → 0.3) |
| `retrieval.rerank_pool` | 20 | `context_precision` is low and latency has headroom | p99 latency is the problem — this is the dominant cost |
| `retrieval.top_k` | 5 | Multi-fact questions are under-answered | "Lost in the middle" effects appear; cost per query is high |
| `retrieval.low_confidence_threshold` | 0.15 | The system answers things it should refuse | It refuses things it should answer |
| `index.hnsw_ef_search` | 128 | Recall is low on a large corpus | Query latency is dominated by vector search |
| `llm.max_context_tokens` | 6000 | `context_budget_exceeded` warnings appear | Cost per query is too high |

### Tuning the abstain gate

The offline `ExtractiveProvider` decides abstention with two gates (see
ARCHITECTURE §12). If you see mass false abstention offline, the usual cause is
**question-frame vocabulary**: words like "many", "quickly", "often", "applies"
appear in questions but never in documents, so gate 1 fires. Add them to
`QUESTION_WORDS` in `textutils.py`. This is the maintenance cost of a lexical
matcher; an embedding model gets it free.

With a real LLM provider, abstention is governed by the system prompt's
grounding rule and by `low_confidence_threshold`, not by these gates.

---

## 9. Scaling

### Vertical first

The service is stateless per request and the index is memory-resident. Up to a
few hundred thousand chunks, one larger instance beats several small ones,
because every replica holds a full copy of the index.

### Horizontal

Replicas are independent and read-only against a shared index directory. Two
things break at N replicas:

1. **Rate limiting is per-process.** Three replicas allow 3× the configured
   rate. For a real limit, move `SlidingWindowRateLimiter` behind Redis or
   enforce it at the ingress/gateway.
2. **Ingestion must not run on a serving replica.** Run it as a separate job
   that writes to a new index directory, then roll the replicas onto it.

### When the corpus outgrows one box

At roughly 1M+ chunks the in-process design stops being the right shape. The
migration path, in order of what to change:

1. Move the vector index to a dedicated service (Qdrant, Weaviate, Milvus). The
   `VectorIndex` interface — `add`, `delete`, `search`, `vectors_for` — is
   already the seam.
2. Move BM25 to OpenSearch/Elasticsearch. `BM25Index.search` is the seam.
3. Keep RRF, MMR and reranking in the application. They are cheap, they operate
   on ~40 candidates, and they are where your quality differentiation lives.

Nothing above the retrieval layer has to change, which is the payoff for having
kept the stages as separate modules.

### Caching

Not implemented here, deliberately — but it is the highest-leverage addition for
a production deployment. Key on `(normalised query, retrieved-chunk-id-set)` and
invalidate on ingest. Expect 30–60% hit rates on real support traffic, and a
proportional cut to both latency and cost.

---

## 10. Troubleshooting table

| # | Symptom | Likely cause | Diagnosis | Fix |
| --- | --- | --- | --- | --- |
| 1 | `/query` returns "I don't know" for everything | Index empty | `curl /health` → `index_ready: false`, `chunks: 0` | `rag ingest data`. In Docker, check the `bootstrap` service actually completed |
| 2 | Service will not start: `IndexFingerprintMismatch` | Embedding model or chunking config changed under an existing index | The error names both fingerprints | Either revert the config, or re-index into a new directory (§7). **Do not delete the index to silence it** |
| 3 | `ValueError: expected (n, 1024) vectors, got (n, 512)` | Embedding provider changed without re-indexing | Traceback in `ingest.embed` | Same as #2 |
| 4 | Answers got worse after an embedding upgrade, no errors | Vectors from two models mixed — only possible if the manifest was deleted | `rag eval` shows `context_recall` collapsed while `faithfulness` held | Full `rag ingest --force` into a clean directory |
| 5 | Embedding API returns 429, ingestion crawls | Rate limited | `rag_external_errors_total{service="openai-embeddings",kind="transient"}` rising | Lower `embedding.batch_size`, raise `resilience.max_attempts`. If the breaker opens, ingestion stops rather than hammering — that is correct |
| 6 | Ingestion fails immediately with a 401 | Bad or expired API key | `kind="permanent"` counter increments; no retries (by design) | Rotate the key. Permanent errors are deliberately not retried |
| 7 | PDF ingests but answers are gibberish | Text extraction garbled the layout | `rag stats` shows chunks; inspect one — words run together or columns interleave | Two-column PDFs need a layout-aware parser. Interim: pre-convert with `pdftotext -layout` |
| 8 | PDF produces zero chunks | Scanned/image-only PDF | Log: `pdf_no_extractable_text`, `empty_pages == pages` | OCR first (`ocrmypdf`), then ingest |
| 9 | `reranker unavailable` in `/health`, quality dropped | `sentence-transformers` missing, model download blocked, or CPU OOM | Log: `reranker_unavailable` or `reranker_inference_failed` | `pip install '.[local]'`; pre-download the model into the image; or set `rerank_model: lexical` and accept the offline reranker |
| 10 | p99 latency spiked, p50 unchanged | Rerank pool grew, or the model is contended | `rag_stage_latency_seconds{stage="retrieval.rerank"}` | Lower `rerank_pool`, or move reranking to a GPU service |
| 11 | Lexical retrieval always returns 0 candidates | Tokenisation or stopwords eating the query | `rag_retrieval_results_total{stage="lexical"}` flat; `rag explain` shows no terms | Check `bm25.min_token_len` and `use_stopwords`. Single-character or all-stopword queries legitimately return nothing |
| 12 | Top-5 is five copies of the same paragraph | MMR disabled, or λ too high; or the corpus has genuine duplicates | Trace span `retrieval.mmr` → `max_pairwise` near 1.0 | Lower `mmr_lambda` toward 0.3; deduplicate the corpus at source |
| 13 | Answers cite `[6]` when only 5 passages were given | Model inventing markers | Log: `hallucinated_citation_markers` | Already stripped automatically. Frequent occurrence means the model is ignoring the grounding rule — change model |
| 14 | `index/store drift` in `/health` | A crash between index writes, or a manual file deletion | `rag stats`: chunks ≠ vectors ≠ bm25 docs | `rag ingest data --force` rebuilds all three consistently. See §11 |
| 15 | Abstention rate fell to near zero | The abstain path broke | `rag_abstentions_total` flat while traffic grows; `rag eval` shows `expected abstention but the system answered` | Check `low_confidence_threshold` and the negative golden examples |
| 16 | Abstention rate climbing steadily | Users asking about documents not in the corpus, or retrieval degraded | Sample abstained queries from the logs | If the topics are genuinely absent: ingest them. If present: treat as a retrieval regression (§4) |
| 17 | Cost per query climbing with flat traffic | Context budget exceeded, or a model change | `rag_llm_cost_usd_total` / `rag_queries_total`; look for `context_budget_exceeded` | Lower `top_k` or `chunk_size` |
| 18 | 429 from our own API under normal load | Per-process rate limit with several replicas, or NAT'd clients sharing an IP key | `rag_queries_total{outcome="rate_limited"}` | Issue per-client API keys (the limiter keys on the token when present), or move the limiter to the gateway |
| 19 | Queries rejected with `injection pattern` | A false positive on legitimate phrasing | 400 response lists the matched pattern names | Tighten the specific regex in `security.py` and add the phrase to `test_benign_queries_are_not_flagged` |
| 20 | Streaming response hangs or arrives all at once | A proxy buffering SSE | Works with `curl -N` directly, not through the proxy | The app sets `X-Accel-Buffering: no`; ensure the proxy honours it (`proxy_buffering off` in nginx) |

---

## 11. Incident playbooks

### Playbook A — index/store drift

**Symptom:** `/health` reports `index/store drift: 40 vectors vs 46 chunks`.

**Why it matters:** retrieval may return a `chunk_id` the store cannot resolve.
The pipeline drops those and logs `index_store_drift`, so answers silently lose
evidence rather than erroring.

1. Confirm: `rag stats` — compare `chunks`, `vectors`, `bm25 docs`.
2. Scope it: grep the logs for `index_store_drift` and collect the missing ids.
3. Decide:
   - Drift < ~5% and the service is answering: schedule a rebuild, no outage.
   - Drift large, or the missing chunks cover a hot topic: rebuild now.
4. Rebuild: `rag ingest data --force`. This regenerates all three indexes from
   the source corpus in one pass, so they cannot disagree afterwards.
5. Verify: `rag stats` (all three agree) then `rag eval` (no regression).
6. Post-incident: drift means a write was interrupted. Check for OOM kills or a
   container restart during ingestion, and confirm ingestion is not running
   concurrently with itself.

### Playbook B — a provider is down

**Symptom:** `rag_circuit_breaker_open{service="openai-llm"} == 1`.

**Expected behaviour, verify it is happening:** the breaker rejects calls
immediately rather than spending `max_attempts` timeouts per request, so
latency stays flat and the service returns errors fast instead of hanging.

1. Confirm the provider is actually down (status page) rather than our
   credentials being wrong — `kind="permanent"` in `rag_external_errors_total`
   means a 4xx, which is us, not them.
2. If it is them: switch `RAG_LLM__PROVIDER` to a secondary (`anthropic`, or
   `ollama` if you run one) and restart. Retrieval is unaffected; only
   generation depends on the provider.
3. As a last resort, `RAG_LLM__PROVIDER=extractive` keeps the service answering
   with verbatim retrieved passages. Quality drops noticeably; correctness does
   not. Say so on the status page.
4. After recovery the breaker half-opens on its own after `breaker_reset_s` and
   closes on the first successful probe. No manual intervention needed.

### Playbook C — suspected quality regression in production

1. **Do not tune knobs yet.** Reproduce first: run `rag eval` against the
   currently deployed index and config.
2. If eval is clean but users complain, the golden set does not cover the
   failing pattern. Collect 5–10 real failing queries and **add them to the
   golden set** — the gap in the eval set is itself the finding.
3. Use §4's decision tree on each to classify retrieval vs generation.
4. Fix, measure with the before/after script in §6, and only then deploy.

### Playbook D — sensitive data indexed by mistake

1. Delete the document immediately: `DELETE /documents/<doc_id>`. This purges
   all three indexes synchronously.
2. Verify: `rag stats` and a targeted query confirming it no longer returns.
3. **Vectors are not the only copy.** Check whether the answer text reached logs
   or traces — `redact_pii_in_output` scrubs answers, but the *retrieved chunk
   text* appears in traces when `otel_exporter` is on. Purge the trace backend
   for the affected window.
4. Remove the source file from wherever ingestion reads it, or ingestion will
   put it straight back on the next run. This step is the one people forget.
