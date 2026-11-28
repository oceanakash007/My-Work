# Operations

Running this in production: what to watch, what to tune, what to do when it
misbehaves, and the measurements to plan capacity against.

## Deployment shape

```
clients ──▶ docrag API (N replicas, stateless) ──▶ Qdrant (server)
                    │
                    └─▶ var/manifest.json (ingest-time state)
```

The API is stateless per request and safe to scale horizontally, with two
caveats that matter operationally.

**The rate limiter is per-process.** Three replicas allow three times the
configured rate. The interface is narrow enough that moving it behind Redis
changes only the constructor; until then, set
`auth.rate_limit_per_minute` to your intended limit divided by replica count,
or accept the multiple.

**The manifest is ingest-time state, not query-time state.** It holds content
hashes, parent text and the dedup index. Queries never read it; only ingestion
and `dr stats` do. Run ingestion from *one* place — a job, not every replica —
and give it a durable volume. Two concurrent ingests against one manifest will
race, and the loser's dedup signatures are lost.

## First deploy

```bash
export RAG_ENV=prod
export RAG_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
export RAG_QDRANT_API_KEY=...          # required in prod with backend=server
export RAG_STORE__BACKEND=server
export RAG_STORE__URL=https://qdrant.internal:6333

dr ingest                # creates docrag_v1, points the alias at it
dr stats                 # confirm points, documents, embedder, no INSECURE lines
dr eval                  # the quality gate against your golden set
dr serve --port 8000
```

Startup refuses to run in prod with a development secret, a JWT secret under
32 bytes (RFC 7518 §3.2), or `backend=server` with no API key. Those are
refusals, not warnings.

## What to watch

Every metric is exported at `/metrics`. The ones worth a dashboard, and what a
change in each means:

| metric | what it is | alert when |
|---|---|---|
| `docrag_query_latency_seconds{decomposed}` | end-to-end, split by decomposed or not | p99 of the non-decomposed series above your SLO — the decomposed series is legitimately ~4× and should be tracked separately |
| `docrag_queries_total{outcome}` | answered / abstained / blocked | abstention rate moving more than a few points week over week |
| `docrag_stage_latency_seconds{stage}` | embed, dense, rerank, generate, fan_out | one stage growing while the others are flat |
| `docrag_documents_cited` | documents per answer | falling toward 1 on a corpus whose questions are comparative |
| `docrag_diversity_cap_hits_total` | passages dropped by the per-document cap | near zero (cap is inert) or very high (cap is doing all the work — see tuning) |
| `docrag_duplicates_collapsed_total` | passages suppressed as duplicates | a sudden drop after an ingest — dedup state may have been lost |
| `docrag_dedup_flagged_total` | passages flagged at ingest | flagged/considered ratio changing after a corpus change |
| `docrag_sub_questions` | fan-out width | at the cap often: raise `decomposition.max_sub_questions` or filter harder |
| `docrag_abstentions_total` | refusals from the generator | spikes after an ingest — retrieval may have broken |
| `docrag_provider_errors_total{service,kind}` | retries, breaker trips, rerank timeouts | any `circuit_open`; a rising `qdrant.search` rate |
| `docrag_circuit_breaker_open` | breaker state | 1 for more than a few seconds |
| `docrag_rerank_seconds` | reranking only | p99 near `rerank.timeout_seconds` — you are about to start degrading |
| `docrag_migration_progress_ratio` | backfill fraction | stuck during a migration |
| `docrag_injection_blocked_total` | screened questions | any sustained rate; it is either an attack or a user confused by your UI |

Two log events deserve alerts of their own, because each means an answer was
quietly worse than it looked:

- `fabricated_citation_dropped` — a model cited a section that was not in its
  context. Rare and important.
- `orphan_child` — a retrieved passage whose parent is missing, skipped rather
  than served as a fragment. Means the manifest and the collection disagree.

## The latency budget

Measured on a 3,200-document, 52,588-chunk synthetic corpus, hashing embedder,
lexical reranker, extractive generator. Reproduce with:

```bash
dr synth --out data/synthetic --chunks 50000
RAG_CORPUS_DIR=data/synthetic dr ingest
dr loadtest --requests 200 --workers 1,4,8,16,32 --out loadtest.json
```

**Qdrant server** (v1.15.4, same host):

| workers | requests | qps | p50 ms | p95 ms | p99 ms | max ms | errors |
|---|---|---|---|---|---|---|---|
| 1 | 200 | 32.4 | 23.6 | 85.5 | 94.3 | 133.0 | 0 |
| 4 | 200 | 30.8 | 91.2 | 335.7 | 406.3 | 454.4 | 0 |
| 8 | 200 | 29.9 | 204.4 | 630.8 | 790.0 | 860.8 | 0 |
| 16 | 200 | 31.0 | 415.1 | 1074.0 | 1269.1 | 1324.6 | 0 |
| 32 | 200 | 29.7 | 767.7 | 1899.2 | 2380.2 | 2688.9 | 0 |

Single-query, sequential: single-document p50 22 ms / p99 35 ms;
cross-document (12-way fan-out) p50 85 ms / p99 94 ms.

**Embedded (in-process) mode**, same corpus and same queries:

| workers | qps | p50 ms | p99 ms |
|---|---|---|---|
| 1 | 0.55 | 770 | 8,315 |
| 4 | 0.53 | 4,319 | 17,833 |
| 8 | 0.50 | 13,209 | 30,856 |

Read those two tables together. Throughput is flat at ~30 qps on the server
across every concurrency level, and latency rises linearly with workers — the
benchmark saturates at about 30 queries per second per process and then queues.
That ceiling is the *client* process, not Qdrant: it is one Python process
doing embedding, collapse, diversity, reranking and sentence scoring under the
GIL. Scale by adding API replicas, not threads.

Embedded mode is 25× slower at p50 and does not improve with concurrency at
all, because it is exact brute-force search in the same process. It is the
right choice for development, tests and CI, and the wrong one for anything
serving users. The load test's own report says so in its notes.

Three things this benchmark does not measure, each of which will dominate in a
real deployment:

- **An API embedder** adds 30–200 ms of round trip per query. The `embed` stage
  is tracked separately in every trace so the two can be reasoned about apart.
- **A model-backed generator** adds a full generation per sub-answer plus one
  synthesis. A 12-way fan-out is 13 model calls. Set
  `decomposition.max_sub_questions` with that in mind, not with retrieval cost
  in mind.
- **A cross-encoder reranker** adds tens of milliseconds per candidate on CPU.
  `rerank.timeout_seconds` bounds it, and exceeding it degrades to dense order
  rather than failing.

Ingest throughput for capacity planning: 3,200 documents / 52,588 chunks in
94 s against a server (≈560 chunks/s), 126 s embedded. That is with the hashing
embedder; with an API embedder, ingest time is `chunks / (batch_size ×
parallelism) × round_trip`.

## Tuning

### `retrieval.max_per_document` (default 3)

The diversity cap. It decides how much of one document may occupy the answer's
context.

Lower it (2) when questions are predominantly cross-document comparisons and
`docrag_documents_cited` is running lower than the number of documents the
questions are about. Raise it (5–8) when questions are predominantly about one
document at a time and answers feel truncated — `docrag_diversity_cap_hits_total`
will be high and `documents_cited` near 1, which means the cap is throwing away
context from the *right* document.

The cap is already lifted automatically for searches scoped to a single
document, so a filtered UI does not need a different setting.

Per-request override: `--max-per-document` on the CLI, `max_per_document` in
the query body.

### `dedup.threshold` (default 0.80)

Read the sweep table in `docs/ARCHITECTURE.md` before touching this. Tune it
*down* only when inspection shows your 0.70–0.80 band is genuinely boilerplate;
tune it *up* when `dr dedup-report` shows families whose members differ in ways
your users ask about.

Changing it requires a full re-ingest, because flags are written at ingest
time: `dr ingest --rebuild`.

### `retrieval.candidates` (default 60)

The over-fetch. It is what gives collapse and the diversity cap something to
work with. Below about 5× `top_k` the cap has nothing to choose from; above a
few hundred you are paying for candidates that the rerank pool discards. Raise
it when a corpus has very large duplicate families — the collapse stage removes
family members before the cap sees them.

### `decomposition.max_sub_questions` (default 12)

Caps the fan-out. Every sub-question is a retrieval (and, with a model, a
generation). When answers regularly report "of N matching; fan-out capped",
either raise this — knowing the latency and token cost is linear in it — or
tighten the filter so the population is smaller.

### `store.max_inflight_searches` (default 32)

Bounds concurrent searches through one store client. A fan-out multiplies
request concurrency by its width, and the client's connection pool is what
fails first: at 16 threads against a 52k-point server, 2 in 1,000 searches
failed with `[Errno 9] Bad file descriptor` before this bound existed. Searches
are also retried under a short policy and a circuit breaker, so a transient
failure costs latency rather than an error.

## Runbook: re-embedding with no downtime

Changing embedding model or dimension invalidates every vector. The alias makes
it a live operation.

```bash
# One command runs the whole sequence and refuses to swap unless it verifies.
dr migrate --dim 1536 --provider openai --model text-embedding-3-large
```

What it does, and what to check at each point:

1. **begin** — creates `docrag_v2` with the new dimension and fingerprint. The
   alias still points at `docrag_v1`. Queries are unaffected.
2. **dual-write** — every ingest and delete from this point lands in both
   collections, so the target does not fall behind while the backfill runs.
3. **backfill** — re-embeds every point from its stored text, in batches.
   Watch `docrag_migration_progress_ratio`. This is the long step; it is restartable
   by re-running the command, because the target upserts by the same point ids.
4. **verify** — compares point counts and, for twenty golden questions, the
   top-10 document overlap between the two collections *each queried in its own
   embedding space*. Re-embedding 158 points from 256 to 512 dimensions gave
   0.72 overlap; a much lower number means the new embedder is not seeing the
   same corpus and is worth investigating before swapping. Verification failure
   leaves the alias untouched and the target in place for inspection.
5. **swap** — one atomic alias update. `swap()` refuses unless the migration
   reached the `verified` phase.
6. **retire** — `--retire` deletes the old collection. Omit it. Keep the old
   one until you are satisfied; `retire_source()` refuses to delete the
   collection the alias points at.

**After the swap you must update the configured embedder** (`RAG_EMBEDDING_DIM`,
`RAG_EMBEDDING_PROVIDER`, `RAG_EMBEDDING_MODEL`) and restart. Until you do,
startup refuses to serve the new collection with the old embedder — that is the
fingerprint check working, and it is the failure you want rather than silently
returning results ranked by noise.

**Rolling back** before you retire the source: point the alias back.

```python
from docrag.store.migration import Migration   # or, equivalently:
# qdrant: update_collection_aliases → alias "docrag" → docrag_v1
```

Set the embedder configuration back at the same time.

## Runbook: deleting a document

Deletion must be provable, because "we deleted it" is a claim someone may have
to make to a regulator.

```bash
dr delete vendor-iris
# vendor-iris: deleted (16 points) purged
```

`purged` is not decoration: it re-checks that the collection holds zero points
for that id, that the manifest has no entry, and that no parent in the manifest
belongs to it. The command exits non-zero if any check fails. Over HTTP,
`POST /delete` returns the same check per id.

Two things deletion deliberately does *not* do:

- It does not re-elect canonicals for duplicate families whose canonical
  belonged to the deleted document. Their `duplicate_of` now names a chunk that
  no longer exists — a **stale duplicate pointer**. Re-election at delete time
  means rewriting payloads on hundreds of points under live traffic. `dr
  dedup-report` detects the condition, names the families and exits non-zero;
  `dr ingest --rebuild` fixes it.
- It does not remove the document from a migration target unless a dual-writer
  is installed. Delete during a migration through the same service instance, or
  re-run the delete after the swap.

## Troubleshooting

| symptom | likely cause | check | fix |
|---|---|---|---|
| Startup fails: "collection was built with embedder X but configured embedder is Y" | config and collection disagree after a migration or a config edit | `dr stats` shows the collection's embedder | set the embedder to match, or `dr migrate` to re-embed |
| Startup logs `manifest_orphaned` and re-ingests everything | manifest on disk describes a collection this store does not have (common after switching between `:memory:` and a path) | the warning names both | nothing — it is the safe behaviour; the alternative is an empty collection the manifest claims is full |
| Every answer cites one document; questions are comparative | decomposition is not firing | `strategy=` in the query output; `docrag_sub_questions` flat at 0 | the question needs a comparative or enumerative form *and* an identifiable population — add a `doc_types` filter, or add your corpus's vocabulary to `decomposition.type_words` |
| A comparative answer covers fewer documents than expected | fan-out cap | the answer says "of N matching; fan-out capped at M" | raise `decomposition.max_sub_questions`, or filter to a smaller population |
| Answers omit a clause you can see in the document | the passage is a flagged duplicate and the search was unscoped | `dr query ... --include-duplicates` returns it | expected: scope by `--doc-id`/`--counterparty`, or ask an enumerative question so it fans out |
| `dr dedup-report` exits non-zero with "stale duplicate pointers" | a canonical's document was deleted | the report names the families | `dr ingest --rebuild` |
| Ingest reports everything "unchanged" but the collection is empty | manifest from another store, or a rebuild that removed points without the manifest | `dr stats` points vs `documents` | `dr ingest --rebuild` |
| Answers are `degraded=true` | the reranker timed out or failed; dense order was served | `docrag_provider_errors_total{service=~"rerank.*"}`, `docrag_rerank_seconds` p99 | raise `rerank.timeout_seconds`, reduce `rerank_candidates`, or switch to `provider: lexical` |
| Latency p99 climbs while p50 is flat | queueing — concurrency above what one process serves | `docrag_stage_latency_seconds` flat per stage while total rises | add API replicas; do not add threads (the GIL is the ceiling — see the load-test tables) |
| `docrag_provider_errors_total{kind="circuit_open"}` rising | Qdrant is unreachable or failing persistently | Qdrant health; the breaker opens after 10 failures and half-opens after 15 s | fix the store; queries fail fast rather than hanging while it is open |
| Occasional `[Errno 9] Bad file descriptor` in logs, no failed requests | the REST client's connection pool under fan-out concurrency | `docrag_provider_errors_total{service="qdrant.search"}` — retries are counted, failures are not | expected at low rates; if it rises, lower `store.max_inflight_searches` |
| Answers refuse questions the corpus can answer | an abstention gate is too tight for your corpus | the refusal text names the gate: an unknown name, uncovered content terms, or a missing year | check retrieval first with `--sources`; if retrieval is right, the content gate's term list in the message shows what it wanted |
| A question about document A is answered with document B's numbers | the two documents' clauses are near-identical and the question did not name A distinctly | `dr query --sources` shows which documents were retrieved | name the counterparty, or use `--doc-id`; the named-document scoping matches on counterparty and distinctive title words |
| 429s from a client that is within its limit | per-process rate limiting across replicas | replica count × configured limit | raise the limit proportionally, or move the limiter behind Redis |
| `/health` returns `ready: false` | the collection is empty or the alias points nowhere | `dr stats` | run `dr ingest` |
| Metrics show `docrag_documents_cited` near 1 and `diversity_cap_hits` very high | the cap is fighting the corpus | the query mix | raise `retrieval.max_per_document` if questions are single-document; lower it if they are comparative |

## Backups

Two things need backing up and they have different recovery stories.

**The Qdrant collection** — use Qdrant snapshots. Restoring one restores the
vectors and payloads, which is everything a query needs.

**`var/manifest.json`** — content hashes, parent text and the dedup index.
Losing it does not break queries; it breaks *incremental* ingestion, because
every document looks new and every duplicate becomes a new canonical. Recovery
without a backup is `dr ingest --rebuild`, which is a full re-embed.

Back up both, or accept a rebuild. The manifest is small — 170 KB for 13
documents' worth of parents and signatures; budget roughly 1 KB per chunk.

## Security notes

- JWT verification uses an explicit algorithm allow-list from configuration.
  Without one, PyJWT honours the token's own header — `alg: none` accepts an
  unsigned token, and `alg: HS256` against an RS256 deployment lets an attacker
  sign with the published public key.
- Auth failures return "invalid token" and log the reason. "Signature
  verification failed" versus "token expired" is a useful oracle for an
  attacker and no use to a client, which can only fix one of them anyway.
- The rate limiter keys on the JWT subject, falling back to the client address
  when auth is disabled, so a development server still has a limit.
- Question text is screened for prompt injection before retrieval; blocked
  questions are counted and logged with the matched fragment, and never reach
  the store or the model.
- `pip-audit` runs in CI on every pull request.
- Secrets are `SecretStr` and never logged. `dr stats` and `/health` report
  *which* defaults are insecure, never their values.
