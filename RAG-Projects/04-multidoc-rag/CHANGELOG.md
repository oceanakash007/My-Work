# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] — 2026-09-16

### Added

**Ingestion**
- Parent–child chunking: sections (~1500 tokens) as parents, sentence-aligned
  passages (~200 tokens, 30-token overlap, heading-prefixed) as children.
  Oversized sections split at sentence boundaries when a single paragraph
  exceeds the parent budget.
- Near-duplicate detection with MinHash (k=128) over 5-word shingles, indexed
  with LSH. Duplicates are flagged with a `duplicate_of` pointer and kept, so a
  document-scoped query still finds that document's own copy.
- A digit-signature veto: differing numbers block a duplicate regardless of
  Jaccard, because "36 months" and "24 months" in otherwise identical text are
  two different contracts.
- An idempotent, incremental pipeline. Unchanged documents are skipped by
  content hash; changed documents are delete-then-insert; deletion is confirmed
  by count and manifest check.
- A manifest written atomically, carrying content hashes, parent text and the
  dedup index, versioned and tagged with the dedup scheme.

**Store**
- One Qdrant adapter over embedded and server modes, with a conformance suite
  that runs against both.
- Queries address a collection *alias*, never a collection by name.
- A sentinel point carrying the embedder fingerprint; startup refuses to serve
  a collection built with a different embedder.
- Metadata pre-filtering inside the search: document type, department,
  counterparty, author, year range, tags.
- Zero-downtime re-embedding: create, dual-write, backfill, verify, atomic
  alias swap, rollback, retire.

**Retrieval**
- Over-fetch (60) → duplicate-family collapse → one child per parent →
  diversity cap (≤3 per document) → rerank (30) → top-k (8), grouped by
  document in reading order.
- The diversity cap is lifted for searches scoped to a single document.
- Two rerankers behind one protocol: a `sentence-transformers` cross-encoder
  and a deterministic lexical reranker, both under a timeout with a documented
  fallback to dense order.
- Query decomposition: exact per-document fan-out for comparative and
  enumerative questions, LLM facet decomposition with validation for topical
  ones, a reported cap, and parallel sub-question execution.
- Unscoped questions naming a document are scoped to it, which is what makes a
  flagged duplicate clause retrievable for its own document.

**Generation**
- Per-claim `[doc_id § heading]` citations, with fabricated locators dropped
  and logged.
- An extractive generator with IDF-weighted, phrase-aware sentence scoring, and
  a structured per-document comparison for decomposed questions that says
  plainly it is listing rather than synthesising.
- Three abstention gates: an unknown name, uncovered content terms, and a year
  absent from the evidence the top claim rests on.
- Prompt-injection screening before retrieval.

**Service, API and CLI**
- FastAPI app: `/health`, `/metrics`, `/stats`, `/query`, `/ingest`, `/delete`.
- JWT bearer auth with an explicit algorithm allow-list, and per-principal
  sliding-window rate limiting that also applies when auth is disabled.
- `dr` CLI: `ingest`, `query`, `delete`, `migrate`, `synth`, `loadtest`,
  `eval`, `dedup-report`, `stats`, `serve`.

**Quality and scale**
- 40 golden examples across single, comparative, enumeration, filtered and
  abstention kinds; a promotion gate on absolute thresholds *and* no regression
  against a committed baseline.
- Three multi-document metrics beyond the usual four: citation coverage,
  citation precision, and cross-document rate — plus a dedup-effect measurement
  and a plain dense top-k baseline for comparison.
- A synthetic corpus generator with byte-identical boilerplate and distinct
  material terms, and an in-process load test reporting percentiles under
  concurrency.

**Operations**
- Structured logging, OpenTelemetry tracing, Prometheus metrics.
- Retries with full jitter, circuit breakers, bounded in-flight searches.
- Multi-stage Dockerfile running as a non-root user, docker-compose with
  Qdrant, CI with lint, types, tests, the quality gate, server conformance,
  `pip-audit` and a Docker smoke test.

### Fixed during development

Each of these was found by a test or a measurement, and each is recorded where
it happened:

- **Environment variables could not override YAML.** `Settings(**layered)`
  ranks init kwargs above environment variables in pydantic-settings, so any
  key present in `base.yaml` was un-overridable. `RAG_EMBEDDING_DIM=512` was
  silently ignored; found while running the migration runbook. The YAML is now
  a settings *source* ranked below the environment.
- **Updates were reported as adds.** The ingest report checked the manifest
  *after* the stale entry had been removed, so every update logged as `added`.
- **Nested computed fields broke JSON round-trips.** Excluding computed fields
  at dump time handles only the top level; `Decomposition.decomposed` still
  went out and was refused on the way back in. Models now drop their own
  computed keys at validation time, at any depth.
- **Citations containing a numbered heading were parsed in half.** The sentence
  splitter broke on the full stop inside `[vendor-acme § 3. Fees and Payment]`,
  so no locator matched and all were dropped. Locators are lifted out before
  splitting.
- **A document-scoped sub-question lost its own Services clause** because the
  diversity cap applied before reranking and the clause was that document's
  fourth dense hit. The cap is now lifted for single-document scopes.
- **The reranker rewarded clauses that repeated the party's name.** "What is the
  initial term of the Acme Logistics agreement?" ranked Acme's *termination*
  clause above its *term* clause, because across templated clauses the rare
  terms are the names. The document title is now prepended to the reranked
  text.
- **Fan-out inserted the document title into each sub-question**, and the
  title's words matched every contract's preamble better than the clause the
  question was about. The population phrase is now removed and nothing is
  inserted.
- **Three contracts with no termination-for-convenience right were answered
  with their renewal notice**, which reads as if they had a 15-day convenience
  period. The renewal sentence scored 0.506 against 0.494 for "Neither party
  may terminate for convenience" — a near-tie that a number then decided. A
  phrase-proximity signal separates them, and a quantity is now an additive
  tie-break rather than a multiplier.
- **Parents could exceed their configured maximum** when a single paragraph did;
  splitting now falls through to sentences, with a margin for per-sentence
  token rounding.
- **Searches failed intermittently under fan-out concurrency** — 2 in 1,000 at
  16 threads against a 52k-point server, `[Errno 9] Bad file descriptor`, with
  the next attempt succeeding. Searches now run under a retry policy and a
  circuit breaker, with in-flight concurrency bounded by a semaphore.
- **`datasketch` 2.0 refuses to load signatures without a scheme.** A signature
  reloaded under the wrong scheme compares as unrelated to everything and every
  re-ingested duplicate becomes a new canonical. The scheme is pinned and
  stored in the manifest, and a mismatched manifest is refused with an
  actionable message.
- **A manifest left on disk from a different store made every document look
  unchanged**, leaving the collection permanently empty. An orphaned manifest
  is now discarded with a warning.
- **The dedup veto counter counted candidate pairs, not children**, reporting
  1.3 million vetoes on a 3,200-document corpus. It counts children now, and
  identical-text families short-circuit instead of comparing every member.
- **Percentiles used rounding rather than nearest-rank**, so p50 of 1..100 was
  51.
- **The embedded store's path resolved against the working directory** while
  every other configured path resolved against the repository root. Running
  `dr` from anywhere else opened a different, empty store while still reading
  the repository's manifest — 13 documents, 0 points, no error, every query
  empty. Found by running the CLI from outside the repository after a
  non-editable install. A second check now catches the general condition: a
  manifest describing a collection that exists and is empty is reset rather
  than trusted.

### Known limitations

- The offline generator is extractive and the offline ranker is lexical;
  neither can see polarity ("Neither party may terminate for convenience"
  covers a question's terms as well as a clause granting the right). A test
  pins this so it is not mistaken for a bug.
- Dedup has one measured false positive on the bundled corpus, at J=0.85.
  Mitigated downstream rather than by moving the threshold; the sweep is in
  `docs/ARCHITECTURE.md`.
- One of eleven cross-document golden examples (C07) misses its second document
  by 0.001 of a relative band. Documented rather than tuned away.
- Deleting a document does not re-elect canonicals for its duplicate families;
  `dr dedup-report` detects the resulting stale pointers and exits non-zero.
- The rate limiter is per-process, so N replicas allow N times the rate.
- `answer_relevancy` penalises concision; it is gated loosely for that reason.

[Unreleased]: https://github.com/example/docrag/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/example/docrag/releases/tag/v0.1.0
