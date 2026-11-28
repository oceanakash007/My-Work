# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-09-17

First release: real-time RAG over continuously updating sources.

### Added

* **Event-driven incremental indexing.** A bus (`Bus` protocol; in-memory and
  Redis Streams implementations), an ingestion worker that chunks, embeds and
  upserts by chunk id, retry with exponential backoff, and a dead-letter queue
  that keeps each event *and its error* and can be replayed.
* **Stable chunk ids and a real diff.** An edit near the end of a long document
  re-embeds one chunk rather than all of them; an unchanged redelivery costs one
  hash; a document that shrinks has its orphan chunks removed.
* **Ingestion lag as a first-class metric**, measured from the source's own
  event timestamp through every retry to the moment the content is queryable,
  and gated in the evaluation.
* **Two source kinds.** A signed webhook receiver (HMAC-SHA256 over
  `timestamp.body`, constant-time comparison, ±5-minute replay window, size
  limit before parsing) and a polling connector with three layers of change
  detection (ETag, Last-Modified, content hash).
* **Time-decayed ranking.** `similarity × recency × reliability`, exponential
  decay with a floor and a half-life configured per source kind, unit-tested to
  three decimal places against the closed form.
* **Contradiction detection.** Subject overlap, a minimum time gap, and either a
  polarity flip or a changed figure on a shared unit. A superseded statement can
  never lead an answer; a low-confidence change is reported to the user rather
  than silently resolved.
* **Staleness-aware answer cache**, keyed on `(question, chunk ids)` and
  validated against each cited chunk's **revision**, with push invalidation at
  ingestion time and a monotonic-clock TTL as a backstop.
* **Per-kind staleness flagging**, asserted in both directions.
* **HTTP API**: `/ask`, `/ask/stream` (SSE, metadata frame first), `/webhook`
  (202, signed), `/healthz`, `/readyz`, `/freshness`, `/dashboard`, `/metrics`.
* **A live dashboard** reading the Prometheus registry directly, plus a Grafana
  model with the same panels.
* **CLI** `lr` — `ask`, `explain`, `freshness`, `publish`, `poll`, `ingest`,
  `status`, `dlq`, `replay`, `health`, `eval`, `demo`, `serve`.
* **Evaluation**: a 15-document corpus with relative ages, 32 labelled examples,
  and four time-aware metrics — freshness accuracy, freshness gain,
  contradiction recall and staleness flagging — alongside the usual four.
* Layered YAML configuration, structlog, OpenTelemetry, Prometheus, retries and
  circuit breakers, injection screening, Dockerfile, docker-compose with a
  separate worker service, CI and pre-commit.

### Fixed during development

Kept because each is a trap the next implementation will fall into.

* **`build_settings("prod")` reported `env="test"`** when `LIVE_ENV=test` was in
  the shell: the environment variable outranked the explicit argument, so
  `configs/prod.yaml` loaded but the production guard never fired — a deployment
  could start with the development JWT secret and an unsigned webhook. The
  explicit argument is now an init override.
* **Redis queue depth read `XLEN`**, which counts every entry still in the
  stream whether delivered or not, so a healthy consumer that had processed a
  million messages reported a depth of a million. It now reads the consumer
  group's lag.
* **The polling connector sent both `If-None-Match` and `If-Modified-Since`.**
  RFC 9110 says a server must ignore the date when the ETag is present and
  plenty do not; `Last-Modified` has one-second granularity, so an edit within
  the same second as the previous fetch was answered `304` and silently lost. It
  now sends only the strongest validator it holds.
* **Negation was checked against content stems**, which the tokenizer strips
  "not" from — so "the migration is finished" and "the migration is not
  finished" looked identical, the one contradiction a lexical detector must not
  miss. It now reads the raw text.
* **A superseded statement could still lead the answer.** The question is
  usually phrased in the *old* vocabulary ("is the rollout still paused?"), so
  the superseded sentence out-scored its replacement on term overlap; a 0.25
  score penalty was not enough, and a penalty large enough would have suppressed
  legitimate detail everywhere else. It is now a hard partition.
* **Staleness was judged against one global age**, which flagged every reference
  document — a two-year-old support-contacts page is not stale, and a warning
  that fires on good answers is one users learn to skip. It is now per source
  kind, with the global ceiling disabled by default.
* **The answer cache kept its insertion times in a class attribute**, shared
  across every instance.
* **A test froze the mock wiki's ETag permanently**, silently disabling change
  detection for every test that ran after it. The mock server grew a reset
  endpoint and the fixture uses it.
* **`liverag_llm_tokens` was declared without the `model` label** the chat
  client used, so the first model-backed call would have raised at runtime.

### Known gaps

* `R06` ("Who is paged when the ingestion backlog grows?") — the right document
  leads and the right passage is cited, but the extractive generator returns
  only the first sentence and drops the one naming the team. Lowering the
  relative cut-off was tried and rejected: it lengthens every other answer and
  costs `answer_relevancy` across the whole set to gain one example. Measured,
  reported, excluded from the gate; see `docs/OPERATIONS.md` §11.

[0.1.0]: https://github.com/example/liverag/releases/tag/v0.1.0
