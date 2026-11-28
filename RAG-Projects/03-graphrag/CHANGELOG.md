# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] — 2026-09-13

### Added

**Graph construction**
- Sentence-aligned chunking that never splits a sentence, because a split
  sentence is a permanently lost relation.
- Two extractors behind one interface: an LLM extractor with pydantic-validated
  structured output and optional gleaning, and a deterministic pattern
  extractor for offline and CI use.
- Entity resolution: n-gram, exact, acronym and head-word blocking; structural
  rules; digit-signature and length-ratio guards; fuzzy, embedding and
  LLM-judge stages; a merge-time transitivity guard.
- Full provenance on every entity and relation — merged mentions, supporting
  chunks, source documents.

**Communities**
- Leiden community detection implemented in-repo (Traag et al., 2019), with the
  refinement phase, γ-connectivity and randomised merges.
- A hierarchy with verified nesting: a community spanning two parents is a
  build-time failure rather than a silent `[0]`.
- Community summarisation, LLM or extractive, with salient source sentences so
  summaries carry thematic vocabulary and not only structure.

**Retrieval**
- LOCAL: entity linking over three channels combined by max, k-hop traversal,
  subgraph-to-text rendering, ranked source chunks, and a confidence score.
- GLOBAL: community selection with a *relative* score cutoff, map-reduce over
  summaries with per-community relevance scores.
- A query router: heuristic first, model only when unsure, biased toward local.
- Graceful fallback to dense chunk retrieval when either mode declines, with
  the reason recorded in the response and in a metric.

**Storage**
- In-memory networkx backend with JSON persistence, schema versioning and
  atomic writes.
- Neo4j backend with batched UNWIND writes and single-query k-hop traversal.
- One conformance suite run against both backends.

**Incremental ingestion**
- Adds documents without rebuilding; resolves against existing entities so ids
  stay stable.
- A document manifest so unchanged documents are genuinely skipped.
- A changed document is a delete plus an insert, so superseded facts do not
  linger alongside their replacements.
- A staleness ratio that drives community recomputation, and says plainly that
  global search is behind until it runs.

**Evaluation**
- 42 golden examples: local, multi-hop, global, fallback and must-abstain.
- 57 labelled entity-resolution pairs, scored overall and on the hard slice.
- A designed community ground truth, so partition quality is checked against
  something other than the optimiser's own objective.
- RAGAS-style metrics computed lexically, with mandatory digit matching so a
  fabricated figure scores zero rather than 0.8.
- A vector baseline on the same questions, so the graph's contribution is
  falsifiable.
- A promotion gate: absolute thresholds AND no regression against a committed
  baseline. Abstention has no tolerance band.

**Operations**
- `kg` CLI: build, query, compare, ingest, recompute, entity, communities,
  merges, eval, eval-resolution, stats, serve.
- HTTP API with JWT auth (explicit algorithm allow-list), Prometheus metrics
  and OpenTelemetry spans.
- Production refuses to start with a development *or weak* secret.
- Injection screening on the query **and** on retrieved graph context.

### Fixed during development

Recorded because each was a silent failure that produced a plausible graph:

- **An ungrouped alternation in the gap patterns** bound looser than the
  regex anchors, so a bare "supplied" anywhere in the gap matched the active
  rule. The graph recorded that a battery cell supplies the company that makes
  it. Every rule using an alternation was affected.
- **Entity spans crossed punctuation**, producing entities like "Aurora-6
  Helion Dynamics" and "RIDGEPORT Helion Dynamics" that exist nowhere in the
  corpus.
- **Sentences never ended after a year** — a "preceded by a digit" guard meant
  to protect decimals suppressed every real break after "2027.", so unrelated
  entities became adjacent and the extractor invented edges between them.
- **`@computed_field` values were serialised and then rejected on load**, so a
  saved graph could not be read back. Invisible to every in-memory test.
- **Unchanged documents were never detected as unchanged**, because the hash
  was derived from chunk text, which is not the document's text. Every ingest
  re-extracted everything.
- **`new_entities` counted matched entities too**, so a no-op ingest reported
  adding the whole graph.
- **The global-search cutoff was an absolute cosine.** A short query against a
  long summary cannot reach it by construction, so global search silently never
  fired.
- **Extractive community summaries were purely structural**, so no thematic
  query could match them.
- **The abstention gate rejected almost everything** when applied to all
  content words; restricted to capitalised names, it catches what it should.
- **A question naming a figure the evidence lacks** was answered from the
  neighbourhood — a fabrication assembled entirely from true sentences.
- **The backend conformance suite had no teeth**: four of nine checks passed
  against a store that stored nothing.

[Unreleased]: https://github.com/example/kgrag/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/example/kgrag/releases/tag/v0.1.0
