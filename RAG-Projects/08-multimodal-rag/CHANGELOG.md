# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-09-25

First release. Multimodal RAG over text, tables and images, with layout-aware
ingestion, a joint text-image retrieval space, cross-modal reranking and a
quality gate built around visual grounding.

### Added

**Ingestion**

- Layout-aware PDF parsing: columns found as two-dimensional empty strips,
  words bucketed by column *before* lines are grouped, blocks classified
  (heading / body / caption / footer), reading order by band with footers last.
- Full-width lines that cross a gutter kept whole, decided by the gap at the
  gutter rather than by x-position alone.
- Caption association by vertical proximity plus horizontal overlap, below
  preferred over above; a caption consumed by a figure or table is removed from
  the text stream.
- Table extraction by two strategies: ruled tables from their rules,
  whitespace-aligned tables restricted to regions where three or more
  consecutive lines share three or more column starts. Every table kept both as
  structured rows and linearised into sentences.
- A naive `linear` parser, kept so `mr parse --compare` can show what
  layout-awareness is buying. Refused in `prod`.

**Vision**

- Chart reading from pixels: bar and line charts read for labels, values,
  ordering and trend; schematics and photographs declined with no series
  attached.
- Values reported in `axis-relative` units unless an axis is labelled, rather
  than inventing absolute numbers.
- `VisionModel` protocol with offline, OpenAI and Anthropic implementations,
  and a `FallbackVision` wrapper that degrades to the pixel reader and records
  what happened.
- Figures described once at ingest, never per query.

**Retrieval and answering**

- Joint text-image embedding space: 17 interpretable named slots plus 12 hue
  buckets offline (with `explain()`), real CLIP/SigLIP behind the `clip` extra.
- Reciprocal rank fusion across the text and image spaces with per-modality
  weights — never a numeric comparison between a text-text and an image-text
  similarity.
- A figure floor for visually phrased questions, and `matched_on` provenance
  (`image` / `caption` / `text` / `both`) on every result.
- Cross-modal reranking onto one scale.
- Cited answers with the retrieved figure bytes inline as base64, explicit
  `Degradation` records, and abstention decided *before* generation from a
  corpus-term unknown ratio.

**Interfaces**

- CLI (`mr`): `ask`, `search`, `explain`, `parse`, `figures`, `tables`,
  `ingest`, `status`, `health`, `eval`, `demo`, `serve`.
- HTTP API: `/ask`, `/search`, `/explain`, `/health`, `/status`, `/metrics`,
  `/images/{name}`; JWT bearer auth with the algorithm taken from configuration,
  audience and issuer verified and `exp` required; per-principal sliding-window
  rate limiting; question sanitisation that strips instruction framing rather
  than rejecting the question.

**Evaluation**

- 32 golden examples (11 image-only) with deterministic judges: visual
  grounding, answer accuracy, citation integrity, modality precision, table
  structure, layout fidelity, caption association, figure description,
  abstention.
- `mr eval` as a gate: thresholds plus regression tolerance against
  `eval_baseline.json`, wired into CI with no key and no network.
- An ablation test that removes every figure from the index and requires each
  image-only question to lose its answer.

**Operations**

- Layered configuration (`base.yaml` → `<env>.yaml` → `MM_` environment
  variables) with a `prod` guard that refuses development secrets, uncited
  generation and the naive parser.
- structlog JSON logging, OpenTelemetry tracing, Prometheus metrics, circuit
  breakers and retries.
- Multi-stage Dockerfile (wheel built in one image, installed into a clean
  one), docker-compose with Prometheus and an OTLP collector, GitHub Actions CI
  across Python 3.11 and 3.12 including a `pip-audit`, a container smoke test
  that asks a visual question, and an assertion that the `prod` guard fires.

### Fixed during development

Kept because each one is a mistake worth not repeating.

- **The whole page returned as a 29-row table.** `pdfplumber`'s whitespace
  strategy over a full page swallowed all the prose — and *removed* it from the
  text stream, so the damage looked like missing paragraphs rather than a bad
  table. Fixed by restricting the unruled strategy to aligned regions and
  tightening the acceptance test (rectangular, ≥85% short cells, ≥30% numeric).
- **A stray heading after an unruled table.** The extraction mask used the cell
  box rather than the region box, leaving a wrapped header word behind as its
  own block.
- **Column interleaving reproduced inside the layout parser.** Lines were
  grouped before words were assigned to columns, so a line in column 0 merged
  with the line beside it in column 1 — the exact failure the parser exists to
  prevent. Words are now bucketed first.
- **Lengthening one caption merged the two columns.** A one-dimensional
  coverage histogram let a single wide line close the gutter for the whole
  page. Replaced with per-(x-bin, y-band) occupancy and a `max_band_occupancy`
  ceiling.
- **A caption split at the gutter left a block reading `"basis."`.** The
  mirror-image bug of the one above: bucketing word by word split a full-width
  line. Now decided by the gap at the gutter, with tests pinning both
  directions.
- **Captions emitted twice**, once as figure text and once as a paragraph, so
  the same sentence was chunked, embedded and retrieved as if two sources had
  said it.
- **Footers emitted between the columns** instead of last in the reading order.
- **A photograph classified as a diagram** by distinct-colour count. Replaced
  with a blank-fraction test.
- **Citation markers that did not resolve**: text chunks cited
  `[Regional demand]`, which the citation regex did not match (now
  `[Section: …]`), and tables were labelled `[Table 2.ef1d]` (now numbered per
  document).
- **The definition of levelised cost outranked the chart containing the
  answer.** The extractive answerer preferred the paragraph defining the metric
  over the figure that answered the question; fixed by restating the pixel
  reading first and forcing the top figure line into visual answers.
- **An out-of-scope question answered from the nearest paragraph.** Added an
  unknown-term ratio and an abstention check that runs before generation.
- **The abstention judge looked for a phrase the system never emits** — it
  scored every correct refusal as a failure. Judges are now matched against the
  refusals the generator actually produces.
- **Eight identical degradation records per response.** One rerank outage
  produced one record per candidate; deduplicated to one per stage per request.
- **A four-source answer reporting eight sources.** Several chunks share a
  citation marker because a marker names a place in a document, not a chunk;
  the citation list is now deduplicated while the context keeps a line per
  chunk.
- **The golden set leaked an image-only answer.** The outage table was keyed by
  cause, so an answer reciting its rows contained "Weather" without having
  chosen anything, and the ablation test read that as the question surviving
  without the image. The table is now keyed by district, and the reasoning is
  recorded in `scripts/make_corpus.py`: a leak is a leak at the level of the
  label, not the value.
- **`mr demo` crashed on a rich markup tag** opened in one `console.print` and
  closed in the next — markup is parsed per call. Invisible to unit tests,
  which call the functions rather than the command.
- **`GATE PASSED` wrapped across two lines** at narrow terminal widths, so a
  CI step grepping for it would have gone green on a string that was no longer
  there. The verdict now gets a line of its own.
- **The CI gate could not fail.** `mr eval --json | tee` returns `tee`'s exit
  status under GitHub's default `bash -e`; `set -o pipefail` added.
- **PyJWT warned about key length on every local run** because the development
  secret was 27 bytes. Lengthened — the health check catches it by prefix, which
  is a signal someone reads, unlike a warning that fires every time.

[0.1.0]: https://github.com/example/multirag/releases/tag/v0.1.0
