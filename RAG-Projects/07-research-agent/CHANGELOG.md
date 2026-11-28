# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-09-17

First release: an autonomous research agent that plans, reads full sources
across three provider kinds, reconciles claims into agreement / disagreement /
uncorroborated, and writes a report that passes a citation-integrity gate.

### Added

- **Bounded map-reduce research loop** with a coverage critic
  (`loop.py`, `critic.py`). Six independent termination conditions; the reason a
  run stopped is reported, logged and counted. Driven in tests by a critic
  hard-wired to be never satisfied.
- **Reading, not skimming** (`sources/fetch.py`): a readability implementation
  over `html.parser` (paragraph-density scoring, link-density penalty, class/id
  evidence), PDF text extraction with page caps, `robots.txt`, per-host delay,
  byte caps, retries with a circuit breaker, and graceful degradation after
  consecutive failures.
- **Three source kinds, three retrieval mechanisms** (`sources/`): BM25 over an
  index for web and academic, dense retrieval for the internal corpus. Live
  implementations for Tavily and arXiv (which fetches the PDF, not the
  abstract); offline implementations over a committed 18-source library.
- **Claims as the unit of knowledge** (`claims.py`): verbatim quotes,
  conservative decontextualisation, quantity extraction with clause-bounded
  context, and a heuristic extractor plus an LLM extractor whose output is
  dropped when a quote is not verbatim in the source.
- **Agreement and disagreement detection** (`consensus.py`): seed-linkage
  clustering over the stronger of IDF overlap and embedding cosine; numeric and
  rebuttal conflict tests; independence counted by source.
- **Schema-validated report generation** (`report/`) and a **quality gate**:
  citation integrity, claim grounding, uncited sentences, bibliography hygiene.
- **Human-in-the-loop plan approval**: `POST /plan` → `POST /approve`, the plan
  travelling in the request so the approver signs what they read; editing an
  approved plan clears the signature.
- **Evaluation harness and golden set**: 32 examples over the committed library,
  run in CI with no key and no spend. Every judge is tested against a
  deliberately broken report.
- CLI (`ra`), FastAPI service, JWT auth with scopes and per-principal rate
  limiting, Prometheus metrics, OpenTelemetry tracing, layered configuration
  with a production guard, Dockerfile, docker-compose, CI, pre-commit.
- Committed sample report at `docs/examples/sample_report.md`, regenerated and
  diffed in CI.

### Fixed during development

Recorded because each one was a silent failure — the system looked like it was
working.

- **Claims were being extracted per *line*, not per paragraph.** Every source in
  the corpus is hard-wrapped, so most claims were truncated mid-clause into
  grammatical-looking fragments that scored well on relevance and meant nothing.
- **A metric's name was read as a measurement.** `recall@10` yielded the
  quantity `10`, which then "disagreed" with a recall value of `0.90`.
- **Numbers inherited their neighbours' context.** In "…a target at 0.70 chain
  completion rather than at 0.90 recall…" the 0.90 picked up "chain completion"
  and the sentence appeared to contradict itself. Fixed by bounding a number's
  context at the nearest clause boundary.
- **A rate was compared with a count.** "200 annotations per quarter" was
  reported as contradicting "150 annotations".
- **Plain negation was treated as rebuttal.** "Evaluation is not affordable at
  full volume" against "evaluation costs more than the requests" is agreement
  written two ways. Replaced with judgement markers, and substitution markers
  that only count when what is rejected appears in the other claim.
- **Single-linkage clustering chained**, so a group about recall targets
  absorbed an internal RFC about mandatory metrics. Replaced with seed linkage.
- **A pronoun was used as an antecedent**, producing "We contradicts the common
  assumption" attributed to nothing.
- **A semicolon split appended a full stop**, which broke the verbatim-quote
  check silently until the gate caught it.
- **Relevance was scored against the planner's template sentence**, so the source
  titled *What RAG evaluation actually costs* was fetched, read, and produced
  zero claims on a question about cost.
- **`body` won the readability contest every time**, because it accumulates
  every paragraph in the document; and the class/id penalty was applied to
  paragraphs rather than to candidates, so a forty-item navigation menu
  outscored the article.
- **Report groups were truncated by rank alone**, dropping the one source that
  answered the sub-question on three golden examples. Every source that produced
  a claim now gets a slot first.
- **84% of runs ended on `max_iterations`** producing reports identical to two
  iterations earlier. An iteration that reads nothing new now ends the
  sub-question; the rate is 0%.
- **Block quotes read as uncited**, because sentence-splitting separated a quote
  from the attribution after it.
- **`build_settings("prod")` reported `env="test"`** under a shell with
  `RA_ENV=test`, so `configs/prod.yaml` loaded but the production guard never
  fired.
- **The stemmer split "relevance" from "relevant"**, so a question about
  "relevance judgements" scored just under the floor against the one paper that
  answered it. Fixed by normalising `-anc/-enc` to `-ant/-ent` *after* the other
  rules, having first rejected outright suffix stripping, which mangled
  "content" → "cont" and split singulars from plurals.
- `HTTP_422_UNPROCESSABLE_ENTITY` is deprecated upstream; the suite turns
  `DeprecationWarning` into a failure, which is how this was caught.

### Known gaps

None currently marked in the golden set. Two limitations are known and
documented rather than worked around:

- **Derivational synonymy beyond the `-ance/-ant` pair** is not handled.
  "annotation" and "labelling" are the same thing to a reader and different
  tokens here, so a question phrased in one vocabulary can miss a source phrased
  in the other. The LLM claim extractor mitigates it; a synonym layer is the
  obvious next step and was not added because a hand-written synonym list is a
  maintenance burden that silently rots.
- **The "every sentence is cited" rule is scoped to the executive summary and
  findings.** Open questions, limitations and the run record are statements
  about the process rather than the world. The exemption is enumerated in
  `METADATA_SECTIONS` so that widening it is a visible change.
