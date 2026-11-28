# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-09-25

First release. A RAG agent built on LangChain and LangGraph: a corrective
`StateGraph`, hybrid retrieval with a reranker, checkpointed conversation
memory, cancellable streaming, config-selectable tracing, and a quality gate
that fails the build when the agent stops correcting itself.

### Added

**The graph**

- An eight-node `StateGraph` with five conditional edges implementing the
  Self-RAG and CRAG patterns as control flow rather than as prompt
  instructions: documents graded for relevance, a bad retrieval reformulated,
  a corpus miss escalated to web search, an ungrounded answer regenerated, and
  an unsupportable one refused.
- Every loop bounded by a counter in typed state (`max_rewrites`,
  `max_generations`, `max_tool_calls`) under LangGraph's own
  `recursion_limit`, with a test asserting the worst path fits inside it.
- Two entries into the corrective web branch, for two different failures: no
  relevant documents after rewriting, and an answer that is grounded but
  off-topic — which regenerating from the same context cannot fix.
- A `trail` on every response: the path the graph actually took, returned with
  the answer rather than reconstructed from logs.

**Retrieval**

- `HybridRetriever`, a LangChain `BaseRetriever` wrapping
  `ContextualCompressionRetriever` over `EnsembleRetriever` over Chroma (dense)
  and BM25 (lexical), fused by reciprocal rank.
- `PairwiseReranker`, a `BaseDocumentCompressor` that drops below a floor
  rather than merely reordering, with the real `CrossEncoderReranker` one
  setting away.
- `matched_on` provenance (`dense` / `lexical` / `both`) on every result.
- Structure-aware chunking with `MarkdownHeaderTextSplitter`, headings promoted
  to metadata *and* prefixed into the indexed text so they reach the embedder,
  then stripped again before generation.
- A corpus fingerprint stored with the Chroma collection, so an edited corpus
  cannot be answered from a stale index.

**Memory**

- LangGraph checkpointing keyed by `thread_id`, with SQLite, Postgres and
  in-memory savers; `prod` refuses the in-memory one.
- Retention: `lca prune` deletes whole threads past a TTL and VACUUMs, because
  the savers expire nothing on their own.
- History-aware retrieval: a follow-up containing a pronoun carries the
  previous question's subject into the *search query* only.

**Serving**

- FastAPI with SSE streaming over `graph.astream`, disconnect detection, and
  generator close-on-exit.
- JWT bearer auth (algorithm from configuration, audience and issuer verified,
  `exp` required), per-principal sliding-window rate limiting, question
  sanitisation that strips instruction framing rather than rejecting the
  question, and a validated `thread_id` because it selects whose conversation
  to resume.
- `/history`, `/graph`, `/status` (including installed package versions),
  `/health`, `/metrics`, and `/admin/prune` behind its own scope.

**Tools**

- A calculator implemented as an AST walk over a whitelist, with guards on
  expression length, exponent size and division by zero.
- A web-search tool with a committed offline result set, so the corrective
  branch is exercised in CI, and a Tavily integration behind an extra. Fetched
  text is sanitised and fenced as untrusted.

**Observability and evaluation**

- Two tracing backends, config-selectable, with `lca status` reporting which is
  actually active.
- Metrics chosen to answer specific questions: per-node latency, per-decision
  routing counts, per-node token usage, grading verdicts, cancelled streams,
  checkpoint rows.
- 37 golden examples (35 scored, 2 recorded gaps) run through the whole graph,
  judged by deterministic implementations of the RAGAS quartet plus routing
  accuracy and correction rate, gated with a regression tolerance against a
  committed baseline, and exportable to a LangSmith dataset.

**Discipline**

- Exact pins for every LangChain and LangGraph package, and
  `tests/integration/test_smoke_after_upgrade.py`: every API this codebase
  leans on, asserted one by one, plus a test that the pins and the installed
  versions agree.
- 169 tests, `mypy --strict` clean, a packaging test that installs a built
  wheel non-editable and runs it from an unrelated directory.

### Fixed during development

Kept because each is a mistake worth not repeating.

- **YAML configuration beat environment variables.** The layers were applied by
  passing the YAML values as `Settings(**values)` — which looks equivalent to a
  low-priority layer and is the exact opposite, since init kwargs are
  pydantic-settings' *highest* priority source. `LCA_RETRIEVAL__TOP_K=17` did
  nothing at all, silently, and the docstring promising otherwise was wrong
  until a test asked. Now a real `PydanticBaseSettingsSource` at the bottom of
  the chain.
- **Per-turn state carried into the next turn.** LangGraph resumes a thread
  from its last checkpoint, so `generations` persisted: the second question on
  any thread began with its correction budget already spent, and its reported
  `trail` was both turns concatenated. Every per-turn field is now reset
  explicitly; `messages` is the one deliberate exception.
- **Relevance gated on a fraction.** With `top_k=5` and one perfect document
  the relevant fraction is 0.2, below any sensible floor — so the graph
  rewrote a query that had just worked, twice, and then left the corpus.
  Precise retrieval was punished for being precise. The gate is now a count;
  the fraction is still reported, because it is a good metric and was only a
  bad gate.
- **The routing gate could not detect a disabled corrective branch.** At 0.9
  across 35 examples it tolerates three failures, and there are exactly three
  web-route examples: turning off rewriting and web search scored 0.914 and
  PASSED. Routing is now gated at 1.0, the only metric with no tolerance,
  because it is structural rather than distributional.
- **A bare `2` counted as a rare term.** The document grader treated any token
  containing a digit as specific enough that an exact match implied relevance,
  so "What is a SOC 2 Type II report?" matched the support-tiers paragraph on
  the `2` in `12%` and was answered from it, confidently and with a citation.
- **The refusal sentinel was a substring.** `finish` looked for "does not
  cover" anywhere in the answer, and the architecture document contains the
  sentence "It does not cover the UI, alert delivery, or the federated query
  endpoint" — so a correct answer about SLA coverage was reported as a refusal.
  Matched as a prefix now: a sentinel has to be something only the generator
  can say.
- **The generator scored sentences against its own prompt.** `_latest_human`
  returned the whole prompt — fenced context included — so every retrieved
  word counted as a question term, every sentence scored as relevant, and the
  ranking collapsed to document order. The answer was fluent, cited and about
  the wrong paragraph.
- **The query rewriter rewrote the XML fence.** It took "the last line before
  the task marker", which was `<question>...</question>` including the tags, so
  every rewrite searched for the same nothing as the attempt before it.
- **Two stemming faults that each cost a correct answer.** The tokeniser kept
  trailing punctuation, so a paragraph's "administrator." and a question's
  "administrator" were different terms; and "delete"/"deleted" stemmed
  differently because the `-ed` rule left "delet" while the bare verb kept its
  "e".
- **Citations vanished from the terminal.** `[pricing > Retention pricing]`
  is indistinguishable from a rich markup tag, so rich parsed it as a style and
  removed it — while the JSON output was fine, which is how it went unnoticed.
- **Logs shared stdout with results.** One structlog line in front of the
  payload made `lca prune --json | jq` fail with "Extra data". Diagnostics now
  go to stderr, including from commands that never configure logging.
- **The heading trail was repeated three times in every answer**, once as the
  citation marker and twice in the chunk body. It belongs to the embedder, not
  to the generator, and is now stripped in `render_context`.
- **`grade_answer` judged tool output against the documents.** A calculator
  result has no support in the corpus by construction, so "4500 * 0.18 = 810"
  scored zero groundedness and a correct answer was regenerated and then
  refused.
- **Eight identical degradation-shaped decisions per response** in an earlier
  draft of the tool node, and a citation list that named the same section five
  times: both deduplicated.
- **A smoke test asserted the wrong RRF winner.** With k = 60 the reciprocal
  rank curve is nearly flat over the first few ranks, and the original
  comparison differed in the fifth decimal place. Rewritten around a margin
  that is actually a margin, with the arithmetic in the docstring.

[0.1.0]: https://github.com/example/lcagent/releases/tag/v0.1.0
