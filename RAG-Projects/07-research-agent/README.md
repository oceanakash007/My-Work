# researchagent

An autonomous research agent that plans an investigation, **reads full sources**
across three kinds of provider, works out where those sources agree, disagree
and say nothing, and writes a report in which **every sentence resolves to a
source it actually read**.

It is built around one claim: a research agent's output is only worth as much as
its citations, and citations are only worth anything if something checks them.
So the report here is not written by a model and then spot-checked — it is
assembled from claim groups that already carry their sources, and a quality gate
refuses to publish it if any citation dangles, any quote is not verbatim in its
source, or any substantive sentence carries no citation at all.

```
question → plan → [ search → read → extract claims → reconcile → critic ]* → report → gate
                    └──────────── per sub-question, bounded ────────────┘
```

---

## Quickstart

No API key, no network, no budget. The repository ships with a committed
research library of 18 sources, so the whole pipeline — including the
evaluation — runs offline.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ra research "How should a team evaluate a production RAG system, and what does it cost?" --env test
```

That prints a full report and ends with the gate:

```
PASSED quality gate — citation integrity 1.000, claim grounding 1.000,
0 uncited sentence(s); 12 sources, 34 claims, 2 disagreement(s); stopped: complete
```

A committed example of the output is at
[`docs/examples/sample_report.md`](docs/examples/sample_report.md), and CI
regenerates it and diffs it, so it cannot drift from what the code produces.

Other things worth running first:

```bash
ra demo --env test        # the checkpoint, the research, the disagreement, the gate
ra eval --env test        # the golden set: 32 examples, offline, ~2 seconds
ra sources --env test     # which connectors are configured and what they can see
ra plan "..." --env test  # decompose a question without researching it
ra fetch https://...      # the reading stage alone: readability extraction or PDF text
ra serve --env dev        # the HTTP API on :8000
```

---

## A worked example

```bash
ra research "What retrieval recall target should a production RAG system use?" --env test
```

**1. It plans.** The question mentions a target, so the plan gains a thresholds
facet; each sub-question carries a *source mix floor* — a minimum per source
kind, because a question about production practice answered entirely from papers
is badly covered however many citations it has.

```
SQ1  What do studies and reports find about retrieval recall target production rag system?
     (needs {'academic': 2, 'web': 1})
SQ2  What targets, thresholds or quantitative recommendations are given for …?
     (needs {'academic': 1, 'web': 1})
SQ3  How do teams apply … in production, and what have they learned?
     (needs {'web': 2})
```

**2. It reads.** Each sub-question searches the connectors it is short of,
fetches each candidate and *reads the document*, not the search-result snippet.
Against the live web that means readability extraction from HTML and text
extraction from PDFs; offline it means the committed library. A source is read
once per run, not once per sub-question.

**3. It reconciles.** Claims — not documents — are the unit. Claims about the
same proposition are grouped, and each group gets an explicit stance:

- **agreement** — several *independent sources* say it;
- **disagreement** — the group contains an incompatible pair;
- **single source** — reported, and marked as such, because "one blog post said
  this" and "four studies found this" must not render identically.

On this question the corpus contains a genuine conflict, and the report says so
rather than averaging it away:

> **production retrieval target chain** — disagreement, 3 source(s) [S1, S7, S8]
>
> Conflict: S8 vs S7: 0.70 against 0.90 for the same measure (production
> retrieval target); S8 vs S1: "rather than at 0.90 recall" against a source
> recommending exactly that

**4. It reports what nobody answered.** Coverage gaps and unresolved
disagreements become open questions. A report that only says what it found
cannot be acted on: the reader has no way to tell "the literature is silent on
cost" from "the agent did not look".

**5. It checks itself.** Citation integrity, claim grounding, uncited sentences
and bibliography hygiene. A report that fails is returned with its failure
attached and `ra research` exits non-zero.

---

## What makes this different from a search-results summariser

| | a summariser | this |
|---|---|---|
| What it reads | search-result snippets | the full document, after readability/PDF extraction |
| Unit of knowledge | the document | the **claim**, which carries its own source |
| When sources conflict | one fluent voice | an explicit disagreement, both sides cited |
| A single source | reads like a consensus | marked uncorroborated |
| Citations | written by the model | assembled from the claim group; the model never writes one |
| When to stop | when the context is full | five independent budgets, and the reason is reported |
| What it does not know | invisible | open questions, gaps and limitations sections |

---

## Going live

Everything above runs offline. Two config keys switch the source connectors to
real providers:

```bash
export RA_SEARCH__WEB_PROVIDER=tavily     RA_TAVILY_API_KEY=...
export RA_SEARCH__ACADEMIC_PROVIDER=arxiv  # fetches the PDF, not the abstract
ra research "..." --env dev
```

Two more switch the planner, the claim extractor and the critic from
deterministic heuristics to a model:

```bash
export RA_LLM__PROVIDER=openai RA_OPENAI_API_KEY=... RA_CLAIMS__PROVIDER=llm RA_CRITIC__PROVIDER=llm
```

The LLM claim extractor is held to the same standard as everything else: any
claim whose quote is not a verbatim substring of the document is dropped,
counted and logged, and if that leaves nothing the heuristic extractor runs
instead. A degraded model produces *fewer* claims, never invented ones.

## The human checkpoint

A research run is expensive and the moment to catch "you are researching the
wrong question" is before the budget is spent, not after. In `prod`,
`plan.require_approval` is on: `POST /research` refuses with `409` and hands
back the plan to approve.

```bash
ra plan "..." --env prod --out plan.json     # read it, edit it
ra approve plan.json --approver you@example.org --env prod
```

The approval records *who*, and any later edit to the plan clears it — a
signature that survives an edit is not a signature.

## Configuration

Layered, lowest priority first: `configs/base.yaml` → `configs/<env>.yaml` →
environment variables (`RA_` prefix, `__` for nesting) → `.env`. See
[`.env.example`](.env.example) for every secret the settings read.
`build_settings("prod")` refuses to start if any development default survives
into production, and `ra health` exits non-zero on the same conditions so it can
be used as a deploy check.

## Documentation

Three documents, deliberately never merged:

- **README.md** (this file) — what it is, how to run it, what it produces.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — how it works and why:
  the map-reduce-with-a-critic loop and its termination argument, claim
  extraction, how agreement and disagreement are detected, and the case for
  schema-validated generation over freeform prompting.
- **[docs/OPERATIONS.md](docs/OPERATIONS.md)** — running it: tuning critic
  strictness, budgets and cost, adding a source connector, auditing citation
  integrity, human-in-the-loop in a regulated workflow, and a troubleshooting
  table.

## Testing and evaluation

```bash
pytest -q                 # unit and integration
ra eval --env test        # the golden set, as a gate
ruff check . && mypy      # lint and types (strict)
```

The golden set runs the real pipeline over the committed library and asserts the
things that matter: that the seeded conflict is found with both sources
attached, that the seeded corroboration is reported as agreement, that the gaps
reach the open questions, that citations resolve, that quotes are verbatim, and
that no substantive sentence goes uncited. Every judge is itself tested against
a deliberately broken report — a judge that has never returned zero has never
been tested.

## Licence

MIT — see [LICENSE](LICENSE). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).
