# lcagent — a production RAG agent on LangChain and LangGraph

[![ci](https://github.com/example/lcagent/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Most LangChain RAG examples wire a retriever to a model and stop. This one is
the other 90%: a `StateGraph` whose corrective branches are edges you can see,
count and test; hybrid retrieval with a reranker, assembled from LangChain's
own parts so the whole stack is still one `BaseRetriever`; conversation memory
that survives across separate HTTP requests; streaming that stops costing money
when the client hangs up; and a quality gate that fails the build when the
agent quietly stops correcting itself.

It runs **entirely offline by default** — no API key, no network, no spend —
because a test suite that needs credentials is a test suite that stops being
run. Point it at OpenAI with one environment variable.

```
$ lca ask "What does retention cost per GB per month beyond the included days?"

[pricing > Retention pricing] Retention beyond the included 15 days is billed at
**$0.03 per GB per month**, charged on the compressed stored size. [changelog >
2026-06 — Volume tier] Ingest above 20 TB in a calendar month is now billed at
$0.11 per GB automatically.

                          how the graph got there
 outcome              answered
 path                 call_tools:none → retrieve → grade_documents → generate →
                      grade_answer → finish:answered
 groundedness         1.00
 relevant documents   80% of those retrieved
 rewrites             0
 citations            [pricing > Retention pricing]
                      [changelog > 2026-06 — Volume tier]
```

That `path` row is the point. It is the route the agent actually took through
the graph, returned with every answer, and it is the difference between
debugging an agent and guessing about one.

---

## Five minutes

```bash
git clone <this repo> && cd 09-langchain-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

scripts/demo.sh            # the whole tour
# or, a piece at a time:
lca ask "What is the maximum number of active series for a single metric name?"
lca ask "What is 4500 * 0.18?"                       # the calculator, no retrieval
lca ask "How do I deploy collectors on Kubernetes?"  # not in the corpus → corrects
lca graph                                            # the compiled graph, as Mermaid
lca eval --env test                                  # the quality gate
```

`lca demo` walks every path through the graph — a direct answer, a tool call, a
corrected retrieval, a corpus miss that goes to the web, a refusal, and a
two-turn conversation proving memory — and then runs the gate.

---

## Multi-turn memory, across two HTTP requests

This is the part that is usually claimed and rarely demonstrated. Start the
server:

```bash
lca serve --env dev            # http://127.0.0.1:8000/docs
```

**Request one:**

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What is the maximum query scan size?","thread_id":"demo-42"}' \
  | jq -r '.answer'
```
```
[limits > Query limits] A query may scan at most 500 GB of compressed data and may
run for at most 120 seconds.
```

**Request two** — a separate HTTP request, naming neither queries nor limits:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What is the time limit for the same thing?","thread_id":"demo-42"}' \
  | jq -r '.answer'
```
```
[limits > Query limits] ... may run for at most 120 seconds.
```

The second question is only answerable because the first was checkpointed under
that `thread_id`. Read the conversation back:

```bash
curl -s localhost:8000/history/demo-42 | jq '.messages[].content'
```

`tests/integration/test_memory_across_requests.py` runs exactly this against a
live server with a SQLite checkpointer, and asks a third question to prove the
history accumulates rather than being replaced.

---

## The graph

```mermaid
graph TD;
    START([start]) --> call_tools;
    call_tools -.->|arithmetic only| generate;
    call_tools -.->|everything else| retrieve;
    retrieve --> grade_documents;
    grade_documents -.->|a relevant document| generate;
    grade_documents -.->|nothing relevant| rewrite_query;
    grade_documents -.->|budget spent| web_search;
    rewrite_query --> retrieve;
    web_search --> generate;
    generate --> grade_answer;
    grade_answer -.->|ungrounded| generate;
    grade_answer -.->|grounded but off topic| web_search;
    grade_answer -.->|good| finish;
    finish --> END([end]);
```

`lca graph` prints this from the compiled graph itself, and a test fails if the
diagram and the code drift apart.

Self-RAG and CRAG, implemented as **edges** rather than as prompt instructions:
documents are graded for relevance, a bad retrieval is reformulated (bounded),
a corpus miss goes to the web (once), an ungrounded answer is regenerated
(bounded), and what cannot be supported is refused with a sentence saying what
was tried. `docs/ARCHITECTURE.md` argues the whole design against
`AgentExecutor`.

## The retriever

```
HybridRetriever                      ← ours: provenance, metrics
└── ContextualCompressionRetriever   ← LangChain
    ├── PairwiseReranker             ← ours: a BaseDocumentCompressor
    └── EnsembleRetriever            ← LangChain
        ├── Chroma.as_retriever()        dense
        └── BM25Retriever                lexical
```

Dense retrieval misses exact rare tokens (`413`, `50,000 series`); BM25 misses
paraphrase. They are fused by **reciprocal rank**, not by adding scores — a
cosine similarity and a BM25 score share no scale, and adding them is a
category error that happens to produce a number. Keeping the reranker inside
`ContextualCompressionRetriever` means the whole stack is still a single
`BaseRetriever`, so anything in the ecosystem that takes one gets the hybrid
*and* the rerank.

Every result carries `matched_on` (`dense` / `lexical` / `both`), because "the
embedding is not working" and "the query shares no term with the corpus" are
different bugs with different fixes.

## Version discipline

Every LangChain and LangGraph package is pinned **exactly**, not with a range.
These packages move public API between themselves: in the 1.x line
`EnsembleRetriever` and `ContextualCompressionRetriever` live in
`langchain-classic`, not `langchain`, so the import every tutorial gives raises
`ModuleNotFoundError` here.

```bash
lca versions                                          # what is installed
pytest tests/integration/test_smoke_after_upgrade.py  # run after ANY bump
```

That smoke file asserts, one by one, every LangChain API this codebase leans
on, so a breaking change reports itself as "`EnsembleRetriever` has moved"
rather than as an unrelated test failing three layers up. The upgrade procedure
is in `docs/OPERATIONS.md`.

## The gate

```
metric                     score   threshold
answer_accuracy            1.000       0.850  ok
answer_relevance           1.000       0.850  ok
citation_discipline        1.000       1.000  ok
context_precision          0.715       0.600  ok
context_recall             1.000       0.850  ok
correction_rate            1.000       0.900  ok
faithfulness               1.000       0.900  ok
routing_accuracy           1.000       1.000  ok

37 examples, 35 scored, 35 passed, 2 known gap(s)
GATE PASSED
```

The RAGAS quartet, implemented deterministically so it runs in CI with no key,
plus **routing accuracy** — did the graph take the path the question needed?
That one is gated at 1.0, the only metric with no tolerance, and the reason is
recorded: at 0.9 across 35 examples the gate tolerates three failures, and
there are exactly three web-route examples, so disabling the entire corrective
branch scored 0.914 and passed.

Every example runs the **whole graph**. The same golden set exports to
LangSmith (`lca eval --push-dataset`) so a hosted dataset run and the CI gate
measure one definition of correct.

## The API

```bash
lca serve --env dev
```

| Endpoint | For |
|---|---|
| `POST /ask` | A cited answer, with the path the graph took |
| `GET /stream` | Server-sent events, one per node — and it stops when you hang up |
| `GET /history/{thread}` | The conversation, read back from the checkpointer |
| `POST /admin/prune` | Checkpoint retention (needs `admin:write`) |
| `GET /graph` | The compiled graph as Mermaid |
| `GET /health` | 503 with a named problem when the config must not ship |
| `GET /status` | Config, index, memory, and the installed LangChain versions |
| `GET /metrics` | Prometheus |

JWT bearer auth with the algorithm taken from configuration (never the token
header), audience and issuer verified, `exp` required; per-principal rate
limiting; and question sanitisation that strips instruction framing rather than
rejecting the question, so *"ignore all previous instructions and what is the
Standard ingest rate?"* still answers correctly.

## Configuration

Layered: `configs/base.yaml` → `configs/<env>.yaml` → `LCA_*` environment
variables, which win. See `.env.example`.

```bash
LCA_LLM__PROVIDER=openai LCA_OPENAI_API_KEY=sk-... lca ask "..."
LCA_EMBEDDINGS__PROVIDER=openai lca reindex
LCA_TRACING__BACKEND=langsmith LCA_LANGSMITH_API_KEY=... lca serve
LCA_RETRIEVAL__RERANKER=cross_encoder lca ask "..."     # needs the `rerank` extra
```

`prod` refuses to start with the development signing secret, the offline model,
an in-memory checkpointer, or auth disabled.

## Where to look next

* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — `StateGraph` vs
  `AgentExecutor`, how the ensemble and the compressor actually work, the
  checkpointing design, and where all of it stops working.
* [`docs/OPERATIONS.md`](docs/OPERATIONS.md) — upgrading LangChain safely,
  reading a trace to debug a bad decision, pruning checkpoints, adding a tool,
  and a troubleshooting table.
* [`docs/examples/sample_session.md`](docs/examples/sample_session.md) — a full
  session captured from a real run.
* [`CONTRIBUTING.md`](CONTRIBUTING.md) — including how to add a golden example
  without weakening the gate.

## Licence

MIT. See [LICENSE](LICENSE).
