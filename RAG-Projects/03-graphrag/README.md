# kgrag — GraphRAG with local and global retrieval

Retrieval-augmented generation grounded in a **knowledge graph** built from an
unstructured document corpus, with two genuinely different retrieval modes:

- **LOCAL** — entity-link the question to graph nodes, traverse *k* hops, and
  answer from the resulting subgraph. This is how you answer "who supplies
  Helion Dynamics, and who supplies *them*?" — a join across several documents
  that no single passage contains.
- **GLOBAL** — match the question against **community summaries** produced at
  build time by Leiden clustering over the entity graph, then map-reduce over
  them. This is how you answer "what risks recur across the whole corpus?" — a
  question whose answer exists in no chunk at all.

A query router picks between them, and falls back to plain dense retrieval
when the graph has nothing useful to offer, so the system degrades instead of
guessing.

**It runs with no API key.** The default configuration uses a deterministic
pattern extractor, a hashing embedder and an extractive generator. That is not
a demo mode with the interesting parts stubbed out — it builds a real graph,
runs real retrieval, and scores a real eval. What it cannot do is *synthesise*,
and the docs are specific about where that line falls.

---

## Quickstart (under 5 minutes, no keys)

```bash
git clone <this repo> && cd 03-graphrag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

kg build          # 19 documents -> 41 entities, 60 relations, 22 communities
kg stats
```

```
 documents          19
 chunks             86
 entities           41
 relations          60
 isolated entities  4
 mean degree        2.146
 density            0.05366
 largest component  37
 levels             2
 communities        22
 modularity         0.6571
 seconds            0.079
```

Then ask something:

```bash
kg query "Who supplies Helion Dynamics?"
kg query "What are the major risks discussed across all of these articles?"
```

`bash scripts/demo.sh` runs the whole tour, including both quality gates.

---

## The worked example: one question, two modes

This is the fastest way to understand what the two modes are *for*. The
question is deliberately ambiguous in scope — it could mean "show me Calder's
contracts" or "tell me where Calder sits in the industry" — and the two modes
read it the two different ways.

```bash
kg compare "How is Calder Minerals connected to the rest of the industry?"
```

### LOCAL — the entity's actual neighbourhood

```
units=37  kinds=['chunk', 'entity', 'relation']  documents=15

Atlantic Commerce Authority requested from Calder Minerals.
Calder Minerals governed by Critical Materials Act.
Calder Minerals headquartered in Tarn Valley.
Calder Minerals operates Tarn Valley Refinery.
Calder Minerals supplies Helion Dynamics.
```

Five specific, checkable edges, each traceable to the documents that assert
it. This is the graph doing what a retriever cannot: the fact that Calder is
*both* a supplier to Helion *and* under review by the regulator appears in two
different articles, and nothing states the two together.

### GLOBAL — Calder's role in the corpus

```
units=1  kinds=['community']  documents=11

1 community in the corpus bears on this question. Each is summarised below;
cross-community synthesis requires the language model, which is not configured.

**Helion Dynamics, Calder Minerals, Aurora-7** — Relationships in this
community: Calder Minerals supplies Helion Dynamics; Petra Lindqvist chief
executive of Calder Minerals; Helion Dynamics buys from Calder Minerals;
Calder Minerals operates Tarn Valley Refinery; Helion Dynamics manufactures
Aurora-7; Helion Dynamics invests in Ridgeport Gigafactory; ... This community
contains 3 organisations (Calder Minerals, Global Grid Council, Helion
Dynamics); 2 facilities (Ridgeport Gigafactory, Tarn Valley Refinery); ...
```

Same question, same corpus, **different shape of answer**: local returns
Calder's own edges, global returns the cluster Calder belongs to and what that
cluster is about. Neither is a worse version of the other.

Note what the global answer says about itself. Without a language model the
*map* step runs (the right communities are selected) but the *reduce* step
cannot — cross-community synthesis is the one thing an extractive generator
genuinely cannot fake, so it says so rather than producing something that
reads like synthesis. Configure a model and the same query returns one
synthesised answer drawing on all the contributing communities.

### The two-hop case

The clearest demonstration that the graph earns its keep:

```bash
kg query "Which chip company does Orinoco AI ultimately depend on?" --mode local
```

**No document in the corpus states this.** One article says Orinoco AI trains
on Sable Compute's cluster; a different article says Sable Compute buys its
accelerators from Anvil Silicon. The join exists only in the graph. Chunk
retrieval cannot find it at any *k*, because there is no chunk to find.

---

## How it works

```
documents
   │  chunk (sentence-aligned; a split sentence is a LOST relation)
   ▼
chunks ──► extract ──► mentions + triples
   │        (pattern | LLM with pydantic-validated structured output)
   ▼
entity resolution  ──► canonical entities
   │   blocking → strong rules → fuzzy → embedding → LLM judge
   ▼
graph (entities + weighted, provenance-carrying relations)
   │
   ├─► Leiden ──► hierarchical communities ──► summaries   [global search]
   │
   └─► k-hop traversal                                     [local search]
```

At query time:

```
question
   │
   ├─► entity linking ─────────────┐
   ▼                               ▼
query classifier (heuristic, LLM only when unsure)
   │
   ├── LOCAL ──► k-hop subgraph ──► confidence check ──┐
   ├── GLOBAL ─► community select ──► map/reduce ──────┤
   └────────────────────────────────────────────────►  ├─► generate
                                        fall back ──► vector retrieval
```

`docs/ARCHITECTURE.md` explains why each stage works the way it does.
`docs/OPERATIONS.md` is the runbook.

---

## The sample corpus

19 synthetic news articles (CC0) about a fictional industrial beat: battery
cells, the vehicles built from them, the materials underneath, a datacentre
operator, two biotechs, and a regulator. Roughly 4,300 words.

Three things about it are deliberate:

**It was written around four thematic blocks with sparse cross-links**, so
there is a *ground truth* community structure to test against — see
`data/labels/community_truth.yaml`. Testing community detection against
modularity alone only proves the optimiser works.

**It contains no survey article.** A corpus with a "year in review" piece makes
global search look unnecessary, because one chunk answers the corpus-wide
question. Every theme here has to be assembled from separate documents.

**The joins are never stated.** No article says Northwind depends on Calder. It
follows from two contracts in two articles, which is exactly what the graph is
for.

---

## Configuration

Layered: `configs/base.yaml`, then `configs/<env>.yaml`, then `RAG_`-prefixed
environment variables (`__` for nesting). Copy `.env.example` to `.env`.

To use real models — one setting switches extraction, summarisation,
classification, the merge judge and generation together:

```bash
export RAG_LLM__PROVIDER=openai
export RAG_LLM__MODEL=gpt-4o-mini
export RAG_OPENAI_API_KEY=sk-...
export RAG_EMBEDDING_PROVIDER=openai
export RAG_EMBEDDING_DIM=1536
kg build   # rebuild: the index refuses to serve vectors from a different model
```

Production refuses to start with a development secret **or a weak one** — an
HS256 key under 32 bytes is recovered offline from a single captured token, so
it is a startup failure rather than a warning:

```bash
export RAG_JWT_SECRET=$(python -c "import secrets;print(secrets.token_urlsafe(48))")
```

---

## Operating it

```bash
kg build                                  # build and persist
kg query "..." --mode local|global|auto   # ask
kg compare "..."                          # the same question in both modes
kg ingest new-doc.md                       # incremental; no rebuild
kg recompute                               # recompute communities + summaries
kg entity "Calder Minerals"                # provenance, aliases, neighbours
kg communities --level 1                   # community summaries
kg merges                                  # every merge decision, with reasons
kg eval                                    # answer quality + routing + abstention
kg eval-resolution                         # entity-resolution precision/recall
kg stats                                   # graph health
kg serve                                   # HTTP API on :8000
```

HTTP: `POST /query`, `GET /entity/{name}`, `GET /communities`, `GET /health`,
`GET /metrics`.

### Incremental ingestion

Adding a document does not rebuild the graph. Extraction runs only on the new
chunks, and new mentions are resolved **against the existing entities**, so
entity ids stay stable — which matters more than speed: an incremental path
that renumbers entities breaks every stored citation and looks like the entity
was deleted.

Community detection is **not** incremental, and no amount of engineering makes
it so: one new edge between two previously distant regions can legitimately
merge two communities. So the system measures *staleness* — the fraction of
entities the current summaries do not know about — and tells you:

```
1 ingested, 0 unchanged; +3 entities (41 matched existing), +3 relations;
communities unchanged (staleness 0.000 -> 0.068)
community summaries are 6.8% stale; global search will not know about the
newest entities until `kg recompute` runs
```

Local search sees new documents immediately. Global search waits for a
recompute. The system says which, rather than hiding it.

---

## Quality gates

Two, both wired into CI, both failing the build.

**Entity resolution**, measured on 57 hand-labelled pairs (`data/labels/`),
reported overall *and* on the hard slice — because the overall number on a
realistic label set is dominated by easy pairs:

```
slice         precision   recall      f1    tp   fp   fn   tn
-------------------------------------------------------------
overall           1.000    0.923   0.960    24    0    2   31
easy              1.000    1.000   1.000     9    0    0    8
hard              1.000    0.882   0.938    15    0    2   23
```

The two misses are deliberate abstentions: with two Tanakas and two Lindqvists
in the label set, a bare surname is genuinely unresolvable, and refusing beats
guessing — a wrong merge of two people is silent and unrecoverable, while two
unmerged nodes are visible in the graph.

**Answer quality, routing and abstention**, on 42 golden examples:

```
Golden set: 42 examples

  faithfulness        1.000   (vector baseline 1.000)
  answer_relevancy    0.638
  context_precision   0.419   (vector baseline 0.557; 30 labelled examples)
  context_recall      0.974   (vector baseline 0.947)
  mode_accuracy       1.000
  abstention          1.000  (must be 1.000)
  fallback_rate       0.048
```

Read `context_precision` honestly: it is **lower than the vector baseline**,
and that is the trade, not a defect. A two-hop subgraph deliberately retrieves
the target's neighbourhood, and document-level precision counts every
neighbour as a miss. Setting `hops=1` lifts precision to 0.64 — and makes the
multi-hop questions unanswerable. The threshold is set where it is so the
metric cannot reward removing the traversal.

`abstention` has no tolerance band. Answering a question the corpus cannot
answer is a category error, not a quality shortfall.

---

## Tests

```bash
pytest              # 203 tests, ~4 seconds
ruff check src tests && ruff format --check src tests
mypy                # strict, 59 source files
```

Several tests exist to test the *tests*:

- `test_the_connectivity_check_itself_detects_a_disconnected_community` —
  because the Leiden guarantee rests entirely on that one function.
- `test_the_conformance_suite_has_teeth` — a backend that stores nothing must
  fail **every** conformance check. When first written, four of nine passed
  vacuously.
- `test_the_label_set_contains_enough_hard_pairs` — an easy label set makes any
  resolver look good.
- `test_the_golden_set_is_large_and_mixed` — a set of easy lookups proves
  nothing.

---

## Docker

```bash
docker compose --profile tools run --rm builder   # build the graph
docker compose up api                              # serve it
docker compose up -d neo4j                         # the graph database
```

The API deliberately does **not** build on startup: a service that rebuilds on
boot takes minutes to become ready and does it again on every restart.

---

## Known limitations

Stated plainly, because a system whose limits are hidden is worse than one
with fewer features.

**The Neo4j backend has not been run against a live server.** The adapter is
written, type-checks, and its conformance suite exists and is wired into CI —
but the environment this was built in has no container runtime, so those tests
have never gone green here. The memory backend passes the same suite. Treat
Neo4j as unverified until you have run `pytest tests/integration/test_neo4j.py`
against your own instance, and expect a first run to find something.

**The Docker image build is unverified** for the same reason. The Dockerfile
and compose file are written and the CI job that builds and smoke-tests the
image is wired up; neither has executed here. The equivalent flow (install →
build → query → eval) is verified locally.

**The offline extractor is a baseline, not a general IE system.** It handles
news-style English: declarative sentences, appositives, and a closed set of
business relations. It does not do nested clauses, negation ("does not require
X to buy from Y" is skipped, not inverted), coreference beyond two narrow
rules, or any other language. On this corpus it extracts 60 relations across
41 entities with high precision; on your corpus, measure before trusting.

**The hashing embedder has no semantics.** "car" and "automobile" are
orthogonal. This matters less for a graph than for vector RAG — entity linking
matches *names* and community matching reuses corpus vocabulary, both lexical
tasks — but it is a real ceiling. Configure a real embedding model for
production.

**The extractive generator cannot synthesise.** It selects sentences from the
retrieved context, so it is faithful by construction and it cannot combine two
facts into a third. The eval reports its scores as what they are: a floor
showing what retrieval alone achieves.

**Global search needs a model to reduce.** Community selection and the map step
work offline; the reduce step is the part that requires one.

**The semantic cache and rate limiter are per-process.** Behind more than one
replica, both are per-replica. Sharing them needs Redis, which is not here.

---

## Licence

MIT. See `LICENSE`, `CONTRIBUTING.md`, `CHANGELOG.md`.

The corpus in `data/corpus/` is synthetic and CC0. Every company, person and
product in it is invented; any resemblance to a real organisation is
coincidental.
