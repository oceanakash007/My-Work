# docrag — multi-document RAG at scale

A retrieval system for corpora where the documents *look alike*: five hundred
vendor contracts on one template, a shelf of policies that all cite the same
regulation, quarterly reports that differ by four numbers. The problems that
matter there are not the problems of single-document RAG.

Ask a template corpus "what does the contract say about liability?" and a plain
vector search returns fifty copies of the same disclaimer — every one relevant,
every one identical, and the contract with the *unusual* liability clause sits
at rank four hundred where nobody sees it. Ask it "compare the termination
clauses across all our contracts" and you get the three contracts whose
termination clauses happen to embed closest to the word "termination",
presented confidently, with nothing to tell you the other nine were never read.

This repository is a working answer to both, plus the operational machinery a
corpus that grows needs: incremental ingestion that is safe to re-run,
deletion you can prove happened, and re-embedding without downtime.

Everything below runs offline with no API key. The embedder, the reranker and
the generator all have deterministic local implementations, so the quickstart,
the tests and the CI quality gate produce the same output on every machine.

## What it does

**Parent–child retrieval.** Small passages (~200 tokens) are embedded and
matched; whole sections (~1500 tokens) are what the generator reads. A query
about one clause lands on the chunk containing it rather than on a section
whose embedding is a blur of ten clauses — and the generator still sees the
clause in context, with its defined terms and its exceptions.

**Near-duplicate awareness.** At ingest time every passage is fingerprinted
(MinHash over 5-word shingles, indexed with LSH) and near-copies are flagged
with a `duplicate_of` pointer. They are *flagged, never discarded*: an unscoped
search collapses each family to one member so the unusual clause surfaces, and
a search scoped to one document still finds that document's own copy. Numbers
veto a duplicate outright — "36 months" and "24 months" in otherwise identical
text are two different contracts, whatever the similarity score says.

**Metadata filtering inside the search.** Document type, department,
counterparty, author, year range and tags are indexed payload fields, applied
as Qdrant pre-filters. A post-filter over the top-10 that keeps two matching
results has silently thrown away recall; a pre-filter returns ten matching
results.

**A diversity constraint.** At most *k* passages per document reach the
generator, applied before reranking, so a question about a population cannot be
answered entirely from whichever document happened to rank highest.

**Query decomposition.** "Compare X across all vendor contracts" becomes one
scoped retrieval per contract, run in parallel, then synthesised. This is
exact and deterministic — it does not depend on a model deciding to fan out —
and the answer says how many documents it covered and whether the fan-out was
capped.

**Per-claim citations.** Every sentence of every answer carries the
`[doc_id § heading]` locators it rests on. A claim that cannot be traced to a
retrieved section does not go in the answer, and a locator naming a section
that was never retrieved is dropped before the answer is returned.

**Zero-downtime re-embedding.** Queries go to a collection *alias*, never to a
collection by name. Changing embedding model or dimension builds a new
collection alongside the live one, dual-writes ingests to both, backfills,
verifies, and swaps the alias atomically. The old collection is retained for
rollback until you retire it explicitly.

## Quickstart

```bash
pip install -e ".[dev]"
dr ingest                 # 13 documents, ~0.4s, no network
dr query "What is the cure period for material breach in the Fathom Legal agreement?"
```

```
No cure period applies. [vendor-fathom § 4. Termination] Customer may terminate
this Agreement for convenience, without cause and without liability, on 30
days' written notice to Fathom Legal. [vendor-fathom § 4. Termination]

strategy=none sub_questions=0 cited=['vendor-fathom'] abstained=False
degraded=False latency=10.6ms
retrieval: candidates=16 after_collapse=16 after_diversity=10 reranked=10
duplicates_suppressed=0 cap_hits=0
```

Fathom is the one contract in the bundled corpus with no cure period. Every
other contract has one, their clauses are near-identical, and the naive answer
is to quote Cinder's "10 days" under Fathom's name. It doesn't, because a
question that names a document is answered from that document.

`scripts/demo.sh` runs the whole tour — filters, comparisons, refusals,
duplicate families, delete-and-confirm, and the quality gate — in about ten
seconds.

### A cross-document comparison

```bash
dr query "Compare the termination-for-convenience notice periods across all vendor contracts"
```

```
9 of 9 documents address this question. Per-document findings follow, strongest
match first; cross-document synthesis needs a language model (none configured).
- **Master Services Agreement — Fathom Legal** — Customer may terminate this
  Agreement for convenience, without cause and without liability, on 30 days'
  written notice to Fathom Legal. [vendor-fathom § 4. Termination]
- **Master Services Agreement — Acme Logistics** — Customer may terminate this
  Agreement for convenience, without cause and without liability, on 90 days'
  written notice to Acme Logistics. [vendor-acme § 4. Termination]
- **Master Services Agreement — Borealis Cloud** — ... on 60 days' written
  notice to Borealis Cloud. [vendor-borealis § 4. Termination]
- **Master Services Agreement — Granite Facilities** — ... on 120 days'
  written notice to Granite Facilities. [vendor-granite § 4. Termination]
- **Master Services Agreement — Dovetail Staffing** — ... on 45 days' written
  notice to Dovetail Staffing. [vendor-dovetail § 4. Termination]
- **Master Services Agreement — Iris Design** — ... on 14 days' written notice
  to Iris Design. [vendor-iris § 4. Termination]
- **Master Services Agreement — Ember Analytics** — Neither party may terminate
  this Agreement for convenience during the Initial Term.
  [vendor-ember § 4. Termination]
- **Master Services Agreement — Cinder Security** — Neither party may terminate
  this Agreement for convenience during the Initial Term.
  [vendor-cinder § 4. Termination]
- **Master Services Agreement — Harbor Payments** — Neither party may terminate
  this Agreement for convenience during the Initial Term.
  [vendor-harbor § 4. Termination]

strategy=per_document sub_questions=9 cited=[all nine] latency=55ms
retrieval: candidates=138 after_collapse=138 after_diversity=90 reranked=90
```

Nine sub-questions, nine scoped retrievals, nine citations to nine different
documents, and six distinct notice periods that no single document contains.
The three contracts that grant no convenience right are quoted saying so rather
than quietly omitted — and rather than being answered with their renewal
notice, which is what the ranker did before a phrase-proximity signal was added
(see `generation/generate.py`, and the test that pins it).

With `RAG_LLM__PROVIDER=openai` (or `anthropic`) the same nine sub-answers are
passed to a model that writes the comparison as prose, keeping every locator.
Without one, the system says plainly that it is listing rather than
synthesising. It does not pretend the list is an analysis.

### Scoping by metadata

The same question means different things under different filters, and the
answers differ accordingly:

```bash
dr query "What is the termination notice period?" --counterparty "Iris Design"
```

```
Customer may terminate this Agreement for convenience, without cause and
without liability, on 14 days' written notice to Iris Design.
[vendor-iris § 4. Termination] Either party may terminate this Agreement for
cause if the other party materially breaches it and fails to cure the breach
within 7 days after written notice describing the breach.
[vendor-iris § 4. Termination]
```

The same question against `--counterparty "Granite Facilities"` returns that
contract's 120-day convenience notice and 45-day cure period instead — and,
first, its 30-day *non-renewal* notice, which is the lexical ranker leading
with a related-but-different clause. See the limits at the end.

### Refusing

```bash
dr query "What is the notice period in the Juniper Networks agreement?"
# → I don't know based on the retrieved documents; none of them mentions Juniper Networks.

dr query "What insurance coverage must Acme Logistics maintain?"
# → I don't know based on the retrieved documents; none of their sections covers
#   coverag, insuranc, maintain.

dr query "What was third-party spend in fiscal 2023?"
# → I don't know based on the retrieved documents; the best-matching section
#   does not mention 2023.
```

Three different gates: an unknown name, a topic the corpus does not cover, and
a year the evidence does not support. The third matters most — the corpus has a
confident, well-cited 2025 figure sitting right there, and reporting it for a
2023 question is the most plausible-looking wrong answer the system could give.

## What is measured

`dr eval` runs 40 hand-written golden examples — 16 single-document,
8 comparative, 6 enumeration, 6 filtered, 4 that must be refused — and gates
the build on both absolute thresholds and no regression against a committed
baseline.

```
  faithfulness          1.000   (vector baseline 1.000)
  answer_relevancy      0.706
  context_precision     0.890   (36 labelled)
  context_recall        1.000   (vector baseline 0.909)
  citation_coverage     1.000
  citation_precision    1.000   (21 single-document examples)
  cross_document_rate   0.909   (vector baseline 0.182; 11 examples)
  abstention            1.000   (must be 1.000)
  dedup effect          8.00 distinct passages in top-k with collapse
                        vs 7.21 without (19 unscoped questions)
```

The number that justifies the whole design is **cross-document rate: 0.909
against a vector baseline of 0.182**. The baseline is the same corpus, the same
embedder and the same questions answered by plain dense top-k — no duplicate
collapse, no diversity cap, no reranking, no decomposition. Two of eleven
multi-document questions are answered from the right documents that way; ten of
eleven are answered this way. Without that comparison the other numbers would
show only that the system works, not that any of its machinery contributes.

Three caveats stated rather than buried:

- **`answer_relevancy` 0.706 penalises being right concisely.** It measures how
  much of the question's vocabulary appears in the answer, so "No cure period
  applies." scores 0.29 for being exactly correct in four words. It is gated at
  0.50 and treated as a coverage proxy; faithfulness and the citation metrics
  are what is gated tightly.
- **One of the eleven cross-document examples fails** (C07, a question naming
  two different reports). Both reports are retrieved; the second one's best
  sentence sits at 0.749 of the top sentence's score against a 0.75 band for
  per-document representation. Any band has a boundary and something sits next
  to it. Moving it to pass this example would be tuning to the metric, so it is
  documented instead.
- **`faithfulness` 1.000 is what an extractive generator should score**, since
  every claim is a sentence lifted verbatim from a cited section. It is a real
  check on the model-backed path and close to a tautology on the offline one.

## Scale

`dr synth --chunks 50000` writes a 3,200-document corpus with byte-identical
boilerplate across every contract and distinct material terms in each, then
`dr ingest` loads it. Measured on this machine, 52,588 child chunks:

| | embedded (in-process) | Qdrant server |
|---|---|---|
| ingest | 126s | 94s |
| single-document query, p50 | 569 ms | 22 ms |
| single-document query, p99 | 966 ms | 35 ms |
| cross-document query, p50 | 7,362 ms | 85 ms |
| 8 concurrent, p99 | 30,856 ms | 790 ms |
| 8 concurrent, throughput | 0.5 qps | 30 qps |

Embedded Qdrant is a single Python process doing exact brute-force search; at
52k points it is twenty-five times slower and does not improve with
concurrency. That is not a criticism of it — it is the right choice for
development and tests, and the honest number for production planning is the
server column. `docs/OPERATIONS.md` has the full table, the concurrency curve
and what each row is measuring.

## Layout

```
src/docrag/
  models.py         parent/child chunks, filters, answers — the data contracts
  settings.py       YAML × env layered config; YAML is the lowest-priority source
  ingest/           chunker, MinHash/LSH dedup, idempotent pipeline, loader
  store/            Qdrant adapter (embedded or server), alias migration
  retrieval/        search pipeline, rerankers, query decomposition
  generation/       extractive and model-backed generators, per-claim citations
  eval/             lexical RAGAS-style judges, harness, 40 golden examples
  corpus/           synthetic corpus generator
  bench/            in-process load test
  api/              FastAPI app, JWT auth, rate limiting
  cli.py            the `dr` command
```

`docs/ARCHITECTURE.md` explains why each of those is shaped the way it is, with
the measurements behind the constants. `docs/OPERATIONS.md` is the runbook:
migration, tuning, deletion, the troubleshooting table, and the load-test
results.

## Honest limits

- The offline generator is **extractive**. It selects and cites sentences; it
  does not write prose, and for a decomposed question it produces a structured
  per-document list and says so. Synthesis needs a model.
- The offline ranker is **lexical**, so a question whose words appear in two
  related clauses may lead with the wrong one. "What is the termination notice
  period?" against a contract that auto-renews leads with its *non-renewal*
  notice (30 days) rather than its termination-for-convenience notice (120
  days): both cover two of the question's three content terms, and "period" is
  rarer in that contract than "termination". Every sentence is cited to its own
  section, so nothing is hidden and the right clause is in the answer — but it
  is second. Ordering related clauses by which one the question *means* is a
  semantic judgement, and the model-backed path is where it belongs.
- Being lexical, the ranker also cannot see polarity: "Neither party
  may terminate for convenience" covers a question's terms exactly as well as
  "Customer may terminate for convenience on 45 days' notice". Both are quoted
  with their clause, so a reader can tell; the *ordering* cannot. A test pins
  this so it is not mistaken for a bug later.
- **Dedup has a measured false positive** on this corpus: two contracts whose
  Services clauses differ only in a three-word description of the service score
  0.85 and one is flagged as a duplicate of the other. Numbers are checked
  exactly; a short material phrase is not. The mitigation is downstream —
  enumeration questions fan out per document, and document-scoped search never
  filters duplicates — and the threshold sweep behind the 0.80 default is in
  `ingest/dedup.py`.
- **Stale duplicate pointers.** Deleting a document whose passages were
  canonical leaves its duplicates pointing at a chunk that no longer exists.
  Re-election is deferred to the next rebuild rather than rewriting hundreds of
  payloads under live traffic. `dr dedup-report` detects the condition and
  exits non-zero.
- The **rate limiter is per-process**, so three replicas allow three times the
  configured rate. Moving it behind Redis is a constructor change;
  `docs/OPERATIONS.md` says so.
- The Neo4j-style "several processes sharing one index" story is handled by
  running Qdrant as a server. Embedded mode is single-process by construction.

## Licence

MIT. See `LICENSE`.
