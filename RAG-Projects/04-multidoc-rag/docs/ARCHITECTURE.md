# Architecture

This document explains why the system is shaped the way it is. Every constant
in it was measured; where a measurement contradicted the original design, the
measurement is recorded alongside what changed.

## The problem this shape solves

A corpus of five hundred near-identical documents breaks three assumptions that
single-document RAG rests on.

**Similarity stops meaning relevance.** Every contract's liability disclaimer
is a perfect match for a liability question. Ranking by cosine similarity
returns fifty copies of one paragraph and buries the one contract that
negotiated a different cap.

**The top-k stops being a sample of the corpus.** "Compare the termination
clauses" retrieves ten passages, and with 500 documents those ten come from
perhaps three of them. The answer is fluent, faithful to its sources, correctly
cited — and wrong about the other 497, silently.

**Provenance stops being optional.** In a single-document system the reader
knows where the answer came from. Across five hundred, "the notice period is 90
days" is useless without "which contract".

Each of the three gets a mechanism: duplicate collapse, per-document
decomposition with a diversity constraint, and per-claim locators.

## The pipeline

```mermaid
flowchart TB
    subgraph ingest["Ingestion — idempotent, incremental"]
        D[Document] --> S[Sections → parents ~1500 tok]
        S --> C[Sentence-aligned children ~200 tok<br/>heading prefixed, 30 tok overlap]
        C --> F[MinHash fingerprint<br/>5-word shingles, k=128]
        F --> L{LSH collision?}
        L -->|no| CAN[canonical → insert into index]
        L -->|yes| DIG{digit signatures equal?}
        DIG -->|no| VETO[veto: numbers are material] --> CAN
        DIG -->|yes| J{Jaccard ≥ 0.80?}
        J -->|no| CAN
        J -->|yes| DUP[flag duplicate_of → still stored]
        CAN --> E[embed in batches across documents]
        DUP --> E
        E --> Q[(Qdrant collection<br/>behind an alias)]
    end

    subgraph query["Query"]
        QQ[Question] --> SCR{injection screen}
        SCR -->|blocked| REF[refuse]
        SCR --> DEC{comparative or<br/>enumerative?}
        DEC -->|yes, population ≥ 2| FAN[one scoped sub-question<br/>per document, in parallel]
        DEC -->|no| NAM{names a document?}
        NAM -->|yes| SCOPE[scope to it: duplicates<br/>are served again]
        NAM -->|no| ONE[single retrieval]
        FAN --> R
        SCOPE --> R
        ONE --> R
        R[dense candidates: 60] --> COL[collapse duplicate families]
        COL --> PAR[one child per parent]
        PAR --> DIV[diversity cap: ≤3 per document]
        DIV --> RR[rerank top 30]
        RR --> TOPK[top 8 → group by document]
        TOPK --> GEN[generate: every claim cited]
        GEN --> SYN[synthesise across sub-answers]
    end

    Q -.pre-filtered by metadata.-> R
```

## Parent–child chunking

The size of a chunk is two conflicting requirements, and the usual resolution
— pick a number in the middle — loses both.

*Matching* wants small chunks. A 1500-token section containing one termination
clause has an embedding that is a blur of ten clauses; a query about
termination matches it no better than it matches nine other sections.

*Generating* wants large chunks. A 200-token passage torn out of a contract
loses the defined terms, the exceptions, and the sentence before it that
inverts its meaning.

So the system stores both. Children (~200 tokens, 30-token sentence overlap)
are embedded and matched. Parents (~1500 tokens, a section) are what the
generator reads. A child is never sent to the generator alone.

Two details that came out of measurement rather than design:

**The heading is prefixed to every child's text before embedding.** It costs a
few tokens and it is frequently the only thing in the passage that says what
the passage is *about*: "The notice period is thirty days" embeds very
differently under "Termination" than it does bare.

**Oversized sections split at sentence boundaries, not just paragraphs.** Legal
prose runs to single 400-token paragraphs; splitting only at blank lines left
parents above the configured maximum, which the test asserting that maximum
caught. Token estimates round down per sentence, so the packer works to 90% of
the budget and the assembled parent stays under it.

## Near-duplicate detection

### The mathematics

*Jaccard similarity* over sets of 5-word shingles: |A ∩ B| / |A ∪ B|. Two
copies of a disclaimer with one name changed share nearly every shingle; two
clauses that merely share a sentence do not.

*MinHash* (Broder, 1997) estimates it without materialising the sets. For a
random hash h, P(min h(A) = min h(B)) = J(A, B) exactly; with k independent
hashes the agreeing fraction is unbiased with standard error √(J(1−J)/k). At
k=128 and J=0.8 that is ±0.035 — tight enough that the threshold means what it
says.

*LSH* (Indyk & Motwani, 1998; the banding construction in Leskovec et al.)
makes it sub-quadratic. The 128 hashes are split into b bands of r rows; two
signatures collide if any band matches exactly, with probability
1 − (1 − Jʳ)ᵇ — an S-curve whose steep part sits near (1/b)^(1/r). `datasketch`
picks b and r to centre the curve on the configured threshold, so at 0.80 a
pair at J=0.9 collides with probability ≈0.99 and a pair at J=0.5 with ≈0.01.
Each new chunk is compared against its collisions, typically a handful, rather
than against all n. At 52,588 chunks the whole ingest — chunking, dedup,
embedding and writing — takes 94 seconds.

### Choosing 0.80

Measured over the bundled corpus (nine contracts on one template, 5-word
shingles, 128 permutations, digit veto on), flagged children by section:

| threshold | flagged | vetoed by digits | liability boilerplate (name varies) | Services clause (false positive) |
|---|---|---|---|---|
| 0.70 | 85 | 41 | 14 flagged, J = 0.70–0.88 | 7 flagged, J = 0.76–0.85 |
| 0.75 | 76 | 26 | 9 flagged, J = 0.76–0.92 | 3 flagged |
| **0.80** | **71** | **18** | **6 flagged, J = 0.875–0.93** | **1 flagged, J = 0.85** |
| 0.85 | 70 | 8 | 5 flagged | 1 flagged |
| 0.88 | 67 | 1 | 3 flagged, J = 0.91–0.93 | 0 |
| 0.90 | 67 | 0 | 3 flagged | 0 |

Every other flagged pair at 0.80 — Fees, Term, Governing Law, Termination,
Service Levels, Confidentiality, General Provisions — sits at J = 1.0:
byte-identical text repeated across contracts. Those are duplicates by any
definition.

Two bands decide the threshold. The limitation-of-liability clause differs
across contracts only in the counterparty's name and lands at 0.875–0.93: the
canonical boilerplate case, caught at 0.80 with margin and half-lost at 0.88.
The Services clause differs only in a three-word description of the service
("freight and warehousing" versus "payment processing"), and one pair lands at
0.85 — a genuine false positive that no lexical threshold separates from the
liability family, because Jaccard measures *how much text changed*, not
*whether the change mattered*.

So 0.80 keeps the boilerplate family whole and accepts one false positive,
which is handled downstream rather than by moving the threshold: enumeration
questions fan out per document, and document-scoped search never filters
duplicates.

### The digit veto

Numbers are checked exactly, after the similarity estimate. Two passages
word-for-word identical except that one says "36 months" and the other "24
months" score ≈0.89 — comfortably above any threshold that still catches
boilerplate with a name changed. But the number *is* the fact. Differing digit
signatures veto a duplicate regardless of Jaccard; names are left to the
threshold, because a name change in boilerplate is the case the module exists
for. On the bundled corpus the veto fires 18 times; on the 3,200-document
synthetic corpus, 6,433.

### What is deliberately not done

Duplicates are never discarded. A `duplicate_of` pointer is information; a
deleted chunk is a hole that a document-scoped query falls into. Canonical
choice is first-seen, which makes it order-dependent and deterministic for a
given ingest order — the alternative, re-electing on every insert, would move
pointers under running queries.

## The vector store

One adapter over `qdrant-client`, which speaks the same API to an embedded
in-process store and to a server. The embedded mode is what the tests, CI and
the quickstart use — no service to run, no fixture to tear down — and the same
conformance suite runs against a real server in CI so that what the suite
proves about one holds for the other.

Three decisions worth stating:

**Queries address an alias, never a collection.** That indirection is the whole
zero-downtime migration mechanism (below). It costs nothing and cannot be
retrofitted cheaply once clients know collection names.

**A sentinel point carries the embedder fingerprint.** Point id 0 holds the
fingerprint of the embedder that built the collection, and startup refuses to
serve a collection whose fingerprint does not match the configured embedder.
Serving 256-dimension queries against 1536-dimension vectors does not error —
it returns results ranked by noise, with a 200 and a plausible-looking answer.

**Filters are built once per search and applied inside it.** `is_duplicate` is
excluded only when the search is unscoped; a `doc_ids` filter means the caller
asked about *this* document and its own copy of the boilerplate is the right
answer, canonical or not.

## Retrieval

The order of the stages is load-bearing.

1. **Dense candidates: 60.** Over-fetching is what makes the diversity
   constraint able to find a second document at all. With top_k=8 and no
   over-fetch there is nothing to diversify over.
2. **Collapse duplicate families.** One member per family, the canonical if
   present. Measured effect on the golden set: 8.00 distinct passages in the
   top-8 with collapse versus 7.21 without. The number is small because the
   diversity cap already spreads hits across documents — collapse is what stops
   *within-document* and cross-document repeats of the same clause from
   consuming slots, and the two mechanisms overlap by design.
3. **One child per parent.** Two children of one section expand to the same
   parent text; the second buys nothing but a slot.
4. **Diversity cap: ≤3 children per document** — *before* reranking, so the
   reranker's budget is spent across documents rather than on one document's
   twelve children. The price is that which children represent a document is
   decided by dense score, not by the reranker. The cap is lifted when the
   search is scoped to a single document, where there is nothing to diversify
   across and the cap only starves the reranker: measured, a document-scoped
   sub-question lost its Services clause because it was that document's fourth
   dense hit.
5. **Rerank the top 30, take 8.**

### Reranking

Two implementations behind one protocol: a cross-encoder
(`sentence-transformers` ms-marco MiniLM, the production choice) and a
deterministic lexical reranker — IDF-weighted term coverage over the candidate
set, plus phrase and proximity bonuses — so that the offline path exercises a
real rerank stage and the cross-encoder has a latency floor to be measured
against. The docs do not call the lexical one a cross-encoder.

Both run under a timeout with a fallback to dense order, and the response is
marked `degraded` when that happens. A reranker that can take the query path
down with it is not deployable.

**The passage scored is the document title plus the child text.** Without the
title, "What is the initial term of the Acme Logistics agreement?" ranked
Acme's *termination* clause above Acme's *term* clause: the termination clause
names "Acme Logistics" twice and the term clause — like every contract's term
clause — names nobody. Across a set of templated clauses the rare terms are the
names, so a reranker seeing only clause text rewards whichever clause repeats
the party's name. With the title in front of every child, the name is satisfied
at the document level and the clause text decides.

## Query decomposition

Two strategies, and the heuristic one is not a fallback.

**Per-document fan-out.** When a question is comparative or enumerative *and* a
filter or a document-type word identifies the population, the question is
re-issued once per document with a `doc_ids` filter. Exact, deterministic, free
of model calls, and it covers the large majority of real comparative questions.
Sub-questions run in parallel — a twelve-way fan-out done serially is twelve
times the latency for no reason.

The population phrase is *removed* from each sub-question rather than replaced
with the document's title. An earlier version inserted the title, and the
title's words ("Master Services Agreement — Harbor Payments") matched every
contract's preamble better than the clause the question was about, so the
preamble was retrieved and quoted. The `doc_ids` filter already scopes the
search; the query text should be only the question.

Enumeration triggers were widened for a measured reason. "Which vendor provides
payment processing?" is an enumeration — every contract has a Services clause
and exactly one answers — and its answer is exactly the passage that dedup
flagged as a false positive at J=0.85. An unscoped search never sees the
flagged copy; the fan-out path always does.

**Facet decomposition (model).** For questions that break down by topic rather
than by document. Each proposed sub-question is validated: shorter than the
original, not a restatement of another, and sharing at least one content term
with the original, or it is dropped. Decomposition producing irrelevant
sub-questions is a listed failure mode; the validation is the mitigation.

**The cap is reported, not hidden.** Above `max_sub_questions` (12) the fan-out
covers a prefix of the population, and the answer says "7 of the 12 documents
searched (of 449 matching; fan-out capped at 12…)". "7 of 12 contracts allow X"
and "7 of the 12 searched, out of 449" are different claims.

**A question naming another source type is not fanned out.** "Which vendors did
Security review in 2025?" enumerates vendors, but the answer is a list inside
one report. Fanning out over the contracts would search nine documents that do
not contain it and miss the one that does.

## Generation and citations

The contract, whichever generator runs: **every sentence carries the locators
it rests on**, in the form `[doc_id § heading]`. A claim that cannot be traced
to a retrieved section does not go in the answer. A model citing
`[contract-99 § Termination]` for a document it never saw has its citation
dropped and logged — a fabricated citation is worse than none.

The offline generator selects sentences from the retrieved parents. Its scoring
went through four measured corrections, each recorded in the code:

1. **IDF weighting over the candidate set.** "Agreement" appears in every
   sentence of every contract and says nothing about which one answers; "cure"
   appears in one. Unweighted, the liability boilerplate tied with "No cure
   period applies." for the cure-period question.
2. **Content terms versus names.** "What insurance must Acme maintain?"
   overlaps the Acme termination clause on "Acme" alone. A name is not evidence
   that the *topic* is covered, so names are excluded from the ranking signal
   and handled by a separate gate.
3. **Phrase proximity.** "Compare the termination-for-convenience notice
   periods" scored "renews … notice of non-renewal at least 15 days" at 0.506
   against "Neither party may terminate for convenience" at 0.494 — so the
   three contracts with *no* convenience right were answered with their renewal
   notice, which reads as if they had a 15-day convenience period. The
   question's adjacent content-term pairs, matched within a 3-token window,
   separate them cleanly.
4. **Quantities are additive, not multiplicative.** A ×1.5 multiplier for
   sentences containing a quantity let a sentence with fewer of the question's
   terms win on the strength of carrying any number. A small unconditional
   tie-break plus a larger bonus when the question asks for a quantity does the
   job: "The initial term … is 36 months" and "may not terminate during the
   Initial Term" cover {initial, term} identically, and without the tie-break
   the winner is decided alphabetically.

Three abstention gates, each for a distinct failure:

- a **name** in the question that no retrieved section mentions;
- the question's **content terms** unmatched by the top sentence (at least two,
  or half for a short question) — the topic is absent and any answer would be a
  confident sentence about the wrong subject;
- a **year** in the question absent from the evidence the top claim rests on.
  Years are scope, not quantities: "spend in fiscal 2023" answered with the
  2025 figure is the wrong year presented as the right one, and the whole
  retrieved set is the wrong place to check, because some other contract's
  effective date will contain 2023.

For a decomposed question with no model configured, the output is a
**structured comparison**: one cited entry per document, strongest match first,
with documents whose best sentence falls under 0.6 of the top labelled "(weak
match)" and excluded from the citation list. The ratio is measured — on
"which vendor provides payment processing?" the answering contract scores 1.00
and the other eight 0.41–0.48; on "which agreements are governed by Delaware
law?" the three answering score 1.00 and the rest 0.00.

What that label cannot do is separate a document that discusses the topic and
says *no* from one that says *yes*: "Neither party may terminate for
convenience" covers the question's terms exactly as well as "Customer may
terminate for convenience on 45 days' notice". Both are quoted with their
clause, so a reader sees the difference; the ordering does not. Resolving it is
what a model-backed synthesis is for, and a test pins the limitation so it is
not mistaken for a bug later.

## Zero-downtime re-embedding

Changing embedding model or dimension means every vector in the collection is
wrong, and the usual approaches are a maintenance window or a second system.
The alias makes a third option available.

```mermaid
sequenceDiagram
    participant Q as Queries
    participant A as alias "docrag"
    participant V1 as docrag_v1 (old)
    participant V2 as docrag_v2 (new)

    Q->>A: search
    A->>V1: served throughout
    Note over V2: begin() — create with new dim + fingerprint
    Note over V1,V2: dual-write: every ingest and delete hits both
    Note over V2: backfill — re-embed from stored text, batched
    Note over V2: verify — point counts, and top-10 document<br/>overlap for sample queries in each space
    Note over A,V2: swap — one atomic alias update
    Q->>A: search
    A->>V2: now served here
    Note over V1: retained for rollback until retire_source()
```

Verification compares each collection *in its own embedding space* — the same
query text embedded by the old embedder against the old collection and by the
new one against the new — because a single query vector cannot be compared
across spaces. The measured overlap re-embedding 158 points from 256 to 512
dimensions was 0.72 on twenty golden questions; `swap()` refuses to run unless
the migration reached the `verified` phase, and `retire_source()` refuses to
delete the collection the alias points at.

A test runs queries on a background thread throughout the whole sequence and
asserts that none fails and none returns empty.

## Ingestion

**Idempotent.** The manifest records each document's content hash; an unchanged
document is skipped before chunking, embedding or writing. This is what makes
"re-run the ingest" a safe answer to "did it finish?", and what makes the
pipeline restartable after a crash without double-writing.

**Incremental.** A changed document is a delete followed by an insert under the
same id. Its old chunks' dedup signatures are forgotten too, or the new version
would be flagged as a duplicate of its own previous self.

**Parallel where it pays.** Chunking and fingerprinting are CPU-cheap;
embedding is the cost, so children are embedded in large batches *across*
documents rather than one document at a time — an embedding API's throughput is
set by batch size, and 300 calls of 5 texts are ten times slower than 5 calls
of 300. Dedup is deliberately serial: the LSH index is order-dependent, and two
workers inserting concurrently would elect two canonicals for one family.

The manifest is written atomically and carries the dedup scheme. `datasketch`
2.0 changed its hashing scheme and refuses to load signatures without being
told which produced them; a signature reloaded under the wrong scheme compares
as unrelated to everything, and every re-ingested duplicate becomes a new
canonical. A manifest describing a collection the store does not have — left
from an earlier run against a different or in-memory store — is discarded with
a warning rather than trusted, because trusting it means every document is
"unchanged" and the empty collection stays empty.

## Configuration

Layered YAML (`base` → environment) with environment variables and explicit
overrides on top. The obvious implementation — read the YAML and pass it as
keyword arguments to `Settings(**layered)` — is wrong in a way that only shows
up in operations: pydantic-settings ranks init kwargs *above* environment
variables, so any key present in `base.yaml` could never be overridden from the
environment. `RAG_EMBEDDING_DIM=512` was silently ignored, and the bug surfaced
while running the migration runbook and being unable to point the CLI at the
new collection. The YAML is now a custom settings *source* ranked below the
environment, and a test asserts the precedence.

Production startup refuses development secrets and any JWT secret shorter than
32 bytes (RFC 7518 §3.2), and refuses `store.backend=server` with no API key.

## Resilience

Retries with full jitter for transient failures, a circuit breaker for
persistent ones, and graceful degradation in front of both. The store's search
path runs under a short retry policy and a breaker because the REST client
occasionally fails a request outright under concurrency — measured at 2 in
1,000 at 16 threads against a 52k-point server, `[Errno 9] Bad file
descriptor`, with the next attempt succeeding. That is the definition of a
transient error. In-flight searches are bounded by a semaphore (32 by default),
because a fan-out multiplies request concurrency by its width and the client's
connection pool is what fails first.

## Sharding, and why there is none here

Qdrant shards collections itself, and the honest architectural note is about
*what* to shard on rather than how.

Sharding by document id spreads every query across every shard: a filtered
search for one department touches all of them and the coordinator merges. Good
for write throughput, bad for filtered-read latency.

Sharding by a metadata field (department, year) makes a filtered query touch
one shard, which is where the latency wins are — and makes an unfiltered
cross-document comparison touch all of them anyway, while creating hot shards
wherever the corpus is skewed. On a vendor corpus, "legal" holds a third of
everything.

The rule this system's shape implies: shard on the field that appears in the
*most selective common filter*, accept the hot-shard risk, and keep the
diversity constraint — because with a shard-local top-k, over-fetching is the
only thing that keeps a second document in the running.

None of this is implemented. At 52,588 points a single server answers at 22 ms
p50, and sharding without a measurement to justify it is a complexity purchase
with no delivery.

## The eval

Four standard metrics, computed lexically rather than with an LLM judge — the
trade is explicit: a model judge is better at semantic equivalence, and this is
deterministic, free, and runs on every pull request without a key. A quality
gate that only runs when someone remembers to run it is not a gate.

Three metrics exist because this is a multi-document system:

- **Citation coverage** — the fraction of claims carrying a locator. An answer
  can be faithful and relevant and still uncheckable.
- **Citation precision** — for single-document questions, the fraction of cited
  documents that are the right ones. It catches what recall and faithfulness
  both miss: a question about Fathom's cure period answered, faithfully, with
  Cinder's.
- **Cross-document rate** — for questions labelled as needing several
  documents, whether the answer cites the ones it needs. This is the metric
  that catches a comparative question answered from the one document that
  embedded closest.

Plus a **dedup effect** measurement (distinct passages in the top-k with
collapse on and off) so that the `duplicate_of` machinery is evidenced rather
than asserted, and a **vector baseline** — the same questions answered by plain
dense top-k over the same children, no collapse, no diversity, no reranking, no
decomposition — so every number is a difference against something.

One judge rule is worth singling out: **a claim containing a figure the context
does not contain scores zero**, not "lower". Lexical overlap is otherwise
easily fooled — an answer asserting "the notice period is 90 days" against a
context saying "30 days" shares "notice", "period" and "days" and scores around
0.8, which passes any sensible threshold. The one token that matters is the one
that differs, and it is exactly the token a reader would act on.
