# Architecture

What runs at each stage, why it was chosen over the alternatives, what it
costs, and where it breaks.

**Contents**

1. [The problem a graph solves](#1-the-problem-a-graph-solves)
2. [Chunking for extraction](#2-chunking-for-extraction)
3. [Extraction](#3-extraction)
4. [Entity resolution](#4-entity-resolution)
5. [The graph](#5-the-graph)
6. [Community detection: Leiden](#6-community-detection-leiden)
7. [Community summarisation](#7-community-summarisation)
8. [Retrieval: local, global, and the router](#8-retrieval-local-global-and-the-router)
9. [Generation](#9-generation)
10. [Evaluation](#10-evaluation)
11. [Complexity and cost](#11-complexity-and-cost)
12. [What this system is not](#12-what-this-system-is-not)
13. [References](#13-references)

---

## 1. The problem a graph solves

Vector RAG retrieves passages similar to the query. That is the right tool for
questions whose answer *is* a passage. It is the wrong tool for two other
shapes of question, and a knowledge graph is built to answer exactly those.

### The join

> Which mining company is upstream of the Drift's battery pack?

The corpus states, in one article, that Northwind's Drift uses Aurora-7 cells
from Helion Dynamics. It states, in a different article, that Helion buys
refined cobalt from Calder Minerals. **No document contains both.** There is no
passage to retrieve, at any *k*, because the answer is not written down
anywhere — it is a path.

This is the cleanest argument for a graph: retrieval over text can only return
text that exists. A graph materialises the join at build time and then
traversal is trivial.

### The aggregate

> What risks recur across the whole corpus?

Here the answer exists in eleven passages across seven documents, each one
weakly related to the query. Top-*k* retrieval returns an arbitrary slice;
stuffing the whole corpus into the context is expensive and, past a point,
actively worse, since material in the middle of a long context is attended to
least (Liu et al., 2023).

Community summaries solve this by doing the expensive synthesis **once, at
build time, over material selected by graph structure rather than by query
similarity**. At query time the work reduces to picking the relevant
summaries.

### The honest counter-argument

For questions whose answer *is* a passage — "how much does the Drift cost?" —
a graph is worse. It drops figures, dates and qualifications, because "12
gigawatt-hours per year through 2029" survives nowhere in a `SUPPLIES` edge.
That is why local search attaches source chunks to the subgraph, and why the
router falls back to vector retrieval rather than insisting.

A graph is a **complement** to chunk retrieval, not a replacement. Any system
presenting it as a replacement has not measured the questions it now answers
worse.

---

## 2. Chunking for extraction

In vector RAG a chunk boundary in the wrong place costs some answer quality.
In a graph system it costs a **relation**, permanently.

If "Helion Dynamics purchases cobalt and lithium from Calder Minerals" is split
across two chunks, that edge does not exist in the graph. No retrieval tuning
recovers it, because there is nothing to find. Every downstream question that
depended on the edge fails silently.

Three consequences:

**Never split mid-sentence.** A sentence is the smallest unit that can carry a
complete triple. Paragraph boundaries are preferred over sentence boundaries,
sentence boundaries over nothing, and character positions are never cut into.

**Overlap by whole sentences.** A half-sentence of overlap gives the extractor
a fragment with no subject, which produces either nothing or — worse — a
triple attached to the wrong subject.

**Carry the title into every chunk.** News prose uses the headline as an
antecedent: "The company said" in paragraph four refers to a name that
appeared only in the headline and the lead. A few tokens per chunk recovers a
meaningful share of otherwise-unresolvable subjects.

`target_chars=1200` is a compromise. Larger chunks give the extractor more
context and more chance to resolve a pronoun; they also cost more per call and
dilute attention. Smaller chunks cut more relations. If you change one setting
after reading this document, measure the relation count before and after.

---

## 3. Extraction

Two implementations behind one interface.

### The LLM extractor (production)

Structured output validated by pydantic, with three details that separate a
working extractor from a demo:

**Validation is mandatory and non-fatal.** A model asked for twenty triples
occasionally returns one with an empty subject or an invented type. Dropping
the bad item and keeping the other nineteen is right; raising and losing the
chunk is wrong, and so is passing the bad item through. Every drop is counted,
and a rising drop rate means the prompt and the model have drifted apart.

**Entities are constrained to the text.** Any entity whose name is not a
substring of the chunk is discarded. Without this, models "helpfully" normalise
"Helion" to "Helion Dynamics Inc." — inventing a name that exists nowhere in
the corpus and that therefore matches nothing at query time.

**Gleaning is a second call, not a longer prompt.** Asking for "all" relations
in one pass reliably under-returns on dense text. A second pass showing what
was already found and asking only for what was missed recovers a useful
fraction. It costs one more call per chunk, which is why it is configurable.

### The pattern extractor (offline, deterministic)

A real if narrow IE system, not a placeholder. It exists so the quickstart, the
test suite and CI build the *same* graph every time with no API key — which is
what makes it possible to assert exact graph structure in tests, and to measure
the LLM extractor against something rather than against nothing.

Three decisions carry most of its quality.

**Typing is corpus-wide, not per-mention.** A first pass collects weighted
*typed evidence* for every surface form across every chunk; a second pass
assigns each mention the consensus type. "Helion Dynamics" is ORGANISATION
everywhere because one sentence somewhere says "the chief executive of Helion
Dynamics", even though most of its mentions carry no local cue. Per-mention
typing produces the same entity with three different types, which then fails
to merge because resolution blocks on type — a failure that presents as an
entity-resolution bug and is a typing bug.

**Relations are read from the gap between ADJACENT entity spans.** Given
"Helion Dynamics manufactures the Aurora-7 at the Ridgeport Gigafactory", the
adjacent pairs are (Helion, Aurora-7) and (Aurora-7, Ridgeport Gigafactory).
Allowing non-adjacent pairs would also offer (Helion, Ridgeport Gigafactory),
whose gap still contains "manufactures" — yielding the confident falsehood
that a company manufactures a building. Adjacency is this extractor's
precision/recall dial: it costs genuine long-distance relations and buys a
large reduction in exactly that class of error.

**Type constraints on rule subjects.** Adjacency alone is not enough. "Sable
Compute is installing storage at the Fellgate campus using Helion Dynamics
cells" puts *Fellgate* immediately before "using", so the adjacent pair is
(Fellgate, Helion Dynamics) and the extractor records that a town uses a
battery company. Requiring the subject of a commercial verb to be an
organisation or a person drops it.

Coreference is deliberately limited to two high-precision rules: "The company
said X" resolves to the document's primary organisation, and a bare surname
resolves to a full name in the same chunk. Anything more ambitious is where
rule-based coreference starts inventing edges.

**Measured on this corpus:** 60 relations across 41 entities, 4 isolated,
largest component 37/41. Every backbone relation the corpus was written around
is present, and three specific false edges produced by earlier defects are
asserted absent.

**Where it stops:** nested clauses; negation (it skips "does not require X to
buy from Y" rather than inverting it); coreference beyond those two rules; any
language but English. These are stated here and in the module docstring because
a baseline whose limits are hidden is worse than no baseline.

---

## 4. Entity resolution

The stage that decides whether the graph is any good, and the one whose
failures are asymmetric.

**Under-merging** is a recall problem: three Helion Dynamics nodes each hold a
third of the edges, every traversal returns a third of the answer, and the
symptom is missing information — annoying, visible, fixable.

**Over-merging** is a precision problem and it is much worse: Helion Dynamics
absorbs Helion Therapeutics, the graph asserts that a battery company runs a
clinical trial, and **no downstream stage can detect it**, because a merged
node is indistinguishable from a node that was always one thing.

So the cascade is biased toward precision, and OPERATIONS.md documents how to
find and undo a bad merge.

### The cascade, in cost order

1. **Blocking.** All-pairs is O(n²); at 40k entities that is 800 million
   comparisons before any expensive check. Candidates come from a character
   n-gram inverted index, an exact normalised-name index, an acronym index, and
   a head-word index. Blocking recall is a **hard ceiling** on resolution
   recall — a pair that never becomes a candidate can never merge — so the
   thresholds are deliberately generous.

   The head-word index earns its place specifically: "Act" and "Critical
   Materials Act" share a character-3-gram Jaccard of about 0.1, so the n-gram
   index alone never offers them as a candidate and the short-form rule never
   gets to fire. A rule that cannot be reached is not a rule.

2. **Structural rules** — free and decisive: identical normalised names; a
   bare head word against the full name it abbreviates ("Vance"/"Marisol
   Vance", "the Act"/"the Critical Materials Act"); an acronym against its
   expansion.

3. **Guards that reject before any similarity is computed.**

   *Digit signature.* Numbers inside an entity name are almost always
   identifiers, and two identifiers that differ identify two different things.
   "Aurora-7" and "Aurora-6" score 93 on any string metric; "Kestrel" and
   "Kestrel-2" score **100**, because one token set contains the other.
   Comparing the sorted digit runs separates all of these in one rule while
   leaving "Aurora-7"/"Aurora 7" together.

   *Length ratio.* `token_set_ratio` is invariant to extra tokens, which is
   what "Tarn Valley Refinery" vs "the Tarn Valley refinery site" needs — and
   its mirror image is that a short name contained in a longer one scores very
   highly.

4. **Fuzzy string similarity** (rapidfuzz `token_set_ratio`). Decides alone
   above `fuzzy_accept` and below `fuzzy_reject`.

5. **Embedding similarity of descriptions**, for the band between. The only
   stage that can separate "Helion Dynamics, a battery manufacturer" from
   "Helion Therapeutics, a clinical-stage biotech" — the *names* are nearly
   identical and only the context differs.

6. **LLM judge**, for what survives. Expensive, so it sees only the genuinely
   ambiguous pairs: a fraction of a percent of candidates, and exactly the ones
   where a wrong decision is unrecoverable.

### The transitivity guard

Merge decisions are pairwise; merging is transitive. A~B and B~C silently
produce A~C even when A and C are plainly different, and on a corpus with many
similar names this can collapse a whole type into one node.

The guard is applied at merge time: joining two clusters through a *weak* rule
(fuzzy, embedding, judge) additionally requires the two cluster representatives
to score above the rejection floor. Structural rules are trusted transitively,
because "ACA" → "Atlantic Commerce Authority" → "Atlantic Commerce Auth." is a
correct chain whose endpoints share almost no string similarity.

### Context the pairwise function must be given

A bare surname is resolvable only while it is unambiguous. With only "Aiko
Tanaka" present, "Tanaka" resolves to her with near-certainty; the moment
"Akio Tanaka" also exists, the identical pair is a coin flip. Withholding that
corpus-level fact from `decide()` does not make it merely uninformed, it makes
it **wrong** — so the ambiguous-head-word set is computed from the mention set
and passed in. When a head word is contested, the rule escalates to the
embedding and judge stages rather than firing, and abstains if neither can
separate them.

### The precision/recall trade, measured

```
slice         precision   recall      f1    tp   fp   fn   tn
-------------------------------------------------------------
overall           1.000    0.923   0.960    24    0    2   31
easy              1.000    1.000   1.000     9    0    0    8
hard              1.000    0.882   0.938    15    0    2   23
```

Reported by difficulty because the overall figure on a realistic label set is
dominated by easy pairs and is nearly uninformative. A resolver at 0.95 overall
and 0.60 on hard pairs will merge two companies sharing a first word the first
time both appear.

Both misses are the ambiguous-surname abstention described above. That is the
trade chosen deliberately: a wrong merge is silent and unrecoverable; two
unmerged nodes are visible in the graph and an operator can fix them.

The 57 labelled pairs (`data/labels/merge_decisions.yaml`) are over half hard,
and the hard half is split between **true merges with low string similarity**
(acronyms, surnames, dropped diacritics) and **false merges with high string
similarity** (shared first words, one-digit differences, a mine and a refinery
in the same valley). Both halves are necessary: a resolver tuned on easy pairs
fails all of the first kind, and a threshold tuned to catch them causes all of
the second.

---

## 5. The graph

Entities are nodes; relations are typed, weighted, provenance-carrying edges.

**Identity is content-addressed.** Entity and relation ids are deterministic
functions of their content, so rebuilding from the same corpus produces the
same ids. Random UUIDs would make every rebuild a full diff and make
incremental ingestion untestable.

**Edge weight is relation support** — the number of *distinct chunks*
asserting the relation. This choice is load-bearing for community detection.
Weighting by mention count lets one verbose document dominate the partition;
weighting by distinct chunk means a relation repeated three times in one
article counts once per chunk it appears in, while one corroborated by three
separate articles outweighs it. Community structure should follow the corpus,
not one writer's prose style.

**Provenance is a field, not a debugging afterthought.** Every entity carries
the mentions merged into it; every relation carries the chunks supporting it.
Without this you cannot answer "why does the graph think these two are
related?", and you cannot undo a bad merge.

### Two backends, one conformance suite

`MemoryGraphStore` (networkx, JSON persistence) is the default and is right
below roughly a million edges. `Neo4jGraphStore` is for larger graphs or
several processes sharing one. The same assertions run against both, because
two implementations of one interface drift the moment they are tested
separately.

`k_hop` is on the interface rather than being derived from repeated
`neighbours` calls, and that is a deliberate interface decision: on Neo4j the
derived version is one round trip per node — hundreds of milliseconds where a
single variable-length pattern costs single digits. An interface that forces
the fast backend to be slow is the wrong interface.

---

## 6. Community detection: Leiden

### Why not Louvain

Louvain's local-moving phase can leave a community **internally disconnected**.
The mechanism is not exotic: a node that is the only bridge between two halves
of a community moves out to a better community, and in the sweep formulation
nothing re-examines the halves left behind. Modularity cannot see connectivity,
so the partition still scores well and nothing complains.

In a GraphRAG system the consequence is concrete: a "community" whose summary
claims two unrelated sets of entities belong together, retrieved as a single
unit for global queries. Every global answer drawing on it is subtly wrong in a
way that reading the summary cannot reveal.

### What Leiden adds

A refinement phase between local moving and aggregation. Each community from
local moving is broken back into singletons and re-merged, but only into
sub-communities that are *well connected* to the rest of their community, and
the choice among acceptable merges is randomised (probability ∝ exp(ΔQ/θ))
rather than greedy. Aggregation then happens on the refined partition while the
*original* partition seeds the next level. The guarantee that follows: every
community in the final partition is internally connected.

### An honest measurement

The obvious way to justify the refinement phase is to show the
refinement-free mode producing a disconnected community. That experiment was
run here — 300 sparse random graphs, 120 planted-partition graphs, and
Zachary's karate club, at every hierarchy level — and it produced **no**
disconnected community.

The reason is in this implementation's local-moving phase: it is queue-driven,
so when a bridging node leaves a community its former neighbours are re-queued
and re-examined, which repairs the very split the sweep formulation strands. On
the same graphs, refinement changed the partition in about 10% of runs and won
or lost on modularity about equally often.

So refinement is kept for what it is and not for a failure this implementation
can be shown to have: the connectivity guarantee is **structural** — it follows
from only ever merging into well-connected sub-communities, and holds for
graphs not yet tried — whereas the queue's repair behaviour is an empirical
property of one traversal order. The test suite asserts the property directly
on every partition produced, rather than asserting a counterexample that does
not exist here.

### Quality, verified two ways

*Against the objective.* Karate club reaches modularity 0.4188 against a
published optimum near 0.4198.

*Against ground truth.* Modularity is the algorithm's own objective, so a high
value says only that the optimiser worked — and a resolution parameter tuned to
maximise it will happily split a real group in half. The corpus was **written**
around four thematic blocks, so `data/labels/community_truth.yaml` gives a
correct answer that cannot be gamed by tuning the objective. Three of the four
blocks are recovered cohesively at the coarsest level (modularity 0.657).

The fourth is the interesting one. The `governance` block — a regulator, the
statute it administers, a standards body — **splits**, and that is the
algorithm being right. The block is a *topical* grouping; community detection
sees only the edges the corpus states, and those point outward. The Global Grid
Council's single relation is Helion's membership of it, so structurally it
belongs with Helion. Topic and structure genuinely disagree for cross-cutting
entities, and the graph follows structure. The test asserts the split rather
than weakening the cohesion bar until the block passed — which would have
hidden the finding.

### Complexity

Each local-moving sweep is O(m) in edges; sweeps are bounded by
`max_iterations`; aggregation shrinks the graph geometrically in practice, so
the whole run is close to O(m log n). On this corpus it is microseconds. A
1M-edge graph partitions in well under a minute — which is why the
recomputation cadence in OPERATIONS.md is driven by **drift**, not by runtime.

---

## 7. Community summarisation

The summary is built from the **graph**, not from the source text: the input is
the community's entities, their descriptions, and the relations between them,
which is a compressed, deduplicated, corpus-wide view. Summarising the
underlying chunks instead would just be a longer document and would
reintroduce the context-length problem the design exists to avoid.

Entities and relations are sorted by support before truncation, so when a large
community exceeds the budget what survives is the best-corroborated material.
A summary built from an arbitrary slice is worse than none, because it is
confidently unrepresentative.

### The offline summariser, and a defect worth recording

Without a model, summaries are assembled deterministically and are faithful by
construction — every clause is a graph fact.

The first version was a pure structural inventory: entity names, type counts,
predicate names. It was faithful and it made **global search not work at all**.
Global search finds communities by matching a *thematic* question against the
summary, and "What risks recur across the corpus?" shares no vocabulary
whatsoever with "3 organisations; 2 facilities; Calder Minerals supplies Helion
Dynamics". The words that carry a theme — risk, concentration, review,
financing — live in the prose and nowhere else.

The fix is to append **salient sentences from the community's own source
chunks**, selected by how many of the community's entities each mentions. Still
extractive, still faithful, and on this corpus it is the difference between
global search returning one community and returning the five that matter.

---

## 8. Retrieval: local, global, and the router

### Entity linking

Three channels, combined by **max, not sum**. A sum rewards an entity that is
mediocre on all three over one that is perfect on a single channel — and
"perfect on one channel", an exact name match, is the case that must always
win.

1. *Exact and alias match* on normalised names. Free, carries most traffic.
2. *Character n-gram overlap.* Catches "Calder" against "Calder Minerals" and
   misspellings, at the cost of ranking short queries uncomfortably close.
3. *Embedding similarity against name-and-description.* The only channel that
   can use context: "the battery maker" links through the description.

Linking failures are asymmetric in the familiar way. Linking to *nothing* is
visible: local search declines and the router falls back. Linking to the
*wrong* node returns a coherent, well-formed neighbourhood of something else,
and the answer is confidently about the wrong company. That is what the
confidence score exists to catch.

### Local search

Entity-link → *k*-hop traversal → subgraph rendered as text.

The rendering is the prompt. Relations become statements with their support
count, entities become name-type-description lines, both ordered by support so
truncation keeps the best-corroborated material, and relations lead — so a
generator reading top-down sees the joined structure before the prose, which is
what makes the answer describe relationships rather than recite a passage.

Source chunks are attached and **ranked against the query**, because the graph
drops numbers and qualifications, and because an entity mentioned in twelve
chunks has one or two that address the question.

Confidence multiplies three factors — link quality, relation count, breadth —
rather than averaging them, so any one being near zero sinks the result. A
perfect link into a node with no edges is useless, and so is a rich
neighbourhood reached through a guess.

### Global search

Community selection → map → reduce.

**Why map-reduce and not one big prompt.** Concatenating eight summaries is
back to a long context with the same middle-of-the-context problem. Mapping
gives each community the model's full attention, and — more importantly —
makes each partial answer individually attributable: a claim traces to a
community, which traces to entities, which trace to documents. A single
concatenated prompt loses that chain entirely.

**Why partial answers carry a self-assessed score.** Most communities are
irrelevant to any given query. Without a score the reduce step gets eight
partials of which six say nothing and dutifully synthesises all eight.

**The relative cutoff.** A community is kept if its similarity is at least a
*fraction* of the best-matching community's, not above an absolute cosine.
This is not a nicety. A global question is a handful of terms and a summary is
several hundred, so their cosine is small by construction — 0.02 to 0.10 on
this corpus — no matter how relevant the community is. An absolute threshold
anywhere near a "sensible" value rejects every community for every global
query, and the mode silently never fires. That is exactly what happened here
before the cutoff was made relative.

### The two paths and the router

```mermaid
flowchart TD
    Q["question"] --> LINK["entity linking<br/><i>exact · n-gram · embedding</i><br/>combined by max"]
    LINK --> CLS{"query classifier<br/><i>heuristic first;<br/>model only when unsure</i>"}

    CLS -->|"names a graph entity<br/>specific phrasing"| L1["seed entities"]
    CLS -->|"thematic phrasing<br/>no entity anchor"| G1["select communities<br/><i>relative cutoff, not absolute</i>"]

    subgraph LOCAL ["LOCAL PATH"]
        direction TB
        L1 --> L2["k-hop traversal<br/><i>k = 2</i>"]
        L2 --> L3["subgraph → text<br/><i>relations first, by support</i>"]
        L3 --> L4["+ source chunks<br/><i>ranked against the query</i>"]
        L4 --> LC{"confidence<br/>≥ floor?"}
    end

    subgraph GLOBAL ["GLOBAL PATH"]
        direction TB
        G1 --> G2["MAP<br/><i>one partial answer per community,<br/>with a relevance score</i>"]
        G2 --> G3["REDUCE<br/><i>synthesise the high scorers</i>"]
        G3 --> GC{"any relevant<br/>partial?"}
    end

    LC -->|yes| GEN["generate<br/><i>mode-specific prompt</i>"]
    GC -->|yes| GEN
    LC -->|"no — weak link or<br/>thin neighbourhood"| FB["FALLBACK<br/>dense chunk retrieval"]
    GC -->|"no — nothing matched"| FB
    FB --> GEN
    GEN --> A["answer + citations<br/><i>entity, relation, community, chunk</i>"]

    subgraph BUILD ["built once, offline"]
        direction LR
        B1["documents"] --> B2["chunks"] --> B3["extract<br/>triples"] --> B4["resolve<br/>entities"] --> B5[("knowledge<br/>graph")]
        B5 --> B6["Leiden<br/>hierarchy"] --> B7["community<br/>summaries"]
    end

    B5 -.provides.-> L2
    B7 -.provides.-> G1
    B2 -.provides.-> FB

    classDef local fill:#e8f0fe,stroke:#4285f4
    classDef global fill:#e6f4ea,stroke:#34a853
    classDef fallback fill:#fef7e0,stroke:#fbbc04
    classDef build fill:#f3f3f3,stroke:#9aa0a6
    class L1,L2,L3,L4,LC local
    class G1,G2,G3,GC global
    class FB fallback
    class B1,B2,B3,B4,B5,B6,B7 build
```

The dotted edges are the point: the local path reads the **graph**, the global
path reads the **summaries**, and the fallback reads the **chunks**. All three
artefacts come from one build, and each answers a different shape of question.

### The router

Heuristic first, always; the model is consulted only when the heuristic is
unsure. That keeps the system working with no API key, keeps the cost off the
hot path for the easy majority, and makes a model outage a quality degradation
rather than an outage.

The heuristic is deliberately biased toward LOCAL when the question names an
entity that exists in the graph, because the two failure directions are not
equal:

- A **global question answered locally** entity-links to whichever company the
  query happens to name and returns a confident, well-cited, narrow answer
  about 5% of the corpus. Nothing looks wrong.
- A **local question answered globally** returns summaries that do not name the
  chief executive, and the system says it does not know. Visible; the user
  re-asks.

### Fallback

A mode may **decline**. Below the confidence floor local search has declared
itself unreliable and the router moves to vector retrieval rather than dressing
up a bad subgraph. Global does the same when no community produced a relevant
partial. Both record the fallback and its reason, because a rising fallback
rate is the earliest signal that the graph has drifted away from the questions
being asked.

The router deliberately does **not** run both modes and pick the better answer:
that doubles cost on every query, and "better" would have to be judged by the
same machinery that produced them.

---

## 9. Generation

Two prompts, because the modes fail differently. The local prompt insists the
relations are primary evidence and the chunks are for detail — otherwise a
model handed both reverts to summarising the prose and ignores the joins, which
is the one thing the graph contributed. The global prompt insists on naming the
specific entities behind each pattern — otherwise synthesis of abstract
partials produces something authoritative that names nothing.

The question is repeated after the context, following Liu et al. (2023):
instructions placed before a long context are the ones most often lost.

### The extractive generator's abstention gates

It selects sentences from the retrieved context, so it is faithful by
construction and cannot combine two facts into a third. Four gates stop it
producing a confident non-answer:

0. **The question names something the corpus never mentions.** Restricted to
   *capitalised* spans, and that restriction is the whole difference between a
   useful check and a broken one. Applied to every content word it fires on
   ordinary question framing — "themes", "articles", "corpus", "much" are all
   absent from a corpus of news prose — and the system refuses nearly every
   question anyone would ask.
1. Nothing in the context is about the question at all.
2. The best sentence shares only one term with a multi-term question.
3. **A figure named in the question must appear in the evidence.** "What did
   Helion report as revenue in 2031?" matches the Helion neighbourhood
   beautifully on every word except "2031", so the overlap gates pass and the
   system answers with 2025's revenue — a fabrication assembled entirely from
   true sentences, which is the hardest kind to notice.

---

## 10. Evaluation

Four RAGAS-style metrics computed lexically rather than with an LLM judge. The
trade is explicit: a model judge is better at semantic equivalence, and this is
deterministic, free, and runs in CI on every pull request. A quality gate that
only runs when someone remembers to run it is not a gate.

One rule in `faithfulness` is the difference between catching fabrication and
not: **a claim containing a figure the context does not contain scores zero**,
not "lower". An answer asserting "400 gigawatt-hours" against a context saying
"12 gigawatt-hours" shares "contract", "covers", "gigawatt", "hours" and scores
around 0.8. The one token that matters is the one that differs, and it is
exactly the token a reader would act on.

Claims are checked against each context unit **separately**, never the
concatenation: against the concatenation, a claim assembled from fragments of
two unrelated units scores perfectly — and that is precisely what
synthesis-that-is-invention looks like.

Three things are measured that a single-mode system does not have:

**Mode accuracy**, gated separately, because a router regression is invisible in
an aggregate quality score.

**Abstention**, gated absolutely with no tolerance band. "We only fabricate 3%
of the time" is not a position.

**A vector baseline** on the same questions. Without it the graph's numbers are
unfalsifiable: they show the system works, not that the graph contributed.

### Reading the numbers honestly

```
  faithfulness        1.000   (vector baseline 1.000)
  answer_relevancy    0.638
  context_precision   0.419   (vector baseline 0.557; 30 labelled examples)
  context_recall      0.974   (vector baseline 0.947)
  mode_accuracy       1.000
  abstention          1.000
  fallback_rate       0.048
```

Context precision is **lower than the baseline**. That is the trade: a two-hop
subgraph deliberately retrieves the neighbourhood, and document-level precision
counts every neighbour as a miss.

This nearly produced a bad decision. Measured on one-hop questions alone,
`hops=1` scores 0.64 on precision with identical recall — the metric rewarding
the removal of the only capability the graph has that a retriever does not. The
fix was to the *golden set*, not the system: four multi-hop questions were
added whose answers are two edges away and appear in no single document. At
`hops=1` one of them (`M04`) fails outright. The threshold is now set so that
raising it requires checking those.

`context_precision` returns `None` for examples with no relevance labels rather
than a fabricated 0.0, and the harness reports how many examples the average
covers. The tempting fallback — count a unit relevant if it shares a word with
the question — measures something else entirely: a thematic question shares
almost no vocabulary with the community summary that answers it perfectly.

---

## 11. Complexity and cost

| Stage | Complexity | Cost driver | On this corpus |
|---|---|---|---|
| Chunking | O(n) in characters | — | ~5 ms |
| Extraction (pattern) | O(n·r), r = rules | CPU | ~40 ms |
| Extraction (LLM) | O(chunks) calls | **dominant** | 86 calls |
| Blocking | ~O(n·g), g = grams/name | CPU | ~10 ms |
| Resolution | O(candidates) | judge calls | 13 candidates |
| Leiden | ~O(m log n) | CPU | <1 ms |
| Summarisation | O(communities) calls | LLM | 22 summaries |
| Entity linking | O(entities) per query | CPU/embeddings | ~1 ms |
| Local search | O(m) in subgraph | traversal | 3.0 ms p50 |
| Global search | O(top_k) calls | LLM map step | 2.4 ms p50 offline |

Measured end-to-end: build 0.165 s for 19 documents (1.9 ms/chunk); local
queries 3.05 ms p50 / 3.32 ms p95; global 2.39 / 2.55; vector 2.07 / 2.19.

**With a model configured** the build is dominated by extraction: one call per
chunk, plus one per gleaning round, plus one per community summarised. A
100k-document corpus at ~5 chunks each is ~500k extraction calls — the reason
incremental ingestion exists, and the reason community recomputation is
periodic rather than continuous.

---

## 12. What this system is not

**Not a replacement for chunk retrieval.** See §1.

**Not a reasoning engine.** The graph stores asserted relations. It does not
infer transitive facts, resolve contradictions between documents, or reason
about time. If one article says Calder is the sole supplier and a later one
says a second was added, the graph holds both edges and the answer depends on
which the retrieval surfaces. Contradiction detection is a real gap.

**Not temporal.** Relations carry provenance but no validity interval. "Helion
buys from Calder" is true-as-of whichever document asserted it.

**Not multilingual.** The pattern extractor is English-only and the resolution
rules encode English morphology.

**Not verified against Neo4j.** See the README's Known Limitations.

---

## 13. References

- Traag, Waltman & van Eck (2019), "From Louvain to Leiden: guaranteeing
  well-connected communities", *Scientific Reports* 9:5233. The refinement
  phase, γ-connectivity, and the randomised merge.
- Edge et al. (2024), "From Local to Global: A Graph RAG Approach to
  Query-Focused Summarization". Community summaries as retrieval units and the
  map-reduce global search this adapts.
- Blondel et al. (2008), "Fast unfolding of communities in large networks".
  Louvain, and the local-moving phase Leiden refines.
- Reichardt & Bornholdt (2006), "Statistical mechanics of community detection".
  The resolution parameter in the modularity used here.
- Liu et al. (2023), "Lost in the Middle: How Language Models Use Long
  Contexts". Why the question is repeated after the context and why global
  search maps rather than concatenates.
- Weinberger et al. (2009), "Feature Hashing for Large Scale Multitask
  Learning". The signed hashing trick behind the offline embedder.
- Es et al. (2023), "RAGAS: Automated Evaluation of Retrieval Augmented
  Generation". The four metrics, computed lexically here.
