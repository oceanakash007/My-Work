# Architecture

How the system is built, and — more usefully — which alternatives were tried and
why they were rejected.

## 1. The shape

```mermaid
flowchart TB
    Q["question"] --> SAN["sanitise<br/>strip control chars and<br/>instruction-style framing"]

    subgraph PLAN["PLAN"]
        direction TB
        SAN --> P["planner: facets → sub-questions<br/>each with a source mix FLOOR"]
        P --> HITL{"approval<br/>required?"}
        HITL -- "prod" --> SIGN["human signs the plan<br/>(edit clears the signature)"]
        HITL -- "dev/test" --> READY["plan ready"]
        SIGN --> READY
    end

    subgraph LOOP["RESEARCH LOOP — per sub-question, bounded"]
        direction TB
        READY --> PICK["next query<br/>(seed, then critic follow-ups)"]
        PICK --> SEARCH["search the connectors<br/>SHORT OF their mix first"]
        SEARCH --> FETCH["fetch + READ the full document<br/>readability / PDF extraction"]
        FETCH --> EXTRACT["extract claims<br/>verbatim quote + normalised text"]
        EXTRACT --> GROUP["group claims into propositions<br/>assign a stance"]
        GROUP --> CRITIC{"coverage critic"}
        CRITIC -- "adequate" --> DONE["sub-question settled"]
        CRITIC -- "thin / conflicted<br/>+ NEW sources last round" --> PICK
        CRITIC -- "budget spent, or<br/>nothing new was read" --> DONE
    end

    subgraph SYNTHESIS["SYNTHESIS"]
        direction TB
        DONE --> FIND["findings: groups, stances,<br/>confidence, coverage, mix"]
        FIND --> SCHEMA["fill the report SCHEMA<br/>every sentence built from a<br/>claim group that carries its sources"]
    end

    subgraph REPORT["REPORT"]
        direction TB
        SCHEMA --> RENDER["render markdown<br/>(adds no sentence, rewrites none)"]
        RENDER --> GATE{"quality gate"}
        GATE -- "pass" --> OUT["report + bibliography<br/>+ open questions + limitations"]
        GATE -- "fail" --> REJECT["returned WITH its failure;<br/>CLI exits non-zero"]
    end
```

Two things in that diagram are load-bearing and easy to miss.

The critic's "search again" edge is guarded by **new sources last round**. An
iteration that read nothing new cannot change the verdict — the critic would be
judging the evidence it just judged — and before that guard existed, 84% of runs
over the golden set ended on `max_iterations` producing reports identical to the
ones they would have produced two iterations earlier. Afterwards: 0%.

And the gate's failure edge does not log a warning and carry on. Publishing a
report whose citations do not resolve, with a note in the logs, is how a system
is trusted for exactly as long as it takes someone to check.

## 2. Why map-reduce with a coverage critic, and why it terminates

**The alternative.** A single agent loop holding the whole question, deciding
what to do next, until it decides it is finished. It has one context that grows
without bound, no way to say *which part* of the question is under-researched,
and no way to finish the parts that are done. Its stopping condition is "the
model said it was done", which is not a property anyone can check.

**The shape here.** Each sub-question is researched independently (map) and the
findings are assembled into one report (reduce). Each unit is small enough to
reason about, coverage is measurable *per unit*, and running the sub-questions
in parallel is a scheduling change rather than a redesign.

**Termination.** This is the property the whole design rests on, because
"critic says thin → search again → critic again" has no natural end and a critic
that is never satisfied is an ordinary failure, not a hypothetical one.
Termination does not depend on the critic ever being happy. Six independent
conditions bound a run, each monotonic and checked before work is done:

| Bound | Setting | What it bounds |
|---|---|---|
| iterations per sub-question | `budget.max_iterations_per_sub_question` | the inner loop, whatever the critic says |
| sources per sub-question / total | `budget.max_sources_per_sub_question`, `max_total_sources` | the corpus a run may accumulate |
| fetches | `budget.max_fetches` | reading, which is the expensive operation |
| wall clock / tokens / spend | `budget.max_seconds`, `max_tokens`, `max_cost_usd` | time and money |
| no new queries | — | a critic that only returns queries already tried |
| no new evidence | — | an iteration that read nothing new |

Any one of them alone bounds the run. They are not redundancy: they bound
different resources, and *which one fired* is the operational signal.
`stop_reason` distinguishes "answered the question" from "ran out of money",
which look identical in a report that carries only its conclusions.

`tests/unit/test_loop.py` drives the loop with a critic hard-wired to return
`thin` forever, against a connector with an inexhaustible supply of new sources,
and asserts that it stops and says why. A termination argument that lives only
in a docstring is a hope.

## 3. Reading, not skimming

The requirement is that the agent reasons over documents rather than
search-result snippets. Honouring it means owning three unglamorous problems, in
`sources/fetch.py`:

**Boilerplate.** The visible text of a typical article page is mostly
navigation, consent banner, related links and footer. The extractor is a
readability implementation over `html.parser`: each paragraph contributes a
score to its parent and half as much to its grandparent, so the container that
*holds the paragraphs* wins rather than the longest single paragraph; the
candidate's own class and id adjust the score; and a link-density penalty demotes
navigation blocks, which are long, text-rich and almost entirely anchors.

Two details were wrong in the first version and are worth recording. `body` and
`html` accumulate every paragraph in the document and therefore win on raw score
every time, so they are excluded from candidacy. And the class bonus/penalty has
to be applied to the *candidate*, not to the paragraphs inside it: a navigation
block's links carry no class of their own, so the penalty never landed and a
forty-item menu outscored the article.

**PDFs.** Much of the literature exists only as PDF, and the arXiv connector
deliberately fetches `/pdf/` rather than `/abs/`: an abstract is a claim about a
paper, the paper is the evidence. Page caps stop a 400-page appendix from
costing more than every other source in the run combined.

**Not being a menace.** Forty fetches in a minute is a small crawler. The
fetcher declares a User-Agent, consults `robots.txt`, spaces requests per host,
caps response bytes, and degrades — rather than failing the run — after
consecutive failures. An agent that stops because one source of forty is
paywalled is an agent nobody can use.

An extraction that "succeeds" and returns 200 characters of consent wall is
treated as a *failed read*, because a source in the bibliography that
contributed nothing is a citation to nothing.

## 4. Claims, not documents

The unit of knowledge is a claim: one checkable statement plus the source it
came from. Three rules shape `claims.py`.

**The quote is verbatim.** `text` may be lightly rewritten for comparison;
`quote` is exactly what the document says. An extractor that keeps only its own
paraphrase produces claims whose faithfulness nobody — including its own
evaluation harness — can check. This is why the semicolon splitter returns
clauses *without* adding punctuation back: an appended full stop was enough to
fail the verbatim test, silently, until the gate caught it.

**Sentences are decontextualised, conservatively.** "That is misleading for our
workload" is useless alone and actively wrong once it sits under a heading it
did not come from. The leading demonstrative is replaced by the previous
sentence's subject — the noun phrase before its first finite verb — and only
when that subject is a content phrase. A pronoun is not an antecedent:
substituting one produced "We contradicts the common assumption", attributed to
nothing. When no subject can be identified the sentence is left exactly as it
was. An invented subject is a fabricated claim, which is worse than an
unresolved pronoun.

**Relevance is measured against the sub-question's seed queries**, not against
the template sentence the planner generated. The template is mostly scaffolding
("What does {topic} cost to run, in money, compute or human time?"), and scoring
against all of it made the denominator large and generic: the source titled
*What RAG evaluation actually costs* was fetched, read, and produced **zero**
claims, because "Judge inference is the dominant cost" matched one of ten stems.

## 5. Agreement, disagreement, and the absence of either

`consensus.py` is what separates a research agent from a summariser. A
summariser reads six sources and produces one voice. A research agent has to
notice that two of the six disagree, that one statement has no corroboration at
all, and then say so.

**Grouping** asks whether two claims are about the same proposition. Term
overlap alone is too brittle — "we recommend a production retrieval target of
0.90 recall" and "we set our production retrieval target at 0.70 chain
completion" are exactly the pair a reader needs to see — so grouping takes the
**stronger** of an IDF-weighted term overlap and the embedding cosine. Not their
average: the two signals fail in different situations, so the useful combination
is a disjunction. Averaging lets a strong lexical match be dragged under the
threshold by a weak embedding match on a short claim.

Clustering uses **seed linkage**: a claim joins a group only if it is close to
that group's most confident member. Single linkage chains — A joins B, B admits
C — and a group about "what recall target to set" ended up containing an
internal RFC about which metrics are mandatory. Average linkage has the opposite
failure, dissolving a small group as soon as it acquires a member.

**Conflict detection** then asks whether a group's members can all be true. Two
narrow tests:

- *Numeric.* Comparable quantities differing by more than a tolerance.
  "Comparable" does real work here. A number's context is bounded by the nearest
  clause boundary, not by a fixed word count, so in "…a target at 0.70 chain
  completion rather than at 0.90 recall…" the 0.90 does not inherit the words
  belonging to the 0.70. Two context words must be shared before two numbers
  count as measuring the same thing — one is not enough, because "target",
  "production" and "score" sit beside most numbers in any domain. A metric's
  name is not a measurement (`recall@10` must not yield the quantity 10). And a
  rate is a different unit from a count: 200 annotations *per quarter* does not
  contradict 150 annotations.
- *Rebuttal.* Split in two, because the evidence differs. A **judgement** marker
  ("misleading", "contradicts", "a poor fit") asserts that some position is
  wrong and stands alone. A **substitution** marker — "X rather than Y" — only
  rebuts a source that recommends Y, so it counts only when what is being
  rejected actually appears in the other claim. Without that split, "the humans
  are calibrating a judge rather than scoring a system" produced a confident,
  wrong "sources disagree" between two sources that plainly agreed.

Anything broader produces a report full of disagreements between sources that
are merely discussing different things, and a conflict detector nobody trusts is
one that gets switched off. An earlier version matched plain negation ("not",
"no", "without") and reported a disagreement every time one source qualified
what another stated plainly.

**Independence is counted by source, never by claim.** A document repeating its
headline finding in the summary and again in the discussion is one source, and
two copies of one claim look exactly like corroboration to a naive grouper.

## 6. Schema-validated generation, not freeform prompting

This is the central choice, and the argument is short.

Hand an LLM the evidence and a prompt saying "write a report and cite your
sources", and you get text whose citations can only be verified by a human
reading every sentence against every source. The failure is invisible: a
fabricated citation looks exactly like a real one. Worse, the failure is
*correlated with quality* — the more fluent the prose, the more plausible the
invented attribution.

Here the `Report` is a schema and `report/schema.py` fills it. Every sentence is
assembled *from a claim group*, and the group already knows which sources it
came from. A citation cannot be invented, because nothing writes one — the
renderer reads `group.source_ids`. A citation cannot be dropped, because the
sentence is built around it. "Every sentence resolves to a source" stops being
an instruction in a prompt and becomes a property `report/checks.py` asserts and
the eval gates on.

Rendering is then deliberately the dumbest module in the repository: it adds no
sentence the schema does not contain and rewrites none. The moment rendering
starts paraphrasing, the guarantee established upstream stops holding and
nothing downstream can tell.

The cost is plainer prose than a model would write. That is the right trade for
a document whose purpose is to be checked — and a model can still be used for
the *wording* of an individual sentence over evidence it is not allowed to add
to.

**What the gate deliberately does not cover.** "Every sentence is cited" applies
to the sections that make claims about the world — the executive summary and the
findings. Open questions, limitations, the bibliography and the run record are
statements about the research process; demanding a citation for "the run stopped
on a budget" would mean either weakening the rule or attaching a meaningless
citation to it. The exempt sections are enumerated in `METADATA_SECTIONS` rather
than pattern-matched, so widening the exemption is a visible change to one file.

## 7. The plan as an object

A research agent that "decides what to look into" inside a prompt has no plan —
it has a trajectory, visible only afterwards in the trace. Making the plan a
typed object bought three things:

- **A human can approve it**, before the expensive part starts.
- **It can be revised in place** — one unanswerable sub-question replaced
  without discarding the four that worked.
- **Coverage becomes measurable.** "Did the report answer the question?" is
  unanswerable in general and perfectly answerable against a list of
  sub-questions, which is what the eval's `plan_coverage` metric does.

Each sub-question carries a **source mix floor**: minimums per kind, not
quotas. The failure it guards against is monoculture — a sub-question about
production practice answered entirely from papers is badly covered with ten
citations, and no amount of counting sources detects it.

The three source kinds are retrieved by genuinely different mechanisms, which is
why they are separate connectors rather than one connector with a `kind` column:
web and academic search are keyword systems over an index, because that is what
those APIs are, while the internal corpus is one an organisation has already
embedded, so it is retrieved densely over full text. Internal sources never get
a resolvable public URL.

## 8. Determinism, and what it buys

Offline, the whole system is deterministic: a hashing embedder, BM25 over the
committed library, heuristic planning, extraction and criticism, and ties broken
explicitly everywhere they arise (search ranking, claim ordering, group
ordering). Two runs over the same evidence produce the same report.

That is not purity. It is what makes a 32-example evaluation runnable in CI in
under two seconds with no key and no spend — and an evaluation that only runs
when someone has a key is an evaluation that stops running.

## 9. Observability

Three metric families, chosen to make the policy above observable rather than to
count requests:

- **Where the budget went** — `researchagent_runs{stop_reason}` and
  `researchagent_budget_exhausted{budget}`. A rising limit rate is the signal to
  re-tune the critic, not to raise the budget.
- **Whether the sources were read** — `researchagent_document_words`. This
  catches the failure that otherwise looks like success: search works, results
  arrive, the report renders, and every "source" contributed two hundred
  characters of snippet.
- **What the evidence amounted to** —
  `researchagent_claim_groups{stance}`. A corpus that suddenly produces no
  disagreements usually means the detector broke, not that the field reached
  agreement.

Plus `researchagent_citation_integrity` and `researchagent_uncited_sentences`,
which are the gate's own numbers, exported so that a regression is visible in a
dashboard before it is visible in a report someone has already sent on.
