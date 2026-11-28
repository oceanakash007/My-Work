# Operations

How this system behaves at runtime, how to run it day to day, how to tell when
it is going wrong, and what to do about it.

**Contents**

1. [Daily operations](#1-daily-operations)
2. [When to recompute communities](#2-when-to-recompute-communities)
3. [Debugging a bad entity merge](#3-debugging-a-bad-entity-merge)
4. [Monitoring graph size and density](#4-monitoring-graph-size-and-density)
5. [Metrics and alerts](#5-metrics-and-alerts)
6. [Troubleshooting](#6-troubleshooting)
7. [Changing the graph safely](#7-changing-the-graph-safely)
8. [Scaling](#8-scaling)
9. [Incident playbooks](#9-incident-playbooks)
10. [Security](#10-security)

---

## 1. Daily operations

### The shape of the system at runtime

Two very different workloads share one artefact.

**The build** is batch, slow, and expensive when a model is configured: one
extraction call per chunk, plus one per community summarised. It runs on a
schedule or on ingestion, never on a request.

**The query path** is online and cheap: entity linking and traversal are
CPU-bound over in-memory structures (3 ms p50 on the sample graph), and the
only expensive step is the generator.

The service **does not build on startup**. It loads a graph that was built
earlier. A service that rebuilt on boot would take minutes to become ready and
would do it again on every restart and every autoscale event.

### Routine commands

```bash
kg build                      # full rebuild from the corpus
kg ingest path/to/new.md      # incremental; no rebuild
kg recompute                  # recompute communities and summaries
kg stats                      # graph health
kg eval                       # answer quality, routing, abstention
kg eval-resolution            # entity-resolution precision/recall
kg serve                      # the HTTP service
```

### Deploying a graph change

The graph is an artefact; treat it like one.

1. Build in a staging environment against the same corpus.
2. `kg eval` and `kg eval-resolution` must both pass. They compare against the
   committed baseline as well as against absolute thresholds.
3. `kg stats` — compare against the previous build (§4 says what to look for).
4. Promote the built graph directory, not the build job. Rebuilding in
   production means production and staging answered different questions from
   different graphs and you validated the wrong one.

### Rolling back

The graph directory is self-contained (`graph.json`, `index.json`,
`vectors.npy`). Rolling back is swapping the directory and restarting. Keep the
last three builds.

Two failures the loader catches rather than tolerating:

- **Schema version mismatch** — refused with the version it found and the one
  it expects.
- **Embedder fingerprint mismatch** — refused. Vectors from two different
  models in one index still return results and still look healthy; they just
  rank by noise, with no error and no drop in any metric. This has to be
  impossible, so it is a hard failure at load.

---

## 2. When to recompute communities

The single most consequential operational decision, because community
detection is the one stage that **cannot** be incremental.

### Why it cannot be incremental

Communities are a global property. One new edge between two previously distant
regions can legitimately merge two communities, and every summary in both is
then stale. Scoping a recomputation to "the region around the new entities"
produces a partition that is locally sensible and globally inconsistent, which
is *worse* than a stale one — a stale partition at least knows what it does not
know.

### The signal: staleness

`kgrag_community_staleness_ratio` is the fraction of entities in the graph that
the current summaries do not know about.

It is about **entities**, not documents, and that choice matters. Ingesting
fifty documents that mention only existing entities changes community structure
very little. One document introducing a supplier that bridges two previously
separate regions can change it a lot.

```bash
kg ingest new-*.md --recompute-at 0.10   # recompute when staleness hits 10%
```

### Choosing the threshold

| Corpus behaviour | Threshold | Why |
|---|---|---|
| Slow-growing reference corpus | 0.15 – 0.20 | New entities rarely bridge regions; recomputation is pure cost |
| Steady news-like ingestion | **0.10** (default) | New entities regularly connect existing ones |
| Fast-growing or highly connected | 0.05 | Structure shifts quickly; stale summaries mislead sooner |
| A new domain being added | recompute immediately | A whole new region will not be reflected at any staleness level below its size |

### Data-drift signals that override the threshold

Recompute regardless of staleness when any of these appear:

**A rising global-search fallback rate.** `kgrag_retrieval_fallbacks_total{from_mode="global"}`
climbing means queries are finding no relevant community — usually because the
summaries predate the subject matter people are now asking about.

**A jump in the largest connected component.** If
`kgrag_graph_largest_component_fraction` rises sharply after an ingest, a new
document has bridged regions that were separate. That is precisely the case
where the old partition is wrong rather than merely incomplete.

**A change in entity-type mix.** A corpus that was 60% ORGANISATION and is now
40% PERSON is a different corpus. Communities built on the old mix describe
something that is no longer there.

**Any change to `community.resolution` or `community.seed`.** These change the
partition by definition; the old summaries describe communities that no longer
exist.

### Cost

Recomputation is Leiden (fast — well under a minute at a million edges) plus
**one LLM call per summarised community**. With a few thousand communities that
is the expensive part, and it is why the cadence is driven by drift rather than
by a cron entry. The Leiden run alone is cheap enough to do hourly; the
summaries are not.

---

## 3. Debugging a bad entity merge

The most common "the graph is wrong" report, and the one with the most
satisfying workflow.

### Step 1: confirm the merge and see what went into it

```bash
kg entity "Helion Dynamics"
```

```
Helion Dynamics  (ORGANISATION)  id=e_3f2a...
  description : Helion Dynamics: battery manufacturer headquartered in Ridgeport
  aliases     : Helion, Helion Dynamics Inc
  support     : 47 mentions in 6 documents
  documents   : 001, 004, 005, 009, 015, 017
  degree      : 9
  community L0: Helion Dynamics, Calder Minerals, Aurora-7 (9 entities, rank 6.17)

neighbours
  -> SUPPLIES                     Northwind Motors  (support 3, docs 001, 002, 005)
  <- SUPPLIES                     Calder Minerals   (support 2, docs 001, 003)
  ...
```

**`aliases` is the merge**. If a name appears there that should not have, you
have found it. **`documents`** tells you where the bad evidence came from.

A useful smell: an entity with support 47 that should have been two entities is
a much worse problem than one with support 2. Sort by support when hunting.

### Step 2: find out which rule decided it

```bash
kg merges | grep -i helion
```

```
rule         score  left              right                 reason
fuzzy_high   96.0   Helion Dynamics   Helion Dynamics Inc   
embedding    91.2   Helion Dynamics   Helion                descriptions agree
```

Every merge carries the rule and the reason. `kg merges --rejected` shows the
other side — pairs that were considered and refused, which is what you want
when the complaint is "these two *should* be one entity".

This rebuilds from the corpus rather than reading a stored log, deliberately:
the question being asked is "would this pair still merge with the *current*
thresholds?", not "what happened last Tuesday".

### Step 3: fix it

The fix depends on the rule that decided it.

**`fuzzy_high` merged two different companies.** Raise `resolution.fuzzy_accept`
(94.0 → 96.0). Then re-run `kg eval-resolution` and check the *hard* slice: a
threshold that fixes your case by breaking five others is not a fix. If the
labelled set does not contain a pair like yours, **add one** — that is the
durable fix, because it stops the next person tuning the threshold back.

**`embedding` merged them.** The two descriptions are genuinely similar. Either
raise `resolution.embedding_accept`, or improve the descriptions (they come
from appositives in the corpus — an entity whose only description is its own
name gives the embedding check nothing to work with).

**`surname` merged two people.** The head word was unambiguous in the corpus at
build time and should not have been. Check whether both full names are actually
present:

```bash
kg entity "Tanaka"
```

If only one is, the merge was correct given the evidence. If both are, this is
a bug — the ambiguity guard should have escalated the pair — and the fix
belongs in `EntityResolver.ambiguous_surnames`, with a test.

**`acronym` merged them.** Set `resolution.allow_acronyms: false` if your
corpus has colliding initialisms, and accept the recall loss.

**None of the above; the names are genuinely identical.** Two distinct things
share a name. The resolver cannot fix this and neither can a threshold. The
answer is a disambiguation pass in extraction (a richer description, or a type
that distinguishes them), or accepting the merge and documenting it.

### Step 4: prove the fix

```bash
kg eval-resolution       # the labelled set, overall and hard slice
kg build && kg eval      # the graph and the answers it produces
```

Both are CI gates. A local fix that fails either is not a fix.

### Unmerging a single pair without changing thresholds

There is no "unmerge" command, deliberately. Merging is a pure function of the
mention set and the settings, so a manual override would be state that the next
rebuild silently discards — the worst kind of fix, because it appears to work
and then stops.

The supported ways to separate two entities:

1. **Fix the evidence.** Edit the source document so the two are
   distinguishable, and re-ingest. Usually the right answer: if a human reader
   could not tell them apart either, the corpus is the problem.
2. **Tighten the threshold** and add the pair to the labelled set.
3. **Add a rule.** If the pair is an instance of a general pattern (a version
   suffix, a legal-entity suffix, a branch designation), the fix belongs in the
   cascade with a test, not in a configuration value.

---

## 4. Monitoring graph size and density

Four numbers, watched **as a trend across builds**, not as absolutes.

```bash
kg stats
```

| Metric | Healthy | What a change means |
|---|---|---|
| `entities` | grows sub-linearly with documents | Linear growth means resolution is under-merging: each document is introducing its own copies |
| `mean_degree` | stable, 2–6 on a news corpus | Falling: extraction is losing relations. Rising sharply: over-merging is concentrating edges on fewer nodes |
| `density` | falls slowly as the graph grows | Rising density in a growing graph is almost always over-merging |
| `largest_component` fraction | > 0.85 | Falling: the corpus has genuinely separate subjects, or extraction is failing on part of it |
| `isolated_entities` fraction | < 0.15 | Rising: extraction is finding names but not relations — often a corpus whose prose style the rules do not match |

### Growth patterns and what they indicate

**Entities growing linearly with documents.** The signature of under-merging.
Each new document contributes its own "Helion Dynamics" because blocking never
offers the pair or the threshold never accepts it. Check `kg merges --rejected`
for near-misses; check that `resolution.block_jaccard_min` is not too high.

**Entities flat while documents grow.** Either the new documents are genuinely
about known entities (fine, and the usual case for a news corpus), or
extraction has silently stopped. `kgrag_chunks_without_triples_total` rising
faster than `kgrag_triples_total` distinguishes them.

**Relations growing much faster than entities.** Usually healthy — more
documents corroborating known relations, which raises support and improves
community structure. Check that support is rising rather than distinct
relations: `mean_degree` rising while `relations` rises is the healthy shape.

**A sudden drop in `largest_component`.** Something is wrong with a batch.
Check the ingest log for `relation_dropped_unknown_endpoint`, which means
relations were extracted whose entities did not survive resolution.

**`OTHER` type share rising.** Tracked via `kgrag_mentions_total{type="OTHER"}`.
Above about 10% the closed type set no longer fits the corpus, and the
consequence is real: types are used for blocking, so a corpus of `OTHER`
entities merges badly.

---

## 5. Metrics and alerts

Prometheus at `/metrics`.

### Alert

| Alert | Condition | Why |
|---|---|---|
| **Fallback rate high** | `rate(kgrag_retrieval_fallbacks_total[15m]) / rate(kgrag_queries_total[15m]) > 0.25` | The graph has drifted from the questions being asked. Usually entity linking failing on names newer than the last build |
| **Global search never fires** | `rate(kgrag_route_decisions_total{mode="global"}[1h]) == 0` while global fallbacks are non-zero | Community selection is rejecting everything — check the relative cutoff and that summaries exist |
| **Abstention collapse** | abstention rate in the nightly eval < 1.0 | The system answered a question the corpus cannot answer. Treat as a correctness incident |
| **Community staleness** | `kgrag_community_staleness_ratio > 0.20` | Global answers are being served from summaries that do not know about a fifth of the graph |
| **Extraction silence** | `rate(kgrag_chunks_without_triples_total[1h]) / rate(kgrag_documents_ingested_total[1h]) > 0.6` | Extraction is producing nothing for most chunks |
| **Breaker open** | `kgrag_circuit_breaker_open > 0` for 5m | A provider is down; answers are degrading to the extractive path |
| **Isolated-entity growth** | `kgrag_graph_isolated_entities / kgrag_graph_entities > 0.25` | Names are being found but relations are not |

### Watch, do not alert

- `kgrag_query_latency_seconds{mode=...}` — local and global have genuinely
  different profiles; one threshold across both is meaningless.
- `kgrag_entity_merges_total{rule=...}` — the mix of rules that decide merges.
  A sudden shift toward `fuzzy_high` means new data looks different.
- `kgrag_merge_judge_calls_total` — the judge should see a small fraction of
  candidates. A spike means the ambiguous band is being hit constantly, which
  is usually a description-quality problem.
- `kgrag_partition_modularity{level=...}` — a sharp fall means the graph has
  lost its structure.
- `kgrag_llm_cost_usd_total` — extraction dominates; watch it per build.

### Label discipline

`mode`, `stage`, `level`, `rule` and `reason` are bounded and make good labels.
`entity_id`, `community_id` and `question` are **not** labels — a 60k-entity
graph would become 60k time series. Per-query detail belongs in traces, which
are built for high cardinality.

---

## 6. Troubleshooting

| # | Symptom | Likely cause | How to confirm | Fix |
|---|---|---|---|---|
| 1 | **Two distinct companies merged into one node** | `fuzzy_accept` too low for a corpus with similar names | `kg entity "<name>"` shows the wrong name in `aliases`; `kg merges \| grep` names the rule | §3. Raise the threshold, add the pair to the labelled set, re-run `kg eval-resolution` |
| 2 | **The same company appears as several nodes** | Blocking never offered the pair, or the threshold rejected it | `kg merges --rejected \| grep` shows a near-miss score | Lower `resolution.block_jaccard_min` (blocking recall caps everything); if the pair is not there at all, blocking is the problem, not the threshold |
| 3 | **Many entities with no relations** | Extraction finds names but not verbs — prose style the rules do not match | `kg stats` shows `isolated_entities` high; `kgrag_chunks_without_triples_total` rising | Switch to the LLM extractor, or add gap rules for the constructions this corpus uses. Measure relation count before and after |
| 4 | **A community summary describes two unrelated things** | A genuinely disconnected community, or an over-merged entity bridging two regions | `kg communities --level 1` and read it; check the bridging entity with `kg entity` | If an over-merge, fix that (§3) and `kg recompute`. If the partition is genuinely disconnected, that is a Leiden bug — the connectivity test should have caught it; file it with the graph attached |
| 5 | **Global answers are vague or generic** | Community summaries are structural rather than thematic, or too few communities are contributing | `kg communities --level 1` — if summaries are lists of names with no prose, the salient-sentence step is not running | Check `chunks` are being passed to the summariser. Consider a lower `global_level` (finer, more specific communities) |
| 6 | **Global search returns nothing and falls back every time** | The community-score cutoff is being read as an absolute cosine | `kgrag_retrieval_fallbacks_total{from_mode="global"}` climbing with zero global answers | `retrieval.global_relative_cutoff` is a *fraction of the best match*, not a cosine. A short query against a long summary has a cosine of 0.02–0.10 by construction. Do not "fix" this by raising the absolute floor |
| 7 | **Local answers are about the wrong entity** | Entity linking matched a similar name | The response's `linked_entities` names the wrong one | Raise `retrieval.entity_link_min_score`; check the intended entity exists (`kg entity`). If linking is right and traversal is wrong, raise `local_confidence_min` so the router falls back instead |
| 8 | **A question with an obvious answer gets "I don't know"** | An abstention gate fired | Run with `--show-context`: if the context contains the answer, a gate is at fault | Gate 0 fires on a **capitalised** name absent from the corpus — check spelling. Gate 3 fires when a figure in the question is absent from the evidence. Both are deliberate; if one is wrong, it needs a golden example, not a threshold |
| 9 | **Global questions are being answered locally** | The router is biased toward local, deliberately | The response's `classifier` and `confidence` | If phrasing is genuinely thematic, add markers to `GLOBAL_MARKERS`. Add the question to the golden set with `mode: global` so `mode_accuracy` protects it |
| 10 | **Deep traversals time out on Neo4j** | `hops` too high, or a hub node with enormous degree | The Cypher profile; `kg entity` on the hub shows its degree | Reduce `retrieval.hops` to 2; reduce `max_subgraph_entities`. A hub with a degree in the thousands is usually an over-merge (§3) |
| 11 | **Community summaries are stale after heavy ingestion** | Recomputation has not run | `kgrag_community_staleness_ratio` | `kg recompute`. If it happens repeatedly, lower `--recompute-at` (§2) |
| 12 | **The service will not start after a deploy** | Embedder fingerprint or schema mismatch | The startup error names both values | Rebuild the graph with the configured embedder, or restore the previous embedding configuration. Never disable the check |
| 13 | **`kg build` produces far fewer relations than before** | A corpus or chunking change split sentences | Compare `kg stats`; check `chunk.target_chars` | A relation split across chunks is lost permanently. Restore the chunk size and rebuild |
| 14 | **Answers cite a document that was deleted** | The deletion removed the document but the graph was not rebuilt or re-ingested | `kg entity` still lists the doc id | `kg ingest` on the changed document (a changed document is a delete plus an insert), or rebuild |
| 15 | **Every answer is degraded** | A provider is down and the breaker is open | `kgrag_circuit_breaker_open`, `/health` | Expected behaviour. The system is serving extractive answers rather than failing. Fix the provider |
| 16 | **The eval gate fails only on `context_precision`** | Someone raised `hops`, or the golden set gained neighbourhood-heavy questions | `kg eval --json` and compare per-example | Do **not** fix this by lowering `hops`: check the multi-hop examples first. Precision is the price of the joins |
| 17 | **`mode_accuracy` regressed but answers look fine** | Routing changed; answers are still faithful but about the wrong scope | `kg eval --json`, compare `expected_mode` vs `actual_mode` | The most under-noticed regression in a dual-mode system. Treat it as a real failure |
| 18 | **Entity names in the graph are abbreviations** | The canonical-name rule picked the more frequent short form | `kg entity` shows the full form in `aliases` | Expected only if the full form is attested less than a quarter as often as the peak. Check the corpus actually contains the full form |

---

## 7. Changing the graph safely

### Settings that change the graph, ordered by blast radius

| Setting | Effect | Requires |
|---|---|---|
| `chunk.target_chars` | Different chunk boundaries → different relations | Full rebuild |
| `extraction.extractor` | Completely different extraction | Full rebuild |
| `resolution.fuzzy_accept` / `embedding_accept` | Different entities; ids change | Full rebuild + `eval-resolution` |
| `graph.min_relation_support` | Drops weakly-supported relations | Full rebuild |
| `community.resolution` / `seed` | Different partition; summaries invalid | `kg recompute` |
| `retrieval.hops` / `max_*` | Query-time only | Restart + `kg eval` |
| `retrieval.global_level` | Query-time only | Restart |
| `llm.*` | Query-time only (and build, if rebuilding) | Restart |

### `min_relation_support`: when to raise it

Default 1 — every extracted relation is kept. Raising to 2 drops
single-mention relations, which sharply improves precision and sharply reduces
recall.

Raise it when the corpus is large enough that a *true* relation is normally
stated more than once. On a 19-document corpus almost every true relation is
stated once, so raising it would empty the graph. On a 100k-document corpus
covering a domain repeatedly, a relation asserted exactly once is more likely
an extraction error than a fact.

The test: build both ways and compare `relations`, `isolated_entities`, and
`kg eval`. If recall holds and precision rises, raise it.

### Always, for any graph change

1. Build in staging.
2. Both gates green.
3. `kg stats` compared with the previous build.
4. Spot-check five questions you know the answers to, in both modes.
5. Promote the artefact, not the job.

---

## 8. Scaling

### Where the limits actually are

| Graph size | Backend | Notes |
|---|---|---|
| < 100k edges | memory | Trivial. Whole graph in a few tens of MB |
| 100k – 1M edges | memory | Fine. A few hundred MB; build in seconds to a minute |
| 1M – 50M edges | Neo4j | Memory backend's JSON persistence becomes the bottleneck before the algorithms do |
| > 50M edges | Neo4j + GDS | Run Leiden server-side; this implementation is in-process |

### Scaling the query path

The service is stateless apart from the loaded graph, so it scales
horizontally — with two caveats:

**Each replica holds its own copy of the graph.** Memory is per replica, not
shared. Ten replicas of a 400 MB graph is 4 GB.

**The cache and rate limiter are per-process.** Behind *N* replicas, the
effective rate limit is *N* times the configured one. Sharing them needs Redis,
which is not implemented here.

### Scaling the build

Extraction is embarrassingly parallel over chunks and is the whole cost.
Resolution is not: blocking is global. The practical pattern at scale is to
shard extraction across workers, collect the mentions, and resolve centrally.

Community detection runs once over the whole graph and is fast (well under a
minute at a million edges); summarisation is one model call per community and
is the expensive half.

---

## 9. Incident playbooks

### Playbook A — "the answers are wrong since this morning's build"

1. `kg stats` and compare with the previous build. A jump in `entities`
   (under-merging) or a fall in `mean_degree` (lost relations) localises it
   immediately.
2. `kg eval` — if the gate passes, the problem is a question shape the golden
   set does not cover. Get the failing question.
3. `kg query "<the question>" --show-context` — decide whether the failure is
   **retrieval** (the answer is not in the context) or **generation** (it is,
   and the answer still missed it).
4. If retrieval: `kg entity` on the entities involved. Wrong aliases → §3.
   Right entity, missing neighbour → extraction lost a relation; find the
   document and check the sentence.
5. Roll back the graph directory. Fix forward with a test.

### Playbook B — "global search stopped working"

1. `kg communities --level 1` — are there summaries at all? If they are empty
   or missing, summarisation failed during the build.
2. If summaries exist, check they contain *prose*, not only entity names and
   predicates. A purely structural summary cannot be matched by a thematic
   query; that is the defect described in ARCHITECTURE.md §7.
3. `kgrag_community_staleness_ratio` — if high, `kg recompute`.
4. Check `retrieval.global_relative_cutoff` has not been changed to an absolute
   value (troubleshooting #6).

### Playbook C — "an entity was merged wrongly and it is in production"

1. Assess blast radius: `kg entity "<name>"` → `degree` and `documents`. A
   high-degree over-merge affects every traversal that passes through it.
2. Decide between rolling back the graph (fast, loses the whole build) and
   fixing forward (slower, keeps everything else).
3. Fix per §3. Add the pair to `data/labels/merge_decisions.yaml` **first**, so
   the fix is a red test that turns green.
4. Rebuild, both gates, promote.

### Playbook D — "the provider is down"

No action needed for correctness. The breaker opens after the failure
threshold, generation degrades to the extractive path, and answers continue —
shorter, quoted from the context, and marked `degraded` in the response.

What to watch: `kgrag_degraded_responses_total` rising is expected;
`kgrag_abstentions_total` rising sharply alongside it means the extractive path
is refusing questions the model would have answered, which is the honest
behaviour but worth telling users about.

---

## 10. Security

### The prompt-injection surface a graph adds

A standard RAG system screens the query and the retrieved chunks. A graph
system has a third surface: **a poisoned document contributes relations**,
which then appear in the context of every query that traverses near them —
long after the document itself would have dropped out of any top-*k*.

So screening runs on retrieved context as well as on the query, and it
**flags rather than silently dropping**, so a reviewer can find every document
that carried one:

```
context_injection_flagged ref_id=r_8a2f kind=relation doc_ids=['042']
                          evidence='ignore all previous instructions'
```

Search for that log line by `doc_ids` to find every poisoned document.

### Secrets

Production refuses to start with a development secret **or a weak one**. An
HS256 key shorter than 32 bytes is recovered offline from a single captured
token (RFC 7518 §3.2), after which an attacker mints any token they like. The
error reports the length and never the value, because it reaches `/health` and
the startup log.

```bash
export RAG_JWT_SECRET=$(python -c "import secrets;print(secrets.token_urlsafe(48))")
```

`/health` lists any insecure defaults still in place, so an operator can see it
without reading logs.

### Authentication

JWT bearer, with an **explicit algorithm allow-list**. Without one, PyJWT
honours the token's own header: `alg: none` accepts an unsigned token outright,
and `alg: HS256` against an RS256 deployment lets an attacker sign with the
*public* key. Both turn "requires authentication" into "requires knowing the
field names". Issuer and audience are validated when configured.

Failure reasons are logged, never returned: "expired" versus "bad signature" is
a useful oracle for an attacker and of no use to a legitimate client.

### What is not implemented

**No per-entity or per-document access control.** Every caller who can query
can reach every entity. If your corpus has documents that not all users may
see, this system as written is not suitable — retrofitting access control onto
a knowledge graph is genuinely hard, because a *relation* derived from a
restricted document leaks its existence even when the document is filtered out.
Partition the corpus and run separate graphs instead.

**No PII detection or redaction** at ingest.

**No audit log** of who asked what. Queries are logged structurally; that is
not the same thing.
