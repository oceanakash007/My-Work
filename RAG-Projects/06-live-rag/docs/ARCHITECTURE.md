# Architecture

This document is about the decisions. Each section says what was chosen, what
the alternative was, and what the alternative costs — because the question a
year from now is "why is the half-life per source kind?" and the answer needs
to live somewhere other than a commit message.

---

## 1. Event-driven incremental indexing, not batch re-indexing

The tutorial design is: collect documents, chunk them, embed them, write the
index, serve queries. To keep it current you run it again on a schedule. That
design has four properties that make it unusable for live data, and they
compound:

1. **Freshness is bounded below by the batch interval.** Run it hourly and the
   answer to "what happened in the last ten minutes" is always "nothing".
   Running it more often does not fix this; it makes the next three worse.
2. **Cost is proportional to corpus size, not to change size.** One edited
   paragraph re-embeds the entire corpus. At a thousand documents that is
   annoying; at a hundred thousand it is the reason the schedule is hourly.
3. **There is nowhere for a failure to wait.** An embedding provider that is
   down for ninety seconds turns into "those documents are missing until the
   next run", and nobody finds out which ones.
4. **The index is rebuilt underneath live queries.** Either you serve from a
   half-built index or you hold two copies and swap, and the swap is where the
   ranking changes discontinuously for reasons no one can reconstruct.

So: a queue, a worker, and upserts.

```
 source → event → bus → worker → { chunk → embed → upsert } → index
                   │                                            │
                   └── DLQ (retry, backoff, replay)             query path
```

Each of the four problems maps to a specific piece:

* **freshness** — the bus delivers immediately; measured lag from source event
  time to queryable is milliseconds in the offline demo and is a gated metric
  in the eval;
* **cost** — `changed_chunks` diffs the new chunking against the last one at
  the same ordinals, so an edit near the end of a long document re-embeds one
  chunk rather than twenty, and an unchanged redelivery costs one hash;
* **failure** — retry with exponential backoff, then a dead-letter queue that
  keeps the event *and its error*, replayable once the bug is fixed;
* **live queries** — upsert-by-id, so the index is mutated in place and a
  reader never sees a rebuild.

### Two details that are easy to get wrong and expensive to miss

**Stable chunk ids.** Ids are `(doc_id, ordinal)`, and splitting is
deterministic on the text. Without this, a one-word edit changes every id, the
"diff" matches nothing, and incremental indexing degenerates into batch
re-indexing with extra steps — *and* every chunk's `ingested_at` resets, so the
freshness dashboard shows a document that is permanently new.

**Orphan deletion.** A document that shrinks from ten chunks to six leaves four
chunks that still answer queries with text the source no longer contains. This
is the most expensive incremental-indexing bug there is, because the system
looks healthy: the index is fine, ingestion is fine, and one answer in a
thousand quotes a paragraph that was deleted last month. `changed_chunks`
returns the deletions as well as the upserts, and `test_ingest.py` asserts both.

**Unchanged is detected before embedding.** A poller re-delivering an unchanged
page every five seconds would otherwise re-embed it every five seconds. The
fingerprint comparison happens first, and the `UNCHANGED` outcome is recorded
so the dashboard can show the ratio.

---

## 2. Redis Streams, not Kafka — and where that line is

What the bus has to provide: durable append, consumer groups with per-message
acknowledgement, a visibility timeout so a crashed worker's claim is
redelivered, and somewhere to park failures. Redis Streams provides all four —
`XADD`, `XREADGROUP`, `XACK`, `XAUTOCLAIM` — in a container that starts in
under a second.

Kafka provides them too, plus partitioned parallelism with per-key ordering,
retention measured in terabytes, replay from an arbitrary offset, and
cross-datacentre replication. It also costs a broker, a coordination service, a
JVM to tune, and a partition count somebody has to choose before they know
their traffic.

**Where the line is**, concretely: move to Kafka when ingestion outgrows one
Redis node's memory (streams are in-RAM), when you need to replay days of
history rather than a dead-letter queue, when you need more consumers than one
node's throughput supports, or when ordering per document across many partitions
matters. The `Bus` protocol is deliberately small — publish, consume, ack,
requeue, dead-letter, replay, depth, pending — so that move is a new file
implementing eight methods, not a rewrite.

### Redis-specific decisions

* **`XAUTOCLAIM`, not `XPENDING` + `XCLAIM`.** One round trip instead of two,
  and no race with another consumer doing the same scan.
* **Acknowledge after indexing, never after parsing.** An `XACK` on receipt
  turns the stream into a fire-and-forget queue with extra latency.
* **Retries live in a sorted set, not in the stream.** Redis Streams has no
  delayed delivery; re-adding immediately spins the retry loop as fast as the
  consumer can read, turning a transient failure into a CPU-bound outage. A
  ZSET scored by due-time is the cheapest place to put a backoff.
* **Queue depth is the consumer group's *lag*, not `XLEN`.** `XLEN` counts
  every entry still in the stream, delivered or not, so a healthy consumer that
  has processed a million messages reports a depth of a million. This was a real
  bug here, caught by a test that published two events and expected a depth of
  two.
* **`MAXLEN ~` on publish.** An unbounded stream is a memory leak with a
  delivery guarantee.

### Why the in-memory bus is not a mock

`MemoryBus` implements the same protocol including the visibility timeout, the
delayed requeue and the dead-letter queue. That is what lets "a failing item is
retried three times with backoff and then parked with its error" be a unit test
instead of a container. It is honest about what it is not — everything is lost
on restart and it is not shared between processes — and `prod` refuses to start
with it.

---

## 3. Qdrant in server mode only

Embedded Qdrant (`QdrantClient(path=...)`) takes an exclusive lock on its
storage directory. A live deployment has an ingestion worker writing
continuously and an API process reading continuously, and those are different
processes: the second one to start simply fails. The usual workaround — put the
worker and the API in one process — removes the ability to scale or restart
them independently, which is most of the reason to have a queue.

So: Qdrant in server mode for deployment, `MemoryStore` for the single-process
offline path. That is a split with a reason rather than a limitation discovered
in production.

`MemoryStore` is not a toy either. It holds up under the thing that makes a
live index different from a static one — writes arriving while reads are in
flight — by replacing its matrix and id index together under a lock and letting
readers take a snapshot reference. It compacts rather than tombstoning for ever,
and it breaks score ties on recency so that ranking is reproducible when a
source republishes identical text.

---

## 4. The decay function

### The problem

Vector similarity is a statement about meaning and says nothing about time. Ask
"what is the status of the Helios rollout?" and a three-day-old announcement
that used exactly those words scores as well as this morning's reversal —
better, usually, because the old wording has been copied into every summary
since.

### The function

```
recency(age) = floor + (1 − floor) · 2^(−age / half_life)
```

Exponential, parameterised by a half-life, with a floor. Three reasons for that
shape rather than a linear ramp or a freshness cut-off:

* **scale-free** — the weight halves every half-life whatever the age already
  is. A linear decay needs a maximum age and behaves badly either side of it; a
  cut-off ("anything under 24h is fresh") makes a document's rank jump
  discontinuously at midnight, which looks like a bug to everyone who sees it;
* **one parameter, and it is one a domain expert already has** — "how long
  until this is half as interesting?" is answerable about a news feed or about
  a wiki;
* **the floor is load-bearing** — without it, old-but-still-true content decays
  to zero and the system cannot answer any question whose answer has not changed
  recently. The floor is what keeps decay a *ranking* signal rather than a
  retention policy.

At `floor = 0.05`, one half-life gives **0.525**, not 0.5: the floor compresses
the range into `[0.05, 1]`, so the *decayable part* halves. That is documented
rather than hidden, because an operator reading 0.525 should be able to find
out why.

### The curve, per source kind

```
weight
1.0 ┤●
    │ ╲                                    ● events   (half-life 2h)
0.8 ┤  ╲                                   ○ news     (half-life 6h)
    │   ╲  ○                               ─ wiki     (half-life 14d)
0.6 ┤    ╲  ╲
    │     ╲  ╲
0.4 ┤      ╲  ╲
    │       ╲   ╲
0.2 ┤        ╲    ╲
    │         ●●●●●○○○○○○○
0.05┼─────────────────────────────────────── floor
    └──┬─────┬─────┬─────┬─────┬─────┬────
       0h    6h   12h   18h   24h   30h
```

| kind | half-life | at 1 h | at 6 h | at 24 h | at 7 d |
|---|---|---|---|---|---|
| events | 2 h | 0.72 | 0.10 | 0.05 | 0.05 |
| news | 6 h | 0.90 | 0.53 | 0.11 | 0.05 |
| wiki | 14 d | 1.00 | 0.99 | 0.96 | 0.72 |
| reference | 180 d | 1.00 | 1.00 | 1.00 | 0.98 |

The half-life is a property of the **content**, which is why it is configured
per source *kind* rather than per source: breaking news is superseded in hours,
a wiki page in weeks, a contract in years, and a new source of a known kind
inherits a half-life that has already been tuned. `docs/OPERATIONS.md` §3
derives one from observed change frequency.

### Combining

```
final = similarity × recency × reliability
```

**Multiplicative, not a weighted sum**, and this is the decision that matters
most. A sum lets a very fresh but irrelevant chunk outrank a relevant one — set
the recency weight high enough and today's cafeteria menu wins every query. A
product cannot: a chunk that is not about the question scores near zero on
similarity and no amount of freshness rescues it. Freshness is a *tiebreaker
between plausible answers*, which is what it should be.

The consequence, stated plainly because the demo shows it: recency does **not**
override a genuinely better match across kinds. A 72-hour-old wiki page still
outranks a brand-new news item on a wiki-flavoured question, because a wiki's
half-life is two weeks. Reversals are handled by supersession (§5), not by
brute-forcing the ranking. Within a kind — two news items — the decay dominates
easily, and that is where `freshness_gain` in the eval is earned.

### Two passes, and why the candidate pool is deep

Retrieval fetches `candidates` (40) by similarity, then re-scores all of them
with freshness and keeps `top_k` (6). The depth is not padding: **freshness
re-ranking can only promote a chunk that is in the candidate set**. Fetching six
and re-ranking six is a freshness system that can reorder six results and can
never introduce the fresh one that ranked twelfth on similarity — which is to
say, a freshness system that cannot change which documents are used.

A per-document cap runs last, after re-ranking, so it keeps each document's
freshest chunk rather than its most similar one. A live news feed publishes ten
near-identical takes on one story, and without the cap that one story fills the
context.

---

## 5. Contradiction detection

Ranking handles the common case: the newer statement usually wins. "Usually" is
doing a lot of work there, and the failure when it does not is that the answer
states a fact that was reversed three hours ago, with a citation.

Three tests, in increasing cost, and a pair must survive all three:

1. **Same subject** — Jaccard over content stems, boosted when the two chunks
   share a named entity or come from the same document. Two chunks about
   different incidents are not contradicting each other however opposite their
   verbs.
2. **Meaningfully apart in time** — two reports published within a minute are
   corroborating, not superseding. Without this, every duplicated live event
   reads as a contradiction.
3. **Actually disagreeing** — either a *polarity flip* (paused → resumed,
   approved → rejected, down → online) or a *changed figure* on a shared unit
   (99.9 percent → 99.5 percent). Negation is checked against the **raw text**,
   not the stems: the tokenizer drops "not" as a stopword, so a negation check
   over content terms can never fire, and "the migration is finished" against
   "the migration is not finished" would look identical — the one contradiction
   a lexical detector must not miss, since the two share every content word.

What it deliberately does not do is semantic entailment. That needs a model, it
is wrong in ways that are hard to explain, and a false "these contradict" is
worse than a miss because it makes every answer hedge.

**What happens to a detected contradiction**: the older passage is *marked*, not
removed — it is still the evidence for what changed — and a superseded statement
can never lead the answer. That last rule is a hard partition rather than a
score penalty, and the difference was measured: the question is usually phrased
in the *old* vocabulary ("is the Helios rollout still paused?"), so the
superseded sentence out-scores its own replacement on term overlap, and a
penalty large enough to beat that suppresses legitimate corroborating detail
everywhere else. With a 0.25 penalty the answer still opened "The Helios rollout
is paused", three days after it resumed, with a note underneath that nobody
reads before the first sentence.

When confidence is low — a small time gap, a weakly-ranked newer passage — the
answer says information may have changed recently instead of silently choosing.

---

## 6. The staleness-aware cache

An answer cache in a live system is a contradiction waiting to happen: the point
of the system is that the data changes, and the point of a cache is not to look
again. It is resolved by making the entry carry the evidence it was built on.

* **Key**: `(normalised question, sorted chunk ids)`.
* **Validity**: the entry stores each cited chunk's **revision**; a lookup
  compares them against the store's current revisions and discards the entry if
  any changed or disappeared.
* **TTL**: a backstop, not the mechanism, on a monotonic clock so a system-clock
  adjustment cannot make every entry immortal or instantly stale.

Keying on chunk ids alone is the tempting simplification and the bug this design
exists to avoid: **ids do not change when a document is edited in place**, so
the cached answer survives its own evidence changing.

Invalidation happens twice, on purpose. On publish, entries citing that document
are dropped at write time, while nobody is waiting. On lookup, the revision
check catches everything the push path missed — a different replica's write, a
restart, a document that changed while the entry was being created.

**Stale-while-revalidate is deliberately not implemented.** It is the right
pattern for a CDN and the wrong one here: the value of this system is that its
answers are current, and "current, except for the first request after a change"
gives that away for a few milliseconds.

The cache is consulted **after** retrieval, which looks backwards and is not: a
cache keyed on the question alone cannot know whether its answer is still true,
and retrieval is the cheap half — one vector search, against a generation call.

---

## 7. Both paths on one timeline

```mermaid
sequenceDiagram
    autonumber
    participant S as Source (webhook / wiki)
    participant W as Webhook / Poller
    participant B as Bus (Redis Streams)
    participant I as Ingest worker
    participant V as Vector store
    participant C as Answer cache
    participant Q as Query API
    participant U as User

    Note over S,V: INGESTION PATH — continuous
    S->>W: event / changed page (ETag, Last-Modified)
    W->>W: verify HMAC · detect change by content hash
    W->>B: XADD (event_time = source timestamp)
    W-->>S: 202 Accepted (queued, not yet queryable)
    B->>I: XREADGROUP
    I->>I: diff chunks · skip unchanged · embed only what changed
    I->>V: upsert by chunk id + delete orphans
    I->>C: invalidate entries citing this document
    I->>B: XACK (only now)
    Note over I: lag = now − event_time → liverag_ingest_lag_seconds

    Note over U,V: QUERY PATH — concurrent with the above
    U->>Q: GET /ask/stream?q=...
    Q->>V: similarity search (candidates ≫ top_k)
    V-->>Q: candidates
    Q->>Q: re-score: similarity × recency × reliability
    Q->>C: lookup by (question, chunk ids)
    alt cached and every cited revision unchanged
        C-->>Q: cached answer
        Q-->>U: meta + answer (from_cache)
    else miss or any revision changed
        Q->>Q: detect contradictions · mark superseded
        Q-->>U: meta frame (citations, evidence times, changes)
        loop tokens
            Q-->>U: token
        end
        Q->>Q: flag staleness per source kind
        Q->>C: store with revisions
        Q-->>U: done frame (complete answer)
    end

    Note over S,I: FAILURE PATH
    I->>B: requeue with backoff (ZSET, due-time)
    I->>B: dead-letter after max_attempts, keeping the error
    Note over B: lr dlq → fix → lr replay (event_time preserved)
```

Two things the diagram is meant to make obvious. The `202` comes back from the
webhook *before* the content is queryable — the caller is being told "durably
queued", which is what actually happened; returning `200` would imply the
content is searchable, and a publisher that retries on anything but success
would then never retry a document that failed to index. And the cache
invalidation happens on the **ingestion** side, before the `XACK`, so a query
arriving a millisecond later cannot get the old answer.

---

## 8. Resilience

A live source going down must not stop the system, and must not be invisible.

* **Source health is derived from elapsed time, not from the last return code.**
  A connector whose thread has died silently would otherwise stay "healthy" for
  ever, because nothing ever failed. Health degrades on consecutive failures
  *or* on time since the last success.
* **One failing source does not stop the others.** The poller isolates each
  source's exception and carries on. A system that stops ingesting everything
  because one endpoint returns 500 is a system that gets turned off.
* **Queries keep being served from last-known-good data**, with the unavailable
  source named in the answer when it is one the answer would have consulted.
* **Staleness is judged per kind.** A two-year-old reference page is not stale;
  a two-hour-old alert is. A single global age threshold flags every reference
  document, and a warning that fires on good answers is one users learn to skip.

---

## 9. What is deliberately not here

* **No multi-tenant index.** One corpus, one policy. Per-tenant half-lives and
  per-tenant staleness thresholds are a real requirement and a different design.
* **No re-embedding on model change.** Changing the embedding model invalidates
  every vector; there is no migration path here beyond re-ingesting, and
  `docs/OPERATIONS.md` says so rather than pretending otherwise.
* **No cross-replica cache.** The answer cache is per-process, so N replicas do
  N times the generation work on a cold key. Correct, because each replica
  validates against the shared store — just not maximally efficient.
* **No learned freshness weighting.** The half-life is configured, not fitted.
  Fitting it needs click or feedback data this repository does not have, and
  `freshness_gain` in the eval is the metric that would justify it.
* **No stream-time deduplication across sources.** A news item syndicated to two
  feeds indexes twice; the per-document cap keeps it from filling an answer, but
  it is two documents.

Each of these is a real limitation rather than an oversight, and each has a
metric or a test that would notice if it started to matter.
