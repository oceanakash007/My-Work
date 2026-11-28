# Operations

For the person who has just been told "the assistant gave a stale answer", or
who has been handed this at 3am with the ingestion lag alert firing.

---

## 1. First: is it a freshness problem or a retrieval problem?

These have different fixes and look identical from the outside. Thirty seconds
of triage separates them.

```bash
lr ask "the question that went wrong"          # what does it say now?
lr explain "the question that went wrong"      # both rankings, side by side
lr status                                      # sources, queue, cache, index
```

`lr explain` prints the ranking twice — by similarity alone, and with freshness
applied — with a `moved` column showing how many places the decay shifted each
chunk.

| what you see | what it means | go to |
|---|---|---|
| the current document is not in the list at all | it was never indexed | §2 |
| it is in the list but ranked low, `moved` is 0 | the decay is not firing | §3 |
| it ranks first but the answer quotes the old one | supersession or generation | §6 |
| the answer is right but the *page* is old | the source has not updated | §2 |
| `from_cache=true` and the answer is stale | invalidation missed it | §7 |

---

## 2. The content is not in the index

```bash
lr status              # is the source healthy? is the queue draining?
lr dlq                 # did it fail to ingest?
```

Work down this list; each step rules out the one above it.

1. **Is the source healthy?** `lr status` shows every source's health and
   seconds-since-success. `unavailable` means either consecutive failures or no
   successful poll in twice the configured window — the second case catches a
   connector whose thread has died silently, which nothing else would.
2. **Is the queue draining?** `queue_depth` rising with `pending` flat means the
   worker is not consuming: check it is running, and check
   `liverag_consumer_lag`. Depth rising *and* pending rising means the worker is
   consuming and failing — go to the DLQ.
3. **Did it dead-letter?** `lr dlq` lists parked events with their error and
   attempt count. Fix the cause first, then §5.
4. **Did the poller think nothing changed?** This is the quiet one. Look at
   `liverag_poll_results{outcome=...}`:
   * `not_modified` climbing while the page demonstrably changed → the server's
     conditional response is wrong. Clear the stored validator to force a full
     fetch:
     ```bash
     # the connector keeps ETag/Last-Modified in memory; a restart clears them
     lr poll --times 1        # after restarting the poller
     ```
   * `etag_unreliable` appearing at all → the server returned the same ETag for
     different content. The content hash caught it; the ETag for that source is
     not trustworthy and the log line names it.
   * `unchanged` climbing → the content hash matches what was last **indexed**.
     If the page really did change, the hash comparison is against
     whitespace-normalised text, so a re-wrap is correctly not a change.

---

## 3. Tuning half-lives from observed change frequency

The half-life is a property of the content, so tune it per source kind, not per
source.

**Measure the interval first.** For a given kind, how long between changes?

```promql
# changes per hour, per source
sum by (source) (rate(liverag_poll_results{outcome="changed"}[24h])) * 3600
# ...and for pushed sources
sum by (source) (rate(liverag_ingest_events{outcome=~"indexed|updated"}[24h])) * 3600
```

The median interval in hours is `1 / (changes per hour)`.

**Then apply the rule of thumb**: half-life ≈ half the median change interval,
so a document is worth roughly half its original rank by the time a replacement
is typically available.

```python
from liverag.freshness import half_life_from_change_interval

half_life_from_change_interval(12.0)  # → 6.0
```

**Then look at what you chose, in units a person reads:**

```bash
LIVE_FRESHNESS__HALF_LIFE_HOURS='{"news":3,"events":1,"wiki":168,"reference":4320}' lr freshness
```

| symptom | likely cause | change |
|---|---|---|
| stale content keeps winning | half-life too long for that kind | halve it, re-run `lr eval` |
| current-but-less-relevant content wins | half-life too short | double it |
| durable content has become unfindable | the floor is too low | raise `freshness.floor` toward 0.1 |
| every answer is flagged stale | `stale_after_hours` too aggressive, or a global ceiling is set | leave `warn_evidence_older_than_hours` at 0 and set per-kind thresholds |
| `moved` is always 0 in `lr explain` | every candidate is the same age, or the half-life dwarfs the corpus's age range | check the corpus, not the config |

**Always re-run `lr eval` after changing a half-life.** `freshness_gain` is the
metric that says whether the decay is doing anything; `answer_relevancy` is the
one that says whether you have traded away relevance to get it.

---

## 4. The freshness panel, and what to do when it skews stale

`/dashboard`, panel **retrieved freshness**: the age distribution of the chunks
that actually reached an answer.

```promql
# share of answered-from chunks younger than two hours
sum(rate(liverag_retrieved_age_seconds_bucket{le="7200"}[15m]))
  / sum(rate(liverag_retrieved_age_seconds_count[15m]))
```

This is the panel that catches the failure nothing else does: ingestion running,
index growing, queries fast, and every answer drawn from six-hour-old data.

**If it skews stale, in this order:**

1. **Compare with ingestion lag.** If `liverag_ingest_lag_seconds` p95 is also
   high, the pipeline is behind — §8, "consumer lag growing". If lag is low and
   retrieved age is high, the pipeline is fine and the *sources* are not
   producing, or the *ranking* is not preferring what they produce.
2. **Split by kind.** `liverag_retrieved_age_seconds{kind="news"}` skewing while
   `wiki` looks normal points at one connector, not at the decay.
3. **Check `liverag_recency_weight`.** A distribution piled at the floor (0.05)
   means every retrieved chunk is many half-lives old — the corpus has nothing
   fresh, and no amount of ranking will invent it.
4. **Check the unchanged ratio.**
   `rate(liverag_ingest_events{outcome="unchanged"}[1h])` dominating
   `indexed|updated` means the poller is re-delivering the same content: the
   source has stopped updating, or its change detection is broken (§2.4).
5. **Only then look at half-lives.** A stale-skewed panel is usually a source
   problem wearing a ranking costume.

### The rest of the dashboard

| metric | watch for |
|---|---|
| `liverag_ingest_lag_seconds` | p95 above a couple of seconds sustained |
| `liverag_queue_depth` / `liverag_consumer_lag` | either rising without bound |
| `liverag_dead_lettered` | any increase at all — it is a bug report |
| `liverag_source_health` | anything below 1 |
| `liverag_cache_events{outcome}` | a *rising* hit rate often means invalidation broke |
| `liverag_contradictions` | a spike means sources started disagreeing |
| `liverag_stale_answers` | rising = the corpus is falling behind the questions |
| `liverag_webhook_events{outcome="rejected"}` | a publisher with a wrong secret, or a probe |

Alert on: ingest-lag p95, dead-letter count, source health, and consumer lag. Do
**not** alert on cache hit rate alone — it moves with traffic shape, and a
sudden climb is worth a look rather than a page.

---

## 5. Replaying the dead-letter queue safely

```bash
lr dlq                  # what failed, and why
# ... fix the cause ...
lr replay --limit 100   # put them back
lr status               # confirm the queue drained
```

Rules, in order of how much trouble ignoring them causes:

1. **Fix the cause first.** Replaying into the same bug re-parks everything,
   burns the attempt budget again, and buries the original errors under new
   ones.
2. **Read the errors before replaying.** `lr dlq` shows the error and the
   attempt count. If they are not all the same error, you have two bugs and
   replaying will fix one of them.
3. **Replay in batches** on a large DLQ. A replay of ten thousand events is ten
   thousand embeddings arriving at once, which is how the provider rate-limit
   that caused the original failure gets hit again.
4. **Expect the lag histogram to spike, and do not panic.** Replayed events keep
   their **original** `event_time`, so a four-hour-old event reports four hours
   of lag. That is the honest number — it is how long the user waited — and it
   is why a replay shows up as a bump in the p95 rather than being invisible.
5. **Check for duplicates afterwards.** Replay is at-least-once. Upsert-by-id
   makes a duplicate harmless *if* the document has a stable id; a webhook event
   with no `id` is content-addressed, so a re-delivered identical body also
   collapses. Different body, no id → two documents.

---

## 6. The right document ranks first but the answer quotes the old one

Look at the answer's `contradictions` array and at whether the older passage was
marked superseded.

* **A contradiction was detected**: a superseded statement can never lead, so if
  one did, that is a generation bug. Check `superseded_by` is set on the passage.
* **No contradiction was detected** but the documents do disagree: the detector
  needs all three of subject overlap, a time gap, and a polarity flip or changed
  figure. The usual miss is subject overlap — two chunks phrased differently
  about the same thing. Tag both documents with a shared `entity`, which boosts
  overlap by 0.25, or lower `contradiction.subject_overlap`.
* **A contradiction was detected that should not have been**: raise
  `contradiction.min_gap_seconds` (two reports moments apart are corroborating)
  or `contradiction.subject_overlap`.

---

## 7. A cached answer is stale

This should be impossible, so treat it as a bug and reproduce it:

```bash
lr ask "..."              # observe from_cache
lr ask "..." --no-cache   # does a fresh answer differ?
```

If the two differ, the cache served something its evidence no longer supports.
Check, in order:

1. **Did the document's revision actually change?** The revision is the source's
   ETag or the content hash. A source that edits a page without changing either
   is indistinguishable from a source that did not edit it.
2. **Is the store returning current revisions?** `revisions()` is what the
   validity check reads; a store that returns stale payloads breaks the cache.
3. **Are there multiple replicas?** The push invalidation is per-process, but
   the revision check on lookup is against the shared store and cannot miss. If
   a stale answer survived on one replica, the revision check is the thing that
   failed, not the push.

Turn the reproduction into a golden example with the stale text in
`must_not_contain` before you fix it.

---

## 8. Adding a live data source

### A pull source (polled)

```yaml
# configs/base.yaml
ingest:
  sources:
    - name: incident-api
      url: http://incidents.internal/api/current
      kind: events          # decides which half-life applies
      interval_seconds: 10
```

The endpoint must return a JSON object with at least `text`, and ideally `id`,
`title`, `published_at` and `entities`. Then:

1. `lr poll --times 2` — the first poll should report a change, the second none.
2. `lr status` — the source should be `healthy` with a recent success.
3. Check `liverag_poll_results{source="incident-api"}`: a healthy source shows
   `not_modified` or `unchanged` most polls and `changed` occasionally. All
   `changed` means the ETag or the content is unstable (a timestamp embedded in
   the page); all `not_modified` for ever means change detection is broken.
4. Pick the `kind` by asking "how long until this is half as interesting?" — §3.
5. Add two golden examples: one the new source should answer, and one a similar
   question that a *different* source should still answer.

### A push source (webhook)

Give the publisher the URL and the shared secret; they sign
`timestamp.body` with HMAC-SHA256 and send `x-liverag-timestamp` and
`x-liverag-signature`. `scripts/mock_publisher.py` is a working reference
implementation — point them at it rather than describing the scheme in prose.

Then check `liverag_webhook_events{outcome}`: `rejected` climbing means the
signature or the clock is wrong (the window is ±5 minutes by default).

### Either kind

* **Set a `reliability` weight** if the source is less trustworthy than the
  others: `freshness.reliability: {"unverified-feed": 0.6}`. It multiplies into
  the final score.
* **Never give a new source a `kind` it does not fit** to get a half-life you
  want. Add a kind instead; the config and the enum are both one line.

---

## 9. Deploying

```bash
docker compose up --build     # app + redis + qdrant
```

Checklist:

* `LIVE_ENV=prod`. It **refuses to start** with the development JWT secret, an
  unsigned webhook, or an in-memory bus or store. Do not work around it: the
  in-memory bus loses events on restart and is not shared between replicas.
* `LIVE_JWT_SECRET` and `LIVE_AUTH__WEBHOOK_SECRET` from a secret manager, ≥32
  bytes each. Rotate the webhook secret by accepting both for one window —
  which this implementation does *not* do yet; plan the rotation as a brief
  publisher outage or add multi-secret verification first.
* **Run the worker separately from the API**: `lr ingest` in one container,
  `lr serve` in another. That is the reason for the queue and the reason Qdrant
  runs in server mode.
* **Scale the worker by adding consumers**, not threads. The consumer group
  distributes; `bus.consumer` must be unique per process, or two workers claim
  the same name and `XAUTOCLAIM` fights itself.
* `bus.claim_idle_seconds` must exceed your p99 processing time. Too low and a
  slow embedding call is processed twice; too high and a crashed worker's
  backlog sits idle for that long.
* The rate limiter is **in-process**: N replicas allow N times the configured
  rate. Limit at the ingress for a real limit.
* `trace_exporter: otlp` needs the `otlp` extra. Missing, the service logs
  `otlp exporter requested but not installed` and runs without tracing rather
  than failing to start — check for that line after a deploy.

### Changing the embedding model

There is no online migration. Changing `embedding_model` or `embedding_dim`
invalidates every vector in the store. The procedure is: stand up a second
collection, re-ingest from source (not from the old index — the chunk text is
there, but the *timestamps* matter and re-deriving them from the index makes
every document look freshly published), switch `store.collection`, then drop the
old one.

---

## 10. Troubleshooting

| symptom | likely cause | check | fix |
|---|---|---|---|
| Webhook silently dropping events under load | the publisher is timing out and not retrying; or the body exceeds the limit | `liverag_webhook_events{outcome}`; look for `too_large` and `rejected` | the handler only queues — if it is slow, the bus is slow; raise `ingest.webhook_max_body_bytes` only if bodies are legitimately large |
| Poller missing a change because of a bad ETag | the server returns a constant or regenerated ETag | `liverag_poll_results{outcome="etag_unreliable"}` and the `etag_unreliable` log line | the content hash already caught it; restart the poller to clear the stored validator, and consider `if-modified-since` only for that source |
| Poller reports 304 for a change made in the same second | `Last-Modified` has one-second granularity | the request headers the connector sent | the connector sends only the strongest validator it holds (ETag *or* date, never both) — if a source has no ETag, it cannot distinguish sub-second edits |
| Cache serving stale data | a revision that did not change when the content did | `lr ask --no-cache` vs `lr ask`; `liverag_cache_events{outcome="invalidated"}` at zero | §7; if the source cannot produce a reliable revision, drop `cache.ttl_seconds` for that deployment |
| Consumer lag growing without bound | the worker is slower than the producers, or has stopped | `liverag_queue_depth` and `liverag_consumer_lag`; `liverag_ingest_stage_seconds{stage}` | add worker replicas with distinct `bus.consumer` names; if `stage="embed"` dominates, the embedding provider is the bottleneck |
| Ingestion lag p95 spikes after a deploy | replayed dead letters carrying their original `event_time` | `lr dlq` before the deploy; the spike's shape (a step, not a ramp) | expected — §5.4 |
| Every answer flagged stale | a global age ceiling is set, or `stale_after_hours` is too tight | `lr ask` on a reference question; `freshness.warn_evidence_older_than_hours` | leave the global ceiling at 0 and use per-kind thresholds |
| Nothing is ever flagged stale | thresholds far too loose, or nothing old is being retrieved | the freshness panel; `liverag_stale_answers` at zero with an old corpus | lower `stale_after_hours` for the kind in question |
| A document answers with text the source deleted | orphan chunks from a document that shrank | search the index for the deleted phrase; compare chunk count to the source | re-publish the document (upsert removes orphans); if it recurs, `changed_chunks` is not returning deletions |
| A document looks permanently "new" on the dashboard | it is being re-ingested unchanged, resetting `ingested_at` | `liverag_ingest_events{outcome="unchanged"}` should be climbing and is not | the fingerprint is unstable — usually a timestamp embedded in the page body |
| Two workers processing the same event | duplicate `bus.consumer` names, or `claim_idle_seconds` below p99 processing time | the worker configuration | give each process a unique consumer name; raise the idle window |
| Queue depth reported as enormous while healthy | reading `XLEN` instead of consumer-group lag | `XINFO GROUPS <stream>` | already fixed here; if you add a bus implementation, report *lag* |
| `prod` will not start | development secret, unsigned webhook, or memory bus/store | the startup error names the setting, never the value | set the secrets; use redis + qdrant |
| Empty index, no error, in a container | a relative path resolved against the working directory | `lr status` shows `0 chunks` | set `LIVE_REPO_ROOT`, or use absolute paths |
| Tracing silently absent | the `otlp` extra is not installed | `otlp exporter requested but not installed` in the logs | `pip install '.[otlp]'` |

---

## 11. Known gaps

`R06` ("Who is paged when the ingestion backlog grows?") is measured, reported
and excluded from the gate. The right document leads, the right passage is
cited, the staleness flag is right — but the extractive generator returns only
the first sentence and drops the one naming the platform team. Both sentences
match the question's stem for "paging"/"paged"; the first also matches
"ingestion" and "backlog", so it scores higher and the second falls below the
relative cut-off.

Lowering the cut-off was tried and rejected: it lengthens every other answer
with marginal sentences, costing `answer_relevancy` across the whole set to gain
one example. The real fix is entity-aware selection for "who" questions, which
is a generator concern rather than a freshness one.

**If you add a known gap it needs three things**: the `known_gap: true` flag, a
comment saying what was tried and why it was rejected, and a line here. A known
gap with no explanation is an excuse.

---

## 12. Runbook: "the assistant gave a stale answer"

1. Reproduce: `lr ask "<question>"` and note `from_cache`.
2. `lr ask "<question>" --no-cache`. If it differs → §7. If it is the same →
   continue.
3. `lr explain "<question>"`. Is the current document present? → §2 if not.
4. Is it present but ranked below the stale one, with `moved` at 0? → §3.
5. Is it ranked first while the answer quotes the old one? → §6.
6. **Write the golden example before fixing anything**, with the stale text in
   `must_not_contain`. It is how you find out whether the fix works, and how you
   find out later if it comes back.
7. Fix the earliest wrong step.
8. `lr eval`. If another example broke, you have traded one failure for another
   — decide which you would rather have, and say so in the commit.
9. `lr eval --update-baseline`, and commit the baseline with the fix.
