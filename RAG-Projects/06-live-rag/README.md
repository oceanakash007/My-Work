# liverag — RAG over data that is still changing

A retrieval system whose corpus is never finished. Events arrive on a queue and
become queryable in milliseconds; ranking prefers newer information over older
information that merely matches better; an answer that rests on something the
source has since reversed says so; and a cached answer cannot outlive the data
it was built from.

Three things make it different from a RAG pipeline that indexes once:

* **Event-driven incremental indexing.** A webhook and a polling connector feed
  a bus; a worker chunks, embeds and **upserts** — never a full re-index for one
  new item, never an orphan left behind when a document shrinks. Ingestion lag,
  from the source's own timestamp to queryable, is a first-class metric.
* **Time-decayed ranking.** `final = similarity × recency × reliability`, with
  an exponential decay whose half-life is configured **per source kind** — six
  hours for breaking news, two weeks for a wiki page. A slightly-less-similar
  but much newer chunk wins; an irrelevant but fresh one still does not.
* **Staleness-aware caching.** Answers are cached against the *evidence* they
  used, and an entry dies the moment any chunk it cited changes revision or
  disappears.

Everything below runs offline: no API key, no broker, no external services.

```
 webhook ─┐                                    ┌─ /ask          (JSON)
          ├─▶ bus ─▶ worker ─▶ chunk ─▶ embed ─▶│
 poller ──┘   (DLQ)            │       upsert   └─ /ask/stream  (SSE)
                               │          │
                          retry+backoff   ▼
                                     vector store ─▶ freshness re-rank
                                                  ─▶ contradiction check
                                                  ─▶ staleness flag
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

lr demo          # the whole live-update story in one process
lr freshness     # what the decay policy actually does
lr status        # sources, queue, cache, index
lr eval          # the golden set and its gate
```

or with the API and the dashboard:

```bash
lr serve &                                   # :8000, including /dashboard
export LIVE_AUTH__WEBHOOK_SECRET=$(python -c "import secrets;print(secrets.token_urlsafe(48))")
python scripts/mock_wiki_server.py &         # a pollable "internal wiki"
```

Full stack with Redis Streams and Qdrant:

```bash
docker compose up --build
```

---

## The live demo, as it actually runs

This is `lr demo`, unedited apart from trimming. It publishes an event that
reverses an indexed fact and queries again immediately.

**1. Ask, before anything changes**

> The Helios rollout is paused pending a review of the reconciliation errors
> found in the first cohort. **[wiki-helios § Status]**

**2. Ask again — served from cache** — `from_cache=True · 0.4ms`

**3. Publish breaking news that reverses it**

```
queryable 1ms after publish (event timestamp 2026-09-17T09:17:00+00:00)
```

**4. Ask again — the cache is gone and the answer changed**

> The Helios billing migration **has resumed** after the reconciliation review
> completed. **[news-helios-resume#0]** Questions go to #helios in Slack.
> **[wiki-helios § Owner]**
>
> This changed recently: `news-helios-resume#0` (published 09:17) supersedes
> `wiki-helios § Status` (published 2026-09-14 09:17) — `['paus']` became
> `['resum']`.

`from_cache=False` — the cached entry cited a chunk that has since changed.

**5. Why it ranked that way**

```
#1 (similarity #1) wiki-helios § Status   age=72.0h sim=0.472 recency=0.869 final=0.4101
#2 (similarity #2) news-helios-resume#0   age= 0.0h sim=0.361 recency=1.000 final=0.3608
```

Note what this says honestly: the three-day-old wiki page still ranks first,
because a wiki's half-life is two weeks and 72 hours barely decays it. Recency
is a *tiebreaker between plausible answers*, not an override — so the reversal
is handled by **supersession**, not by brute-forcing the ranking. The
contradiction detector marks the wiki passage superseded, and a superseded
statement can never lead an answer. Where the two documents are the same kind —
two news items, say — the decay does dominate, and `lr explain` shows the
`moved` column changing.

**6. A source goes down**

> Customer support is reachable at support@example.com … **[wiki-support § Email]**
>
> Note: These sources are currently unavailable, so newer information may exist
> that this answer does not include: internal-wiki.

Still answering from last-known-good data, with the unavailable source named.

The same story over HTTP, with a real signed webhook:

```bash
lr serve &
export LIVE_AUTH__WEBHOOK_SECRET=...            # the receiver refuses unsigned events
python scripts/mock_publisher.py --breaking      # publishes, signed
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"what is the status of the Helios rollout"}' | jq -r .answer.answer
```

---

## The decay function

```
recency(age) = floor + (1 - floor) · 2^(-age / half_life)
```

| kind | half-life | weight 0.5 after | weight 0.1 after | why |
|---|---|---|---|---|
| events | 2 h | 1.9 h | 6.4 h | an alert describes a *current* state |
| news | 6 h | 5.7 h | 19.1 h | a story is substantially superseded within a working day |
| wiki | 14 d | 13.3 d | 44.5 d | edited when something changes, not on a schedule |
| reference | 180 d | 171 d | 572 d | policies and contracts; the floor does the work |

Two properties worth knowing before tuning it (`docs/ARCHITECTURE.md` has the
derivations, `docs/OPERATIONS.md` §3 has the procedure):

* **the floor is load-bearing.** Without it, old-but-still-true content decays
  to zero and "what is our support email?" becomes unanswerable because the
  wiki page is two years old;
* **the terms multiply, they do not add.** A weighted sum lets today's
  cafeteria menu outrank the answer; a product cannot, because an irrelevant
  chunk scores near zero on similarity and no amount of freshness rescues it.

`lr freshness` prints this table for your configuration. `lr explain "..."`
prints both rankings side by side, with a `moved` column.

---

## Safety and trust boundaries

The write path and the read path authenticate differently, on purpose.

| surface | authentication | why |
|---|---|---|
| `/ask`, `/ask/stream` | JWT bearer, audience- and expiry-checked | a user holding a token |
| `/webhook` | HMAC-SHA256 over `timestamp.body`, constant-time, ±5 min window | a publisher holding a shared secret |

A leaked query token must not grant write access to a search index — and in a
live system a forged write is worse than in a static one, because it arrives
with a fresh timestamp and freshness ranking promotes it above the truth. The
webhook **fails closed**: with no secret configured it refuses everything, and
`prod` refuses to start in that state.

---

## Evaluation

`lr eval` ingests a 15-document corpus through the real bus and worker, then
runs 32 labelled examples. Alongside the familiar RAG metrics it measures four
things a time-blind evaluation cannot see:

* **freshness accuracy** — does the answer *lead* with the current statement;
* **freshness gain** — on the examples where similarity ranking and freshness
  ranking disagree, how often does freshness get it right *and* similarity-only
  not. If this is zero, the decay function is decoration;
* **contradiction recall** — of the labelled reversals, how many are surfaced;
* **staleness flagging** — asserted in *both* directions, because a warning
  that fires on good answers is one users learn to skip.

Current numbers (committed in `eval_baseline.json`):

| metric | value | | metric | value |
|---|---|---|---|---|
| freshness accuracy | 1.000 | | correctness | 1.000 |
| freshness gain | 0.667 | | faithfulness | 1.000 |
| contradiction recall | 1.000 | | citation coverage | 1.000 |
| staleness flagging | 1.000 | | citation precision | 0.984 |
| answer relevancy | 0.757 | | p95 ingest lag | 0.007 s |

One example (`R06`) is a **known gap**: measured, reported, excluded from the
gate, and explained where it lives. It is not tuned away, because the change
that would fix it costs answer quality across the whole set.

---

## Configuration

Layered YAML — `configs/base.yaml` then `configs/<env>.yaml` — with every key
overridable from the environment using `LIVE_` and `__` for nesting:

```bash
LIVE_ENV=prod LIVE_FRESHNESS__HALF_LIFE_HOURS='{"news":1,"events":0.5,"wiki":48,"reference":720}' lr serve
```

The YAML is the *lowest*-priority source, deliberately: pydantic-settings ranks
init keyword arguments above environment variables, so loading it the obvious
way makes every key in `base.yaml` impossible to override.

`prod` refuses to start with the development JWT secret, an unsigned webhook,
or an in-memory bus or store — the last because events would be lost on restart
and not shared between replicas, which is the whole reason the queue exists.

---

## Where to read next

* **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — event-driven ingestion
  versus batch re-indexing, the decay maths and the curve per source kind, why
  Redis Streams rather than Kafka and where that line is, the
  contradiction-detection design, and a Mermaid diagram putting the ingestion
  path and the query path on one timeline.
* **[docs/OPERATIONS.md](docs/OPERATIONS.md)** — adding a live source, tuning
  half-lives from observed change frequency, reading the freshness panel and
  what to do when it skews stale, replaying the dead-letter queue safely, and a
  troubleshooting table.
* **[CONTRIBUTING.md](CONTRIBUTING.md)** — the checks, and what a change to
  ingestion or ranking has to come with.

## Licence

MIT. See [LICENSE](LICENSE).
