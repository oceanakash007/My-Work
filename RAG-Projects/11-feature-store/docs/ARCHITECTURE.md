# Architecture

Why this system is shaped the way it is. The README shows what it does; this is
the reasoning, including the parts that were wrong first.

---

## 1. The three conditions

A feature read answers: *for entity E at instant T, what was the value of F?* Three
conditions have to hold at once, and only the first is obvious.

```
  event_time   <= T                the thing had happened
  created_time <= T                we could have known it
  T - event_time <= ttl            it had not expired
```

**Condition 1** is what every tutorial implements. It is necessary and nowhere near
sufficient.

**Condition 2** is the one that matters. `event_time` is when something happened;
`created_time` is when this system could first have known it happened. For a
stream-computed feature they coincide. For anything computed by a batch job they do
not, and the gap is the job's latency: a merchant risk score *for* the first of the
month, written by a job that runs on the fourth, did not exist on the second.

Joined on event time alone, every training example dated the second contains a
number from the fourth. The model learns to lean on it. Offline metrics improve.
Production — where today's score genuinely does not exist yet — gets something
else. `scripts/leakage_demo.py` measures exactly this: the leaking pipeline's own
offline number overstates what its model can do by 0.078 AUC on identical rows.

**Condition 3** is not staleness handling, it is correctness. A "7-day transaction
count" from eleven months ago is not a stale 7-day count; it is not a 7-day count.
A TTL turns that into a null, and a null is a fact the model can be told about.

Among the rows satisfying all three, the answer is the one with the greatest
`event_time`, and among *those* the greatest `created_time`. The second half of
that tie-break is [the restatement rule](#3-restatements).

## 2. Why not `merge_asof`

`pandas.merge_asof` joins on one ordered key. The condition above is a filter on two
timestamps followed by an ordered pick, and expressing it as a single `merge_asof`
requires pre-filtering the feature frame per spine row — which is the loop
`merge_asof` exists to avoid.

`offline/asof.py` sorts each entity's history once, then uses `searchsorted` per
spine row: O(n log n) to sort, O(log n) per lookup, no Python loop over feature
rows. The second reason is legibility. The three conditions appear as three
conditions in `_pick`, which is a function a reviewer can check. A clever single-pass
join that produced the same numbers would be a function nobody could check, in the
one place in this system where being checkable matters most.

## 3. Restatements

Two rows can describe the same moment and disagree, because the second is a
correction. `merchant_risk` has exactly this: the score for 8 March, written on the
11th, and rewritten on the 17th.

```
event_time   created_time   value
2026-03-08   2026-03-11     0.0299    the first estimate
2026-03-08   2026-03-17     0.66      the correction
```

A read at 03:00 on the 17th must return 0.0299. A read at 12:00 must return 0.66.
Same event, two answers, both right — because a different amount was knowable.
This is what the `(event_time, created_time)` tie-break buys, and it is why the
first estimate is *not* overwritten in the source: overwriting it would make every
training set built before the correction unreproducible.

For the correction to be *observable* the pipeline also has to stall. With a row
every day, the correction to the 8th can never be the newest knowable row — the
rows for the 12th and 13th arrive first and supersede it. So the dataset gives that
merchant an eight-day outage, which is both what a stalled job looks like and the
only arrangement in which the case can be tested at all.

## 4. Three kinds of missing

All three arrive in a training set as nulls. They mean different things, they go to
different people, and collapsing them into one "null rate" loses the only
actionable part:

| | meaning | who fixes it |
|---|---|---|
| **absent** | the entity has no rows at all | nobody; it is new |
| **expired** | rows arrived, the newest is past the TTL | the job's *cadence* |
| **unknowable** | a row in range exists but has not arrived | the job's *latency* |

Where the last two overlap — a row inside the TTL window that has not arrived, and
an arrived row that has expired — the row counts as **unknowable**. Both labels are
true; latency is the cause and the pipeline is the remedy. The rule is written down
in `TrainingSet.unknowable_rate` and in `_pick` because the alternative is that it
gets decided by the order of two `if`s and nobody knows it was decided at all.

This distinction was not in the first design. It arrived when the join and an
independently-written check disagreed about two rows in the golden set: the join
said unknowable, the check said expired. Neither was wrong — the taxonomy was
underspecified.

## 5. The audit

`asof_join(..., refuse_leakage=True)` re-checks every attached value against the
three conditions and raises `LeakageError` on a violation.

This looks redundant, because the query just applied those conditions. The failure
it guards against is not "the conditions are wrong" — it is *"someone changed the
index arithmetic and every test still passed, because every test used well-behaved
data"*. The audit is written against the **output**, vectorised, sharing no code
with the selection, so a bug cannot satisfy both.

It raises rather than warns. A warning in a training pipeline is a line in a log
nobody reads, and the artefact it produces — a model with an impossible feature —
outlives the log by months.

The gate's `leakage_rate` is measured separately, from the training set's contents
against the source. So switching `refuse_leakage` off silences the audit and *not*
the measurement, which is what stops the switch being a way to make a broken build
green.

## 6. Contradictions are refused, not resolved

Two rows agreeing on the entity, the event time *and* the creation time, but
disagreeing on a value, are refused. There is no honest tie-break:

* by file order — a compaction job that rewrites a partition silently changes a
  training set;
* by the larger value — a rule invented rather than read from the data.

So the join says what disagrees and stops. Exact duplicates, identical in every
column, are harmless and one is dropped.

This came from a test. It was written to assert the join was deterministic under row
reordering; it failed; and the fix was not a cleverer tie-break.

## 7. Materialisation: one query, two callers

```mermaid
flowchart TB
    SRC[("parquet sources<br/>event_time + created_time")]
    JOIN["asof_join()<br/>the three conditions"]
    SPINE["spine<br/>(entity, as_of, label)"]
    TS["training set<br/>+ versions, + 3 null rates"]
    NOW["spine of (every key, now)"]
    ON[("online store<br/>latest value per entity")]
    SERVE["serving<br/>freshness · PII scope · fallback"]
    SKEW{"skew check"}

    SRC --> JOIN
    SPINE --> JOIN --> TS
    NOW --> JOIN
    JOIN -->|"materialise"| ON --> SERVE
    TS -.->|"compared by"| SKEW
    SERVE -.-> SKEW
```

Materialisation is the same `asof_join`, with `as_of` set to the materialisation
instant. The tempting alternative —
`GROUP BY entity ORDER BY event_time DESC LIMIT 1` against the source — is shorter,
faster, and wrong in a way that takes months to find: it publishes a row as soon as
it lands, which is right for *now* and different from what the training join
produced for that same instant. The model is then trained on one distribution and
served another, and the only symptom is that it performs slightly worse than
promised.

One query with two callers cannot drift. Two queries always do.

**The online store never moves a value backwards.** A write carrying an older
`created_time` than the stored one is skipped, and the count is reported. That makes
a late backfill safe — it cannot undo tonight's job — and it makes asking "what
would serving have held on the 9th?" impossible without clearing the view first.
`clear_view` exists for exactly that, is used by the evaluation harness, and is not
a production operation.

## 8. Freshness is per view, and measured from the event

A single staleness window cannot serve two pipelines. `customer_profile` is written
in-stream: anything over an hour old means the writer has stopped. `merchant_risk`
is *inherently* three days behind: a twelve-hour window would flag every correctly
served value, and a flag that is always on is a flag nobody reads. So the SLA is a
per-view declaration, falling back to the global setting.

The SLA is deliberately **not** part of a view's version hash. It changes what
serving *reports* about a value, not which value the join returns, so it must not
invalidate a training set — and a version that churns on an SLA tweak is a version
people stop reading.

Age is measured from `event_time`, never from the write. A pipeline that rewrites
the same number every night would otherwise look permanently healthy.

## 9. Versioning

A view's version is `name@hash`, where the hash covers everything that changes the
*meaning* of its columns: the source, the timestamp columns, the feature names,
their types, their defaults, and the TTL. Not the owner, the description or the
tags — a feature's meaning does not change when someone fixes a typo, and a version
that churns on prose is a version nobody trusts.

Every training set records the versions it was built from. That is the question
asked when a model misbehaves in production, and it cannot be answered
retrospectively.

## 10. What the skew check cannot see

`fstore.skew` computes a view's values offline and online for the same instant and
compares them. It catches a materialisation that published the wrong column, a type
coerced on one path only, a float rounded differently, a null replaced by a default
on one side, a view re-defined offline but never re-materialised, and a value
overwritten by a late backfill.

It **cannot** catch a wrong point-in-time query. Both paths call the same join —
deliberately, because that is what keeps them equal — so a bug in the join produces
two identical wrong answers and a clean report.

This is stated in `skew.py` itself, not only here, because a clean skew report is
exactly the artefact somebody will cite as proof that the store is correct. What
checks the join is the golden set, whose expected values were derived from the
generator by hand and confirmed with an independently written filter.

## 11. Security

* **JWT with the algorithm from configuration.** A verifier that reads `alg` from
  the token accepts `none`, and accepts HS256 signed with the public half of an
  RS256 pair. Both are total bypasses that look like working code.
* **`exp` required**, not merely verified when present. Audience and issuer checked,
  so a token minted by another service sharing the key is refused here.
* **PII-derived features are withheld without the scope** — absent and *listed as
  withheld*, never blanked to zero. A zero looks like data. The flag is declared
  per feature, because inferring it wrongly in the permissive direction is a breach
  and inferring it wrongly in the strict direction is a column nobody can use.
* **Rate limiting is per principal, in memory, and therefore per process.** Behind
  four replicas the effective limit is four times the number configured. Stated
  rather than hidden: it protects a process from one runaway caller and is useless
  as a billing control, and conflating the two is how a limit gets trusted for
  something it cannot do.
* **`prod` refuses to start** with the development signing secret, with
  `strict_bitemporal` off, with `refuse_leakage` off, or with PII redaction off.
  Each of those is a setting somebody turns off to make a pipeline run, and each
  silently removes a property this store exists to provide.

## 12. Where this design stops working

Said plainly, because every one of these is a reason to replace a component rather
than a reason not to start here.

**SQLite is not an online store.** It is a correct one with the right semantics and
the wrong performance envelope: one process, local disk, no replication. A serving
tier needs Redis or DynamoDB behind the same four methods.

**The whole source is read into memory.** Fine for the millions of rows a single
machine holds; not fine for a year of event-level data. The replacement is a warehouse
that can express the three conditions in SQL — and expressing them there, rather
than approximating them, is the part to get right.

**There are no transformations.** Features are columns that already exist in a
source. A real store computes aggregates, and the moment it does, the aggregate's
*definition* has to be versioned and applied identically offline and online — which
is the same problem as this repository's, one level up.

**There is no entity-level access control.** Scopes gate features, not rows. A
multi-tenant deployment needs row filtering, and bolting it onto serving alone
leaves the training path open.

**The audit log is a metrics counter, not a trail.** `fstore_leakage_refused_total`
says a build was refused; it does not say which build, by whom, or with what spine.
A regulated deployment needs an append-only record.
