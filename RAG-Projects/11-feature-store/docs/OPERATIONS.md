# Operations

What to do, in the order you will need to do it.

---

## 1. Adding a feature view

1. **Add the source.** Parquet or CSV, with an event-time column *and* a
   creation-time column. If the source genuinely has no creation time — a
   stream-computed feature — say so by name (`created_time_column`) and make sure
   the column exists anyway, even if it equals the event time. Do not reach for
   `strict_bitemporal: false`; see §2.

2. **Declare it in `src/fstore/features.yaml`.** Name, entity, source, features
   with types, an owner. Data, not code: it can be reviewed in a diff and read by a
   process that has not imported the transformation logic.

3. **Choose the TTL from the pipeline's cadence, not from a round number.** §3.

4. **Choose the freshness SLA from what the pipeline can achieve.** §4.

5. **Mark the PII-derived features.** Per feature, explicitly. A feature computed
   from personal data is PII-derived even when the value itself looks coarse —
   `home_region` in the shipped registry is a region derived from an address.

6. **Add golden cases.** At least two point-in-time cases at different instants
   (one alone can pass by coincidence: a join returning a constant satisfies it), a
   null-accounting case, and a skew case. `CONTRIBUTING.md` has the details.

7. **Materialise and check for skew** before anyone builds a training set from it:

   ```bash
   fsctl materialise --view your_view
   fsctl skew your_view
   ```

## 2. The two settings that must stay on

`offline.strict_bitemporal` and `offline.refuse_leakage`. Both default to true and
`prod` refuses to start without them.

`strict_bitemporal: false` means "read a source with no creation time as though
every value were knowable the instant it happened". That is true for a streaming
feature and false for every batch job, and when it is false the consequence is the
failure this whole system exists to prevent. The honest way to use it is for one
source you have checked, with the reason in the commit message — not as a global
default to get a pipeline running.

`refuse_leakage: false` silences the audit. The evaluation harness's leakage metric
is measured from the output and keeps working, so the gate still catches it — which
is the design, and not a reason to switch it off.

## 3. Choosing a TTL

A TTL is an assertion about **how long a value stays true**. Derive it:

```
ttl  >=  the job's cadence  +  the job's latency  +  one failed run
```

Worked from the shipped registry:

| view | cadence | latency | TTL | why |
|---|---|---|---|---|
| `customer_txn_7d` | nightly | 2h | **8d** | A 7-day aggregate. Exactly 7d would expire every value in the hours between the window closing and the job landing, so a *correct* pipeline would produce nulls. 8d leaves one day of slack and no more. A month would hide a pipeline that had stopped. |
| `merchant_risk` | daily | 3d | **10d** | Anything under 4d would report every value as expired, because the newest possible value is three days old by construction. 10d tolerates a weekend plus one failed run. |
| `customer_profile` | in-stream | 0 | **none** | A home region does not expire. A TTL here would turn a long-standing customer into a null. |

**A TTL that is too long is worse than one that is too short.** Too short shows up
immediately as nulls in a training set. Too long shows up as a model quietly trained
on a feature that stopped updating in March.

## 4. Choosing a freshness SLA

The SLA is what serving *reports*, and it is a different number from the TTL: the
TTL decides whether a value is usable at all, the SLA decides whether to worry about
it.

```
sla  ~=  the job's cadence  +  the job's latency  +  a little slack
```

| view | SLA | why |
|---|---|---|
| `customer_profile` | 1h | Written in-stream. Anything older means the writer has stopped, so the flag is a signal rather than the normal state. |
| `customer_txn_7d` | 30h | The nightly job lands at 02:00, so a value is at most ~26h old when the next run is due. 30h leaves slack without hiding a run that failed entirely. |
| `merchant_risk` | 4d | Three days behind by design. A twelve-hour window would flag every correctly served value, and a flag that is always on is a flag nobody reads. |

Changing an SLA does **not** change a view's version, deliberately: it changes what
is reported about a value, not which value the join returns.

## 5. Interpreting a training set's null rates

```
 feature                        null   expired  unknowable
 merchant_risk:risk_score       0.089    0.000       0.089
 customer_txn_7d:txn_count_7d   0.072    0.014       0.000
```

Read the second and third columns first.

* **unknowable > 0** — the pipeline is *late*. In the example above, 8.9% of rows
  have no risk score and every one of them is unknowable: one merchant's job is
  forty days behind a ten-day TTL, so its column can never be used at all. Someone
  should be told, and the answer is not a longer TTL.
* **expired > 0** — the pipeline's *cadence* has slipped, or the TTL is too tight.
  1.4% here is one dormant customer, which is the honest answer.
* **null with both at zero** — the entities are new. Nothing to fix.

**A rate that suddenly drops to zero is as suspicious as one that rises.** It
usually means a default has started standing in for a missing value, and a default
converts "we have never seen this customer" into "this customer has zero
transactions" — different facts, and the model can learn from only one of them.

## 6. When skew appears

`fsctl skew <view>` reports a mismatch. In order of likelihood:

1. **The view was re-materialised at an earlier instant.** The online store refuses
   to move a value backwards, so a backfill leaves the newer value in place. Check
   `skipped_older_total` in `fsctl status`. This is correct behaviour; if you
   genuinely need the earlier state, `clear_view` then materialise.
2. **The view's definition changed and it was never re-materialised.** Compare
   `view_version` in `fsctl status` against `fsctl describe`.
3. **A type is being coerced on one path only.** The offline and online paths share
   `ValueType.coerce`, so this means something is bypassing it.
4. **The source changed after materialisation.** Re-materialise and re-check.

What skew **cannot** tell you is whether the join is right: both paths call it. If
you suspect the join, the golden set is the instrument — add a case with a value you
have worked out by hand.

## 7. When the gate fails

| symptom | meaning |
|---|---|
| exit 2, "does not match the dataset" | `data/` is not what the golden set was written against. Run `python scripts/make_dataset.py`, or re-derive the expectations if the change was deliberate. Not a failing gate — an unscorable one. |
| `leakage_rate > 0` | A training set contains a value that had not arrived. Stop and find out why before anything is retrained. |
| `point_in_time_correctness < 1` | A value at an instant is not what the dataset says. The failure message names the case. |
| `restatement_correctness < 1` | The `(event_time, created_time)` tie-break is not doing its job. |
| `skew_rate > 0` | §6. |
| `freshness_accuracy < 1` | A served value is labelled wrongly. People act on that flag, so it is gated at 1.0. |
| `null_accounting < 1` | The three-way null breakdown has moved. Usually a default has appeared, or a TTL changed. |
| "no cases exercised this metric" | A whole section of the golden set has been deleted or renamed. The gate would otherwise pass on an empty set. |

## 8. Running the leakage demonstration

```bash
python scripts/leakage_demo.py
```

CI runs it, and it asserts rather than prints: the leaking pipeline must still look
better on its own terms, must buy no real advantage, and its own number must
overstate what it can do by more than 0.05 AUC. If it fails, the *dataset* has
drifted and the README's central claim is stale — fix the claim or the dataset, and
do not delete the assertion.

## 9. Backfilling

A backfill is a materialisation at an earlier instant, and the store will refuse
most of it — by design. The question to answer first is *which* you want:

* **"Publish rows that arrived late, without undoing newer ones."** Just run
  `fsctl materialise`. The guard does the right thing and reports what it skipped.
* **"Reconstruct what serving held at an earlier instant."** `clear_view`, then
  materialise at that instant. Never in production while serving reads it.
* **"Rebuild a training set from last March."** No materialisation at all —
  training reads the sources directly and the point-in-time join already answers
  for any instant. That is the whole point of keeping the history offline.

## 10. Scaling out

The order these become the bottleneck, roughly:

1. **SQLite → Redis/DynamoDB**, behind the four methods of `OnlineStore`. The
   semantics that must survive: one row per (view, key), both timestamps stored, and
   the refusal to move a value backwards.
2. **In-memory sources → a warehouse**, expressing the three conditions in SQL. Get
   the `created_time <= as_of` predicate right before optimising anything.
3. **Materialisation → a scheduler**, one job per view, on the view's own cadence.
   Keep it out of the serving process: a serving tier whose p99 depends on a cron
   schedule is a serving tier with an unexplainable p99.

## 11. Metrics worth alerting on

| query | means |
|---|---|
| `increase(fstore_leakage_refused_total[1h]) > 0` | A build produced an unknowable value. Page. |
| stale share per view (see `docs/examples/prometheus.yml`) | A pipeline is late. Alert per view — the threshold for a 4-day SLA is not the one for a 1-hour SLA. |
| `increase(fstore_skew_mismatches_total[1d]) > 0` | The two paths disagree. Not urgent at 3am, urgent by morning. |
| `max_over_time(fstore_online_breaker_open[5m]) > 0` | Serving is on the offline fallback: correct, and orders of magnitude slower. |
| `fstore_online_oldest_seconds` per view | The oldest value in the store. Rising while the job "succeeds" means it is writing a subset. |

## 12. Troubleshooting

| symptom | likely cause | what to do |
|---|---|---|
| A feature is null for every row of a training set | The source has no rows within the TTL for those instants, or the pipeline's latency exceeds the TTL | `fsctl explain <ref> <key> --at <instant>` shows every candidate and why each was rejected |
| `explain` shows a row as "had not arrived yet" that you expected to be used | Working as intended — that is the whole point | Check the job's landing time; if the latency is structural, the TTL and the SLA both need to reflect it |
| "no timezone" on a source | A naive timestamp | Store UTC, tz-aware. Two naive timestamps from different sources compare successfully and wrongly |
| "share an entity, an event time and a creation time while disagreeing" | Two contradicting statements about one moment | Deduplicate at the source, or give the rows distinct creation times. There is no reproducible tie-break |
| `strict_bitemporal` error on a new source | No creation-time column | Add it. Only turn the setting off for a source you have checked is stream-computed |
| Serving returns `missing` for a key that exists offline | Nothing knowable at the materialisation instant, so nothing was published | Deliberate: publishing a null would overwrite a good value, and downstream cannot tell that from a new entity |
| Every value in a view reads `stale` | The view's SLA is shorter than its pipeline's latency | §4. Do not "fix" it by widening the global setting |
| `fsctl health` exits 1 | A view is outside its SLA | Expected against the sample dataset, whose instants are historical. In a live deployment, it means what it says |
| A skew check reports every key | The view was materialised at a different instant from the one being compared | §6, item 1 |
| `fsctl eval` exits 2 | The dataset does not match the golden set | §7 |
| A correction is not visible after it arrived | The read is before the correction's `created_time`, or the view was never re-materialised | `explain` at both instants; serving needs a re-materialisation, training does not |
