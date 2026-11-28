# Operations

Running the pipeline, choosing the numbers, and reading what it tells you. The README is the
argument and `docs/ARCHITECTURE.md` is the arithmetic; this is the runbook.

---

## 1. The loop

```bash
lq status                                      # the corpus, and the bar that will be applied
lq batch --task triage --guideline v1          # ship, hold or reject
lq annotators --task triage --guideline v1     # who is doing the work
lq queue --task triage --guideline v1          # what to fix first
lq gold --task triage --guideline v1 --out gold.jsonl   # write the dataset
```

`--guideline` is omitted at your peril and not by default: leaving it out means "whatever the log
holds", which is used when that is one version and **refused** when it is more. A default of `v1`
would have scored one version of a two-version log silently.

`lq batch` exits 1 on a rejected batch and 0 otherwise, so it drops into a pipeline step directly.

---

## 2. Choosing the numbers

### `min_alpha` — the agreement floor

The number to argue about, and not the number to lower when a batch fails.

Krippendorff's own guidance: **0.8** for firm conclusions, **0.667** as the lowest defensible floor
for tentative ones. This repository ships 0.667 in `base.yaml` and 0.8 in `prod.yaml`, and `prod`
refuses to start below 0.4 — under that the floor cannot fail a batch, which is the same as having no
quality bar.

What the floor costs is worth seeing before you pick one. These are the coefficients that *correct*
annotator behaviour produces, from `scripts/prevalence_demo.py`:

| annotators' accuracy | balanced task | 90% one class | 95% one class |
|---|---|---|---|
| 95% | 0.82 | 0.64 | 0.44 |
| 90% | 0.64 | — | — |
| 75% | 0.25 | — | — |

Two annotators who each get 90% of items right on a balanced binary task score **0.64** — below the
0.667 floor. That is not the coefficient being harsh; it is what 90% accuracy is worth as evidence.
If your task is lopsided and your annotators are good, you will sit under the floor, and the fixes
are: resample the pool towards the rare class, measure on the stratum where the decision is actually
made, or merge labels that nobody can reliably separate. Lowering the floor is not a fix, it is a
decision to stop measuring.

### `require_interval` — gate on the evidence, not the estimate

On by default, and `prod` refuses to start with it off. A batch at alpha 0.71 whose 95% interval is
[0.52, 0.86] has not demonstrated 0.667; the point estimate is not the evidence.

Interval width is roughly `±1/√items`, so:

| items | typical 95% width |
|---|---|
| 30 | ±0.15 |
| 120 | ±0.09 |
| 500 | ±0.045 |
| 2000 | ±0.02 |

If you need to clear a 0.667 floor on the lower bound, aim for a point estimate of about
`floor + width`. A thirty-item pilot cannot demonstrate anything at this floor, and
`INTERVAL_TOO_WIDE` is the verdict that says so.

### `min_annotations_per_item` and `min_coverage`

Three, not two. Two annotators who disagree give you no way to resolve it, so a two-way pipeline
either sends every disagreement to a human (expensive) or promotes a coin flip (worse). Coverage is
the share of items that reached that number — 95% by default, 98% in prod — because items below it
have no measured agreement whatever the coefficient over the rest says.

### `min_majority_support` and `max_unresolved_share`

Support is the share of the (possibly weighted) vote the leading label needs: 0.6 by default, 0.67 in
prod, strictly above 0.5 always. Lowering it buys a nicer-looking dataset — fewer unresolved items,
more gold labels, the same annotations — which is exactly why it is in a config file with a comment
on it. It never resolves a tie.

`max_unresolved_share` (15%) is **not zero**, deliberately. Zero means forcing a label onto every
ambiguous item. A large share is the signal the threshold exists to raise: the guideline is
ambiguous, and `lq queue` shows you where.

### The spam thresholds

| setting | default | what it does |
|---|---|---|
| `min_items_to_judge` | 20 | below this an annotator is not judged at all |
| `max_label_entropy_bits` | 0.35 | "nearly one label"; only acts with the speed check |
| `min_seconds_ratio` | 0.35 | "unusually fast", relative to the median on the same task |
| `min_honeypot_accuracy` | 0.6 | below this, with ≥5 honeypots, suspends |
| `no_signal_kappa` | 0.1 | corrected consensus agreement at or below this suspends |
| `min_leave_one_out_kappa` | 0.35 | below this flags |
| `disputed_honeypot_accuracy` | 0.9 | the bar to be believed *over* the consensus |
| `disputed_min_honeypots` | 10 | and the volume behind it |

Set `max_label_entropy_bits` with your task's real class balance in mind. On a task that genuinely is
90% one class, every honest annotator has low entropy, and only the conjunction with the speed check
keeps them out of trouble.

---

## 3. Reading a verdict

```
$ lq batch --task triage --guideline v1 --json | jq '{verdict, reason, agreement, suspended}'
```

| reason | what happened | what to do |
|---|---|---|
| `ok` | shipped | write the gold labels |
| `interval_too_wide` | the estimate clears the floor, the lower bound does not | **more items** — unless the bias index is high (below) |
| `agreement_below_floor` | the estimate itself is under | more of the same will not help: guideline or training |
| `coverage_too_low` | too many items under the annotation minimum | route the thin items for another pass |
| `too_many_unresolved` | the guideline is ambiguous somewhere | work `lq queue` in order |
| `honeypot_failures` | somebody was not doing the task | re-annotate; do not ship what is left |
| `annotator_suspended` | *everybody* was suspended | see §5 — usually collusion at scale or a single-class batch |
| `guideline_mixed` | two versions pooled | aggregate per version, or re-annotate the old items |
| `single_class` | one label throughout | no agreement is measurable; nothing has been demonstrated |

**HOLD vs REJECT is the distinction to act on.** HOLD means more work of the same kind fixes it.
REJECT means it does not. A pipeline with one failure verdict sends both to the same person, who adds
annotations to a batch whose guideline is broken.

**The bias index decides what "more items" means.** A batch that holds on the interval with
`bias_index` around 0.02 needs items. One that holds with 0.28 has an annotator applying a different
reading, and the verdict's own detail says so:

```
$ lq annotators --task triage --guideline v1       # who diverges
$ lq batch --task triage --guideline v1 --exclude dev   # test the hypothesis
```

If excluding one annotator moves the coefficient from 0.70 to 0.83, you have found a guideline
ambiguity, not a bad annotator. Fix the guideline, bump the version, re-annotate the affected items.
The exclusion is recorded as `excluded_by_hand` on the report precisely so that it cannot be used as
a way to pass the gate.

---

## 4. Reading an annotator

```
annotator  items  loo acc  loo kappa  honeypots  sec   entropy  flags
eli        150    0.696    -0.014     —          1.8   0.20     straight_lining, no_signal
hal        74     0.985    +0.966     100% of 4  4.5   1.13     unusually_fast
```

Read `loo kappa`, not `loo acc`. On a lopsided corpus the raw figure flatters anybody who picks the
majority class — `eli` agrees with the consensus 70% of the time and carries no information at all.

`unusually_fast` on its own is not a finding. `hal` is the most accurate annotator in this batch.

### `consensus_disputed` is an alarm, not a verdict

If you see it, stop and read the items. The annotator agrees with nobody *and* passes the known
answers, which means the consensus is the suspect. Suspending them removes the only reliable signal in
the batch. The right next steps: re-read the guideline against the items they disagreed on, and if
they are right, bump the guideline version and re-annotate.

### `no_variance_to_judge`

This annotator and the consensus both used one label throughout, so the coefficient is undefined. It
is not a quality signal — on a rare-event task a whole batch can come back negative, and an earlier
version of this code suspended the entire workforce for agreeing perfectly.

---

## 5. Troubleshooting

| Symptom | Likely cause | Check |
|---|---|---|
| Batch holds forever | too few items for the floor | `lq batch --json` → `interval`; compare width against §2 |
| Holds with a high bias index | one annotator's systematic reading | `lq annotators`, then `--exclude <name>` |
| Alpha drops after a guideline edit | versions pooled | `lq guidelines`; aggregate per version |
| Alpha much lower than raw agreement | normal on lopsided data | `prevalence_index`; compare against `prevalence_demo` |
| Everybody suspended | collusion at half the pool, or a single-class batch | `lq annotators` → flags; `no_variance_to_judge` means the second |
| A good annotator suspended | a honeypot with a wrong answer key | `lq honeypots` → `suspect_honeypots` |
| Every honeypot failed by everybody | the answer key, not the workforce | same; retire the item |
| Unresolved share climbing | the guideline is ambiguous | `lq queue` — look for one repeated shape of item |
| An annotator has no scores | under `min_items_to_judge` | flag `too_few_items_to_judge` |
| `lq batch` exits 2 | a corpus or configuration error, not a verdict | the message on stderr |
| `--json` output will not parse | something printing to stdout | logs go to **stderr** by design; check for a `print()` |

---

## 6. Observability

**Metrics** (`GET /metrics`, Prometheus text format):

| metric | type | use |
|---|---|---|
| `labelq_annotations_total{task,guideline}` | counter | throughput, and *which guideline is in use* |
| `labelq_annotations_rejected_total{reason}` | counter | the annotation tool sending bad labels |
| `labelq_items_served_total{task,honeypot}` | counter | honeypot rate actually being served |
| `labelq_gold_labels_total{resolution}` | counter | the unresolved share, over time |
| `labelq_batches_total{verdict,reason}` | counter | what the gate is concluding |
| `labelq_suspensions_total{flag}` | counter | and why |
| `labelq_agreement_alpha{task}` | gauge | last computed coefficient |
| `labelq_agreement_alpha_lower{task}` | gauge | **the number the gate uses** |

Alert on `labelq_annotations_total` suddenly carrying a new `guideline` label — that is a guideline
edit reaching production, and every coefficient computed across it is meaningless. Alert on
`labelq_suspensions_total{flag="failed_honeypots"}` rising, and watch `labelq_gold_labels_total`
split by resolution: a rising unresolved share is a guideline problem arriving slowly.

`docs/examples/prometheus.yml` is a scrape config; `docs/examples/otel-collector.yaml` a collector for
traces (`observability.tracing: otlp`).

**Logs** are structured (`structlog`), JSON in staging and prod, and go to **stderr** so that
`--json` output on stdout stays parseable. Lines worth indexing: `batch_decided`,
`scored_annotators`, `adjudicated`, `annotators_excluded_by_hand`, `corpus_loaded`.

---

## 7. Security and privacy

* Annotation payloads are raw user text — tickets, messages, notes — and an annotation queue is the
  widest audience that text will ever have. `redaction.redact_pii` strips emails, phone numbers and
  card numbers on the way out; `prod` refuses to start with it off. It is a regex, not a guarantee:
  for genuinely sensitive corpora, redact upstream.
* Honeypot answers never appear in a payload. The response model has no field for them.
* Scopes are separate on purpose: `annotate`, `annotate:onbehalf`, `review`, `admin`. An annotator
  who can read the gold labels can read the answers to the honeypots they are about to be given, and
  one who can read their own score can optimise for agreeing with the majority.
* JWT with `exp` required, audience, issuer and algorithm all verified — an `alg: none` token is
  rejected, not decoded. `jwt_secret` comes from the environment and `prod` refuses the development
  value.
* Rate limiting is per subject, not per IP: a crowd platform's annotators arrive through one NAT, so
  an IP limit throttles either the whole workforce or nobody.
* `pip-audit` runs in CI.

---

## 8. Containers

```bash
docker compose up --build          # the API on :8000, prometheus on :9090
docker compose run --rm gate       # the quality gate, in the image that ships
```

The image installs the wheel (not the source tree), runs as a non-root user, and health-checks
`/health`. `LQ_ENV=prod` makes the guard run at startup, so a container configured into
meaninglessness — the development signing key, a 0.2 floor, the interval off — fails to start rather
than quietly shipping datasets.

---

## 9. Running a project with this

The order that works, roughly:

1. **Write the guideline, then seed honeypots that are unmistakable under any reading of it.** An
   arguable honeypot measures the guideline and suspends careful people.
2. **Pilot on 30–50 items with three annotators.** Expect `interval_too_wide`; you are looking at
   `bias_index` and the queue, not at the verdict.
3. **Read `lq queue` before scaling.** Every unresolved item in a pilot is a guideline sentence you
   have not written yet. This is the cheapest hour in the project.
4. **Fix the guideline, bump the version**, and do not pool the old annotations with the new ones.
5. **Scale**, watching `labelq_agreement_alpha_lower` and the unresolved share rather than raw
   agreement.
6. **Ship, holes included.** `lq gold` writes the unresolved rows too, and a consumer who knows which
   items could not be decided is better off than one handed a confident guess.
