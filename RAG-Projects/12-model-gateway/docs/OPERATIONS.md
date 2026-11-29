# Operations

Running the gateway, choosing the numbers, and reading what it tells you. The README is the
argument and `docs/ARCHITECTURE.md` is the arithmetic; this is the runbook.

---

## 1. Deploying a candidate

The intended progression is shadow → canary → promote, and each step answers a different
question.

```bash
# 1. Does it run at all, on real traffic, answering nobody?
mg deployment                              # what is serving now
curl -s -XPOST localhost:8000/deploy/shadow \
  -H "authorization: Bearer $TOKEN" -d '{"reference":"fraud:v2"}'

# 2. Does it agree with the version serving today?
mg replay fraud:v2 --log yesterday.jsonl

# 3. A slice of live traffic, under judgement.
curl -s -XPOST localhost:8000/deploy/canary \
  -H "authorization: Bearer $TOKEN" -d '{"reference":"fraud:v2","weight":0.1}'

# 4. Watch. The gateway evaluates on its own every `evaluate_every` requests.
watch -n30 'mg health --json'
```

Step 2 is the one that gets skipped, and it is the only step that catches a model which is
*wrong* rather than broken. Replay before traffic, not after an incident.

A canarying step does not need the shadow torn down first: `deploy_canary` moves a version
out of the shadow set for you. What it refuses is canarying the version that is already the
baseline — that is an A/A test, which is worth running, but it needs a second registry entry
(see `fraud:v2-copy`) so the two arms can be told apart in the statistics.

---

## 2. Choosing the numbers

The four that matter, and what each one costs.

### `margin` — how much worse is acceptable

The most consequential number in the file, and the one with no statistical answer: it is a
product decision about how much degradation is worth the change. Two points of error rate is
defensible for a fraud score. A tenth of a point may be right for a payments authoriser.

Do **not** set it to zero. Zero says no regression however small is acceptable, so nothing
is ever promoted, so the gateway gets switched off and somebody promotes by hand on a Friday.
`prod` refuses to start with a margin at or above 0.2 for the mirror-image reason: a margin
that wide promotes almost anything, which is the same as having no test.

The cost of a **small** margin is traffic, quadratically:

| margin | requests per arm, 5% baseline (dev settings) |
|---|---|
| 4% | 503 |
| 2% | 1,743 |
| 1% | 6,426 |
| 0.5% | 24,603 |

Halving the margin roughly quadruples the traffic bill. Check the number with `mg boundary`
before committing to one.

### `alpha` and `max_looks` — the correction's price

`alpha` is the false-positive rate across **all** looks, not per look. `max_looks` is how
many looks you are planning for; the alpha is spread across them.

```
$ mg boundary --env dev
alpha 0.05 spread over 40 planned looks
  per-look boundary: 0.004663
```

| environment | alpha | max_looks | per-look boundary |
|---|---|---|---|
| test | 0.05 | 20 | 0.010208 |
| dev | 0.05 | 40 | 0.004663 |
| prod | 0.02 | 30 | 0.002827 |

Raising `max_looks` is not free — every look becomes more conservative, so a real regression
takes longer to reach the boundary. Raising it *without* changing the config (by lowering
`evaluate_every` and looking more often than you planned) is exactly the error the correction
exists to prevent: the boundary is derived from `max_looks`, so a rule that looks 200 times
against a boundary planned for 20 has no correction at all. `dev` raises both together, on
purpose, and the comment in `configs/dev.yaml` says why.

### `evaluate_every` — how often to look

Every evaluation is a look. Looking after every request is not more responsive, it is a
wider boundary applied more often. `prod` uses 500, `dev` 20.

Guardrails are unaffected by this reasoning — they run in the same evaluation but need no
correction, because an absolute threshold is not a hypothesis test about the baseline.

### `max_error_rate` and `max_p99_ms` — the absolute limits

These are the numbers a human chooses from the service's real behaviour, and the confidence
bound does not choose them for you. Set `max_error_rate` to 0.5 and the guardrail never
fires. Set it to 0.02 on a service whose true rate is 3% and every deployment rolls back,
including the good ones. A reasonable starting point is a little above the worst rate the
current version sustains in a normal week.

---

## 3. Reading a decision

```
$ mg simulate -n 200 --canary fraud:v3-flaky --weight 0.5 --json | jq .decision
{
  "verdict": "rollback",
  "reason": "guardrail_errors",
  "detail": "candidate error rate 20.8% over 72 requests, with a lower bound of 13.1%,
             clears the absolute limit of 10.0%. No comparison with the baseline and no
             waiting for the full test: a rate this high does not need one.",
  "looks_taken": 0,
  "required_sample": 0,
  "p_value": null,
  "boundary": null
}
```

`reason` is the field that decides what you do next.

| reason | what happened | what to do |
|---|---|---|
| `guardrail_errors` | absolute error limit breached (lower bound over the line) | already rolled back; investigate the candidate |
| `guardrail_latency` | p99 over the limit, on enough individually slow requests | already rolled back; check the model's own dependencies |
| `guardrail_no_traffic` | a canary with weight is serving nothing | a **routing** bug, not a model problem — see §5 |
| `insufficient_events` | enough requests, not enough errors | wait, or accept that this metric is too rare to test this way |
| `insufficient_sample` | fewer requests than `required_sample` | wait; `mg status` shows what is needed |
| `inferior` | p below the per-look boundary | already rolled back; the regression is real at the stated alpha |
| `non_inferior` | the interval fits inside the margin | promoted |
| `not_separated` | not worse, but the interval is too wide to promote | wait for more traffic |

`boundary` is the level **actually applied** at that look, not the nominal alpha. If a
decision log shows `p_value` just under `alpha` but not under `boundary`, the rule held on
purpose and that is the correction doing its job.

`hold` is the common answer. A rule that mostly declines to conclude is the price of a rule
whose conclusions mean something.

---

## 4. Rolling back by hand

```
$ mg rollback
fraud:v1 baseline 50%, fraud:v3-flaky canary 50% → fraud:v1 baseline 100%
registry read: False
```

`registry read: False` is the line that matters. The last known good deployment is held in
memory, so a rollback works when the registry, the database and the control plane are the
things that are broken.

Over HTTP the same action is `POST /evaluate` (which applies whatever verdict the evidence
supports) or a direct `POST /deploy/canary` back to a 100% baseline. There is deliberately no
"roll back to an arbitrary earlier deployment" endpoint: that is a deploy, and it goes
through the same path as any other deploy so it is subject to the same judgement.

---

## 5. Troubleshooting

| Symptom | Likely cause | Check |
|---|---|---|
| Canary holds forever | `required_sample` not reached; low traffic | `mg status` → `required_sample` vs the candidate's requests; consider a wider margin |
| Canary holds with plenty of traffic | not enough **errors** per arm | reason will be `insufficient_events`; the metric may be too rare for this test |
| `guardrail_no_traffic` on a weighted canary | assignment key missing, or the router is not seeing the deployment | `mg routing <request-id>` shows the buckets and the chosen variant |
| Assignments change after a restart | a hash that is not stable across processes | `mg simulate -n 120 --json` twice in separate processes; the served counts must match |
| One cohort always gets the canary | `sticky` with no salt change between experiments | `routing.salt`; change it per experiment |
| Every deployment rolls back | `max_error_rate` set below the service's normal rate | compare `mg health` error rates against the limit |
| Latency guardrail fires on one slow request | `guardrail_min_breaches` too low for the sample | it defaults to 3, and also requires 1% of requests |
| Shadow appears in the comparison | an observation recorded with the wrong role | the gate's `shadow_isolation` metric is 1.0 or the gate fails |
| `mg eval` fails only in CI | a non-deterministic seed | the harness seeds from `stable_seed`, never `hash()` |
| Caller latency rose after adding a shadow | a shadow being awaited on the request path | `mg eval` isolation cases time the *caller's* call |
| Promotion happened with no evidence | a zero-error arm collapsing the interval | `_upper_bound`'s continuity floor; check `min_events` is not 0 |

---

## 6. Observability

**Metrics** (`GET /metrics`, Prometheus text format):

| metric | type | use |
|---|---|---|
| `mgate_requests_total{reference,outcome}` | counter | traffic and error rate per variant |
| `mgate_predict_latency_seconds{reference}` | histogram | latency per variant, as the caller saw it |
| `mgate_shadow_errors_total{reference}` | counter | a shadow failing (never a request failure) |
| `mgate_shadow_dropped_total{reference}` | counter | shadows shed at the concurrency limit |
| `mgate_decisions_total{verdict,reason}` | counter | what the rule concluded, and why |
| `mgate_rollbacks_total{reason}` | counter | the one to alert on |

Alert on `mgate_rollbacks_total` increasing and on `mgate_shadow_dropped_total` rising
steadily — the second means the shadow budget is too small to answer the question it was
set up to answer.

`docs/examples/prometheus.yml` is a scrape config; `docs/examples/otel-collector.yaml` a
collector for traces (`observability.tracing: otlp`).

**Logs** are structured (`structlog`), JSON in staging and prod. The lines worth indexing:
`deployed`, `decided`, `rolled_back`, `shadow_failed`, `replayed`.

---

## 7. Security

* JWT on every endpoint except `/health` and `/metrics`. `exp` is required, and the
  audience, the issuer and the algorithm are all verified — an `alg: none` token is
  rejected, not decoded.
* Scopes are separate on purpose: `predict`, `deploy`, `admin`. Anything that can score a
  transaction must not also be able to promote a model. `/replay` needs `admin` because a
  replay report quotes logged production features back at the caller.
* `jwt_secret` comes from the environment (`MG_AUTH__JWT_SECRET`). `prod` refuses to start
  while it is still the development value.
* Rate limiting is per subject (the token's `sub`), per minute
  (`auth.rate_limit_per_minute`).
* An unknown model version is a **400**, a failing *served* model is a **502**, and a shadow
  reaching a caller is a **500** — three different status codes because they send three
  different teams to three different dashboards.
* `pip-audit` runs in CI.

---

## 8. Containers

```bash
docker compose up --build          # gateway on :8000, prometheus on :9090
docker compose run --rm gate       # the quality gate, in the image that ships
```

The image runs as a non-root user, installs the package (not the source tree), and its
health check hits `/health`. `MG_ENV=prod` makes `Settings._guard_prod` run at startup, so a
container configured into meaninglessness fails to start rather than serving quietly.

---

## 9. What to do when a canary holds forever

This is the most common complaint, and usually the rule is right.

1. `mg status` → compare the candidate's requests against `required_sample`.
2. If the sample is the blocker: either wait, raise the canary's weight (more of the traffic
   goes to the arm that needs it), or widen the margin **deliberately** and write down why.
3. If `insufficient_events` is the reason: the failure being measured is too rare to detect
   at this traffic. Pick a metric with more events, or accept manual promotion with a replay
   and a shadow period as the evidence.
4. What not to do: lower `min_sample`, lower `min_events`, or raise `alpha` until it
   promotes. That is the naive rule again, wearing better vocabulary.
