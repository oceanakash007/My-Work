# Operations

For the person who has been handed this at 3am, or the one who has just been
told "the answer it gave the finance team was wrong".

---

## 1. Debugging a bad answer: read the trace

Everything below starts here. An agent's answer is the last four steps of a
run; the mistake is almost always earlier.

```bash
ar ask "the question that went wrong" --trace     # reproduce it
ar trace 04d3037d3043                             # or replay the one that happened
curl -s localhost:8000/trace/04d3037d3043 -H "authorization: Bearer $TOKEN" | jq -r .rendered
```

Read it **in this order**, and stop at the first thing that is wrong. Each step
is a decision that constrains everything after it, so fixing a later step while
an earlier one is wrong fixes nothing.

### Step 1 — ISRET, in `[00] plan`

```
ISRET: needed (0.90) — internal markers ['report']; corpus has a candidate match (1.00)
```

* **Said `not_needed` for a question about your documents?** The answer came
  from the model's parametric memory or from a tool, and no amount of retrieval
  tuning will help. The band is asymmetric on purpose — `uncertain` retrieves —
  so `not_needed` means a self-contained pattern matched. Check
  `_SELF_CONTAINED` in `reflect/reflectors.py`.
* **Said `needed` for arithmetic?** Harmless but wasteful: the run costs a
  retrieval and the answer may quote a passage that happens to contain the
  figures, which *looks like* a citation for a calculation. Worth fixing.

### Step 2 — ISREL, in the first `grade`

```
ISREL on policy-security § Incident response: relevant (0.33) — covers 33% of the query's content terms
ISREL on report-q3-fy2025 § Outlook: irrelevant (0.00) — covers 0% of the query's content terms
```

* **The passage that answers the question was retrieved and marked
  `irrelevant`?** That is the bug. Generation is given only what ISREL kept —
  deliberately, because generating from dropped passages would make the whole
  grader decorative. Lower `reflection.relevance_threshold`, or switch
  `reflection.provider` to `llm`.
* **The answering passage is not in the list at all?** This is a *retrieval*
  problem, not a reflection one. Go to step 3.

### Step 3 — the retrieval attempts

Look at the `query:` line on each `retrieve` step and the passages it found.

* **Attempt 1's query is the user's question and it found nothing useful** —
  expected; that is what the rewrite loop is for. Read on.
* **Attempts 2 and 3 found the same passages as attempt 1** — the rewrites are
  not changing what the retriever sees. Look at the `rewrite` steps' notes.
* **The right passage was never retrieved by any attempt** — this is an
  indexing or chunking problem. `ar health` reports the chunk and document
  counts; check the section actually exists in the corpus.

### Step 4 — CRAG and the rewrites

```
CRAG : ambiguous (0.33) — 2/6 relevant, best 0.33 — partial match, worth a rewrite
[03] rewrite → retrieve  add_vocabulary: added discriminating corpus terms ['termination', 'incident', 'response']
```

* **Always `ambiguous`, never `correct`** — the relevance threshold is too high
  for this corpus, or the corpus genuinely does not cover the traffic. Compare
  `agentrag_reflections{kind="crag"}` across verdicts.
* **`incorrect` for questions the corpus does cover** — the retrieval is weak
  *and* the grader agrees with it. Check the embedding dimension and
  `retrieval.top_k` before touching thresholds.
* **The rewrite notes say `noop` or `exhausted` early** — the strategies have
  nothing to work with. `add_vocabulary` draws only from passages ISREL kept,
  so if ISREL kept nothing the rewrite cannot improve the query. That is step 2
  again.

### Step 5 — the answer and the critique

```
[09] generate → critique   2 claim(s) from 2 passage(s) and 0 tool result(s)
[10] critique → finish     ISSUP: fully_supported (1.00)  ISUSE: useful (0.67)
```

* **`0 claim(s)` with passages present** — the generator found nothing that
  addressed the question, and abstained. Correct behaviour; the problem is
  upstream.
* **`not_supported` on an answer that is plainly quoted from the context** —
  ISSUP checks each sentence against each passage *separately*, never against
  the concatenation, and scores any sentence containing a figure absent from
  every passage at zero. If a tool produced the figure, check the tool result
  reached the critique: tool output is wrapped as evidence for exactly this.
* **The run refined twice and ended no better** — the critique is rejecting
  something it cannot improve. Two refinements cost two generations; consider
  `budget.max_refinements: 1`.

---

## 2. The one metric to watch: the limit-hit rate

```promql
sum(rate(agentrag_limit_hits[15m])) / sum(rate(agentrag_runs[15m]))
```

Hard limits make the system **safe**. Hitting them often means something
upstream is **wrong**, and the limit is only hiding it. A healthy deployment
sits near zero; the eval gate fails above 10%.

Break it down by which limit:

```promql
sum by (limit) (rate(agentrag_limit_hits[15m]))
```

| limit dominates | what it usually means |
|---|---|
| `max_retrievals` | the grader never says CORRECT, or the corpus does not cover the traffic |
| `max_steps` | the refine loop is cycling; check ISSUP/ISUSE verdicts |
| `time_budget` | a provider is slow; check `agentrag_tool_seconds` and provider errors |
| `token_budget` | context is accumulating across retrievals; lower `retrieval.top_k` |
| `cost_budget` | as above, or the configured per-token prices are wrong |

Locally, `ar stats` computes the same numbers from the traces on disk and warns
when the rate is above the configured ceiling.

### The rest of the dashboard

| metric | watch for |
|---|---|
| `agentrag_reflections{kind,verdict}` | CRAG never CORRECT; ISREL dropping everything |
| `agentrag_rewrites{strategy}` | one strategy doing all the work, or `exhausted` dominating |
| `agentrag_web_fallbacks{outcome}` | a rise means questions arriving that the corpus does not cover |
| `agentrag_retrievals_per_run` | p90 at the ceiling is the limit-hit rate about to rise |
| `agentrag_steps_per_run` | a bimodal distribution is two populations of question |
| `agentrag_tool_calls{tool,outcome}` | `timeout` and `error` rates per tool |
| `agentrag_injection_blocked` | a spike is someone probing |
| `agentrag_runs{outcome="abstained"}` | a rise is a corpus coverage problem, not a model problem |

Alert on the limit-hit rate, the abstention rate and per-tool error rate. Do
not alert on latency alone: this agent is *supposed* to take longer on hard
questions, and an alert that fires on correct behaviour gets silenced.

---

## 3. Tuning the budgets

Change these in `configs/<env>.yaml`, never in code. Re-run `ar eval` after
every change: the budgets and the quality metrics trade against each other and
the eval is where the trade becomes visible.

| setting | raise it when | cost of raising | lower it when |
|---|---|---|---|
| `budget.max_retrievals` | correction gain is high and `max_retrievals` dominates the limit hits | each retry is a retrieval, a grade and more context | p50 answers use one retrieval and rewrites are not improving |
| `budget.max_refinements` | ISSUP frequently rejects a first answer that a second gets right | each refinement is a full generation | refinements rarely change the verdict |
| `budget.max_steps` | the other limits are never the reason runs stop | the catch-all should be loose enough not to mask the specific limits | you want a hard latency ceiling |
| `budget.max_seconds` | a slow provider is truncating otherwise-good runs | user-visible latency | interactive traffic |
| `budget.max_tokens` / `max_cost_usd` | context is being truncated on legitimate multi-step work | spend | spend |
| `retrieval.top_k` | context recall is below 1.0 in the eval | every passage is graded, so k drives *reflection* cost as much as context | the token budget is the binding limit |
| `reflection.relevance_threshold` | ISREL is dropping passages that answer the question | noise reaches the generator | irrelevant passages are being cited |

**Order of operations when latency is the problem:** lower `top_k` first (it
reduces grading cost linearly), then `max_refinements`, then
`max_retrievals`. Lower `max_steps` last — it is the catch-all, and tightening
it makes every *other* limit stop being the recorded reason, which destroys
your diagnostics.

---

## 4. Adding a tool safely

```python
class InventoryLookup:
    spec = ToolSpec(
        name="inventory",
        description="Current stock level for a SKU.",
        arguments={"sku": "the stock keeping unit, e.g. 'ABC-123'"},
        required=("sku",),
        external=False,  # True if results are not attributable to the corpus
    )

    def run(self, **kwargs: Any) -> str:
        return lookup(str(kwargs["sku"]))
```

Register it in `AgentService.build` behind a `tools.enabled` entry, and add
the routing in `AgentGraph._select_tools` / `_arguments_for`. Nothing else in
the graph changes — that is the point of the registry.

Before you ship it, check all of these:

1. **It cannot raise into the graph.** The registry catches, but a tool that
   raises on every call is a tool that never works; test the failure path.
2. **It is bounded.** `tools.timeout_seconds` applies, but the timeout
   *abandons* the call rather than cancelling it — the worker thread may still
   be running. **A tool must therefore not mutate shared state.**
3. **It declares required arguments.** Missing ones are reported, not guessed.
4. **Untrusted input is bound, not interpolated.** Follow `tools/sql.py`:
   placeholders and parameters, never string formatting.
5. **`external=True` if the results are not attributable to your corpus.** The
   eval treats an unexpected external tool call as a failure in its own right,
   because it is a disclosure and not merely a cost.
6. **Add golden examples**: one where the tool should be called, one where a
   similar-sounding question should *not* call it. Then run `ar eval` and
   confirm `tool_accuracy` is still 1.000.
7. **Check the step count did not jump.** `mean_steps` in the eval output; a
   new tool that adds three steps to every unrelated question is routed too
   broadly.

---

## 5. Deploying

```bash
docker compose up --build            # the app on :8000
```

Production checklist:

* `RAG_ENV=prod`. It **refuses to start** with the development JWT secret or an
  HMAC key under 32 bytes — that is intentional, do not work around it.
* `RAG_JWT_SECRET` from your secret manager; `auth.require_auth: true` is
  already set in `configs/prod.yaml`.
* Issue tokens with `agent:ask`, and `agent:trace` only for operators.
* The rate limiter is **in-process**, so *N* replicas allow *N* times the
  configured rate. For a real limit, put it in front (ingress, API gateway) or
  replace `SlidingWindowRateLimiter` with a Redis-backed one — the interface is
  three methods.
* `observability.persist_traces` writes a JSON file per run to `trace_dir`.
  On a busy service that is a lot of files: mount a volume with a retention
  policy, or set it to `false` and rely on the OTLP spans.
* `trace_exporter: otlp` needs the `otlp` extra installed. If it is missing the
  service logs a warning and runs **without tracing** rather than failing to
  start — check for `otlp exporter requested but not installed` after a deploy.
* `GET /readyz` is the readiness probe; `GET /healthz` returns configuration
  warnings and the active budget.

---

## 6. The evaluation gate

```bash
ar eval                      # run it
ar eval --report report.json # full per-example detail
ar eval --update-baseline    # record where the system is now
```

Two kinds of failure, and they need different responses:

* **A floor failure** (`faithfulness 0.812 < 0.850`) — the system is not good
  enough to ship, regardless of what it did yesterday. Fix it.
* **A regression** (`correction_gain 0.250 → 0.180`) — this change made it
  worse than the last one. Either fix it, or decide the trade is worth it and
  update the baseline **in the same commit**, so the reviewer sees the number
  change next to the code change.

`--update-baseline` is deliberately unconditional: it records worse numbers as
readily as better ones. A baseline that refuses to record a regression is a
baseline nobody believes.

### Known gaps

`X03` ("What is the current price of Bitcoin?") is measured, reported and
excluded from the gate. The agent should abstain and instead answers from a
contract section that scores 0.333 for the question, because the corpus
contains the word "current" inside "then-current term".

Both obvious fixes were tried and rejected, and the reasoning is in the golden
set next to the example: raising `relevance_threshold` above 0.333 also breaks
`C01` and `C02`, which score exactly 0.333 and are answered correctly; making
CRAG's INCORRECT verdict binding on generation breaks `C02` for the same
reason. A lexical grader cannot separate "matched one word by accident" from
"matched one word that happens to be the subject" on a corpus this small. The
real fix is `reflection.provider: llm`.

**If you add a known gap, it needs three things**: the `known_gap: true` flag,
a comment saying what was tried and why it was rejected, and a line here. A
known gap with no explanation is an excuse.

---

## 7. Troubleshooting

| symptom | likely cause | check | fix |
|---|---|---|---|
| Every answer is "I don't know" | ISREL is dropping everything | `ar ask "..." --trace`, read the ISREL lines | lower `reflection.relevance_threshold`, or `reflection.provider: llm` |
| The agent never retrieves | ISRET matched a self-contained pattern | the `ISRET` line in `[00] plan` | check `_SELF_CONTAINED`; remember `uncertain` should retrieve |
| The agent always retrieves, even for arithmetic | no self-contained pattern matches the phrasing | same | add a pattern; confirm `route_accuracy` in `ar eval` |
| Runs take 16–18 steps and end degraded | the refine loop is cycling | `agentrag_limit_hits{limit="max_steps"}`, the CRITIQUE verdicts | `budget.max_refinements: 1`; check ISSUP against tool output |
| `max_retrievals` dominates the limit hits | CRAG never says CORRECT | `agentrag_reflections{kind="crag"}` | raise `crag_correct_at` tolerance, or fix relevance first |
| Rewrites do not change the results | strategies returning `noop`/`exhausted` | the `rewrite` step notes | ISREL kept nothing, so `add_vocabulary` has no source — fix step 2 |
| A wrong figure with a correct-looking citation | the calculator read numbers positionally | the `tool` step's recorded arguments | it should decline instead; see `_labelled_figures` / `_entity_change` |
| The SQL tool returns an unrelated table | routing matched the wrong branch | the `tool` step's recorded query | `_sql_for` checks headcount before revenue; add a branch, add a golden example |
| Tool calls time out under load | the tool timeout is shorter than the dependency | `agentrag_tool_calls{outcome="timeout"}` | raise `tools.timeout_seconds` — but a tool must not mutate shared state, since a timeout abandons rather than cancels |
| Web results appear in answers unexpectedly | CRAG is grading INCORRECT too often | `agentrag_web_fallbacks` | fix relevance; `tools.web_provider: none` fails closed |
| `prod` will not start | development secret, or a short HMAC key | the startup error names the variable, never the value | set `RAG_JWT_SECRET` to ≥32 bytes |
| Tracing silently absent in staging/prod | the `otlp` extra is not installed | `otlp exporter requested but not installed` in the logs | `pip install '.[otlp]'` |
| Empty corpus, no error, from a container | a relative path resolved against the working directory | `ar health` — `chunks: 0` | set `RAG_REPO_ROOT`, or use absolute paths in config |
| Rate limiting lets through *N*× the limit | the limiter is per-replica | replica count | limit at the ingress, or move the limiter to Redis |
| CI fails on `examples/traces` | committed traces are stale | `git diff examples/` after `python scripts/record_examples.py` | regenerate — **and read the diff**, a changed trace is changed behaviour |

---

## 8. Runbook: "the answer it gave the finance team was wrong"

1. Get the trace id (it is in the `/ask` response and in the structured log
   line for the request).
2. `ar trace <id>` — or `curl /trace/<id>` in the deployed environment.
3. Walk §1 above, in order, and stop at the first wrong decision.
4. Turn the question into a golden example with the *specific* wrong answer in
   `must_not_contain`. Do this **before** fixing anything: it is how you find
   out whether your fix works, and how you find out later if it comes back.
5. Fix the earliest wrong decision.
6. `ar eval`. If another example broke, you have traded one failure for
   another — decide which you would rather have, and say so in the commit.
7. `ar eval --update-baseline`, and commit the baseline with the fix.
