# Operations

Running this in anger: what to watch, what to tune, what to do at 3am.

## 1. Deploying

```bash
export RA_ENV=prod
export RA_JWT_SECRET="$(openssl rand -base64 48)"
export RA_SEARCH__WEB_PROVIDER=tavily RA_TAVILY_API_KEY=...
export RA_SEARCH__ACADEMIC_PROVIDER=arxiv
ra health --env prod      # exits non-zero on anything that must not ship
ra serve --env prod
```

`build_settings("prod")` **refuses to start** if a development default survives
into production: the placeholder JWT secret, an HMAC key under 32 bytes
(RFC 7518 §3.2), a provider selected without its key, `robots.txt` disabled, or
the citation rule switched off. `ra health` runs the same checks so it can be a
readiness probe; it names the offending variable and never prints its value.

`docker compose up` runs the same image. The compose file uses
`${RA_JWT_SECRET:?...}`, so it refuses to start rather than falling back to the
development secret.

**The container case worth knowing about.** The image installs a wheel *without*
the source tree, so nothing can find `configs/` and `data/` by walking up from
`__file__`. `RA_REPO_ROOT=/app` is what makes them findable. If it is wrong, the
CLI fails loudly and names the variable — it does not produce a report with no
sources and exit 0. There is a test for exactly that.

## 2. Budgets and what a run costs

Six bounds stop a run; `docs/ARCHITECTURE.md` §2 explains why there are six.
Operationally, these are the dials:

| Setting | Default | Raise it when | Lower it when |
|---|---|---|---|
| `budget.max_iterations_per_sub_question` | 3 | reports are thin on genuinely hard questions | `stop_reason=max_iterations` is common and the extra rounds add no sources |
| `budget.max_sources_per_sub_question` | 8 | findings rest on too few sources | reports are long and repetitive |
| `budget.max_total_sources` | 40 | broad questions are being truncated | cost per run is too high |
| `budget.max_fetches` | 60 | many fetches fail, so few become sources | you are being rate-limited by a provider |
| `budget.max_seconds` | 300 | live providers are slow | the API's callers time out first |
| `budget.max_cost_usd` | 2.50 | — | spend is the binding constraint |

**Offline baseline** (committed library, heuristic providers, no network), from
the run committed at `docs/examples/sample_report.md`:

| | |
|---|---|
| wall clock | **0.08 s** |
| sources read | 12 |
| claims extracted | 62 (34 survive into the report) |
| fetches / searches | 12 / 7 |
| tokens, cost | 0, $0.00 |
| golden set (32 examples) | **~1.7 s total**, ~0.05 s per example |

**Live estimate.** Multiply by the network. A live run at these budgets makes
~7–20 searches and ~12–40 fetches; at ~1 s per fetch with the default one-second
per-host delay, expect **1–3 minutes** wall clock. With `RA_LLM__PROVIDER` and
`RA_CLAIMS__PROVIDER=llm`, each source read adds one extraction call over up to
12k characters: at gpt-4o-mini prices (~$0.15/$0.60 per Mtok) that is roughly
**$0.01–0.05 per run** for 12–40 sources, plus one planning call and one critic
call per iteration. `max_cost_usd` is the hard stop; the run reports
`stop_reason=cost_budget` when it fires. Measure your own numbers with
`ra research ... --json | jq .report.usage` before believing an estimate.

## 3. Tuning critic strictness

This is the dial that matters most, and both directions fail:

- too strict → every sub-question exhausts its iterations, runs cost 3× and
  produce the same report;
- too lenient → the report is a list of first-page search results with citations
  attached.

| Setting | Default | Effect |
|---|---|---|
| `critic.min_sources` | 3 | sources that *produced claims*, not sources read |
| `critic.min_claims` | 4 | total claims for the sub-question |
| `critic.min_multi_source_groups` | 1 | propositions addressed by more than one source |
| `critic.require_source_mix` | true | enforce the plan's per-kind floors |
| `critic.escalate_unresolved_conflicts` | true | spend one more round looking for a tie-breaker |

**The procedure.** Change one setting, run `ra eval --env test`, and compare
four numbers: `clean_stop_rate` (how often a run finished rather than hit a
limit), `mean_sources`, `mean_claims`, and the metrics you care about
(`conflict_recall`, `consensus_accuracy`). A change that raises coverage but
drops `clean_stop_rate` is buying depth with budget; decide that deliberately.

**One tuning worth copying.** `min_multi_source_groups` counts groups with more
than one source *regardless of stance*. Requiring *agreement* instead made every
sub-question permanently thin on a corpus whose interesting content is a live
controversy: two sources arguing about the same number have engaged with each
other, which is exactly what distinguishes researched evidence from a pile of
unrelated single statements.

`critic.provider: llm` swaps the rules for a model. It is better at noticing
that six sources are all restating one press release, and worse at being
consistent; its verdict is schema-validated and falls back to the rules rather
than defaulting to "adequate", because a critic that says "fine" when it breaks
turns every failure into a published report.

## 4. Adding a source connector

Everything downstream is written against one protocol, so a new kind is one file
plus one line.

1. **Implement `SourceConnector`** (`sources/base.py`): `kind`, `name`,
   `search(query, limit) -> list[SearchHit]`, `fetch(ref) -> Document | None`.
   Keep the two calls genuinely separate — `search` returns snippets, `fetch`
   returns the read document. A connector that returns bodies from `search`
   makes the reading stage decorative.
2. **Reuse `Fetcher`** for anything over HTTP: it carries robots handling,
   per-host delay, byte caps, retries, the breaker and PDF extraction.
3. **Register it** in `sources/build_connectors`, behind a `search.*_provider`
   setting so it can be switched off without a deploy.
4. **Give the planner a reason to ask for it**: add the kind to a facet's `mix`
   in `planner.FACETS`, or the connector will only ever be consulted as a
   fallback.
5. **Add golden examples** that can only pass if the connector works — a
   question whose `expect_sources` only that connector can supply.

If the new kind is not public (an internal wiki, a ticket system), follow
`InternalSource`: never give it a resolvable external URL, and see §5.

## 5. Handling internal sources in a report that leaves the building

Internal material is retrieved and cited like anything else, but it carries an
obligation the public sources do not. Before a report goes outside:

```bash
ra research "..." --env prod --json | jq -r '.report.bibliography[] | select(.kind=="internal") | .source_id + " " + .title'
```

Anything listed is quoted verbatim somewhere in the report. Decide per source
whether to (a) remove it and re-run — findings resting on it will drop
confidence or become open questions, which is the honest outcome; (b) keep the
finding and redact the quote, noting the redaction in Limitations; or (c) clear
it for release. Do not simply delete the bibliography line: the gate will fail
the report, which is the intended behaviour.

## 6. Human-in-the-loop in a regulated workflow

`plan.require_approval` is on in `prod`. The flow is deliberately two calls, not
a flag, because approval is a *different actor at a different time*:

```
POST /plan      →  plan JSON + rendered markdown
   (a person reads it; they may edit sub-questions)
POST /approve   →  { plan, approver, revisions? }  →  report
```

The plan travels in the approval request rather than being looked up by id: the
service holds no session state, so the approver signs exactly the plan they
read. A lookup would let the plan change between the reading and the signing,
which is the failure the checkpoint exists to prevent.

`POST /research` without approval returns **409** with the plan in the body —
not 403, because the request is well formed and the caller is permitted; the
workflow state is what is wrong.

For the audit trail: `planner.revise` bumps `revision` and clears the approval,
every run is written to `var/runs/<report_id>.json` with its plan, steps,
markdown and gate verdict, and `GET /report/{id}` serves it back. Retain that
directory as long as you retain the reports themselves.

## 7. Auditing citation integrity

The gate runs on every report, but an auditor wants to check independently.

```bash
# 1. Every inline citation resolves to the bibliography, and nothing is listed unused.
ra research "..." --env prod --json > run.json
jq -r '.check' run.json

# 2. Re-verify quotes against the sources, without trusting the run.
jq -r '.report.findings[].groups[].claims[] | .source_id + "\t" + .quote' run.json

# 3. Spot-check a source by reading it yourself, through the same extractor.
ra fetch "https://example.org/the-source" --chars 4000
```

The three checks are independent on purpose: (1) is internal consistency, (2) is
grounding against what was read, (3) is grounding against what is *there now*.
Only (3) catches a source that changed after the run — and a report is a
snapshot, which is why `SourceRef.retrieved_at` exists.

Dashboard equivalents: `researchagent_citation_integrity` (gauge, should sit at
1.0) and `researchagent_uncited_sentences` (counter, should stay flat). A
counter that moves means the renderer or the schema changed and the gate caught
it; investigate before the next release rather than after.

## 8. Monitoring

| Signal | Query | What it means |
|---|---|---|
| limit rate | `rate(researchagent_budget_exhausted[1h])` | runs ending on a budget rather than an answer — tune the critic (§3) before raising budgets |
| document length | `histogram_quantile(0.5, researchagent_document_words)` | collapsing toward zero means the fetch stage is returning snippets, not documents |
| stance mix | `researchagent_claim_groups{stance="disagreement"}` | a sudden zero usually means the detector broke, not that the sources started agreeing |
| fetch failures | `rate(researchagent_fetches{outcome="error"}[15m])` | a provider is down, blocking, or rate-limiting |
| robots refusals | `researchagent_robots_blocked` | a host has disallowed the crawler; do not work around it |
| breaker | `researchagent_circuit_breaker_open{service="fetch"}` | reading is degraded; reports will be thinner until it closes |
| gate | `researchagent_reports{outcome="failed"}` | should be zero; anything else is a release blocker |

## 9. Runbooks

**Reports have stopped citing web sources.** Check
`researchagent_searches{connector=...}` first — zero means the connector is not
being consulted at all (`search.web_provider`, or no facet asks for `web`).
Non-zero with `researchagent_fetches{outcome="error"}` rising means reading is
failing: check the breaker, then `ra fetch <a known url>` to see the actual
error.

**Every report says "the run stopped on a budget".** Look at which budget, in
`researchagent_budget_exhausted{budget}`. `max_iterations` means the critic is
too strict for the corpus (§3). `max_fetches` or `max_sources` means the plan is
too broad — reduce `plan.max_sub_questions` before raising the budget.

**A report failed the gate in production.** The failure is attached to the
response and logged as `report_failed_gate` with the problems list. Dangling
citations mean the renderer emitted a label the bibliography does not carry;
ungrounded quotes mean an extractor changed; uncited sentences mean a new
sentence was added to the schema without a citation. All three are code bugs,
not data problems — the correct response is a fix, not a threshold change.

**The evaluation went from pass to fail after a dependency bump.** Run
`ra eval --env test --json` and compare against `eval_baseline.json`. The
harness reports regressions beyond `eval.regression_tolerance` separately from
absolute-threshold failures, so you can tell "slightly worse" from "broken".

## 10. Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `research library not found at …` | package installed without its data files | set `RA_REPO_ROOT` to the checkout, or mount `data/` into the image |
| Report has no sources, exit code 0 | a path resolved against the working directory | should be impossible — see the test; if it happens, check `RA_REPO_ROOT` |
| `refusing to start in prod with development settings` | a development default survived | run `ra health --env prod`; it names each variable |
| Every sub-question is `unaddressed` | the topic extracted from the question is word salad | check `ra plan "..."`; if the sub-questions look wrong the question is probably two questions |
| A known source is never read | it ranks below the per-sub-question cap | raise `budget.max_sources_per_sub_question`, or add a facet whose query terms match it |
| A source is read but never cited | its claims lost their slots in the finding | raise `report.max_groups_per_finding`; every source that produced a claim already gets one slot first |
| Reports are full of "disagreements" | the corpus genuinely conflicts, or the detector is loose | inspect `group.conflict` strings; a numeric conflict names the shared context, so a nonsense context means the tolerance or window needs work |
| No disagreements at all, ever | grouping threshold too high | lower `consensus.same_topic_overlap` a little and re-run the eval; watch `consensus_accuracy` for false positives |
| `robots.txt disallows …` | the host has refused | honour it; there is no override and there should not be |
| Fetcher is "degraded" | consecutive read failures | check network and the breaker; the run continues with the sources it has |
| Extraction returns almost nothing | consent wall, paywall or a JS-rendered page | confirm with `ra fetch <url>`; a page under `fetch.min_chars` is treated as unread, by design |
| `429` from the API | per-principal rate limit | raise `auth.rate_limit_per_minute`, or use a separate token per caller |
| Golden set fails only in CI | a path or an env var differs | CI sets `RA_ENV=test`; reproduce with `RA_ENV=test ra eval --env test` from a clean checkout |
| Two runs of the same question differ | a live provider returned different results | expected; offline runs are deterministic and that is what the eval relies on |
