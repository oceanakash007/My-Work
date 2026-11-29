# Operations

Running this in front of real users. Procedures, because the failures here are
specific and most of them produce no stack trace at all.

---

## The one paragraph to read first

Two things go wrong silently in this system and everything else announces
itself.

**The agent stops correcting.** A threshold drifts, a grader gets more
permissive, a refactor collapses two branches into one — and every question now
takes the straight path. Answers stay fluent, stay cited, stay fast. The
questions the corpus cannot answer get answered from the nearest paragraph.
Nothing in latency, error rate or faithfulness moves. The series that moves is
`lcagent_route{decision="after_grading:rewrite_query"}` going to zero.

**The checkpoint store grows forever.** LangGraph's savers expire nothing. The
first symptom is a full disk or a Postgres table where every write has become
slow. Nothing warns you in between.

If you alert on nothing else in this document, alert on those two.

---

## Upgrading LangChain or LangGraph

These packages release often and move public API between them. The versions in
`pyproject.toml` are pinned exactly for that reason, and this is the procedure
that makes an upgrade a half-hour task.

**1. One package at a time, in its own commit.** `langchain-core` first if it
is involved, since everything else depends on it.

```bash
pip install 'langgraph==<new version>'
lca versions                      # confirm what you actually have
```

`lca versions` deliberately does not build the agent, so it still works after
an upgrade that breaks an import.

**2. Run the smoke suite before anything else.**

```bash
pytest tests/integration/test_smoke_after_upgrade.py -q
```

That file is a list of every LangChain/LangGraph API this codebase leans on,
asserted one by one, so a breaking change reports itself as "`EnsembleRetriever`
has moved" rather than as an unrelated test failing three layers up. Read a
failure there as a map of what to change.

The one that has already caught people: in the 1.x line `EnsembleRetriever` and
`ContextualCompressionRetriever` live in **`langchain-classic`**, not
`langchain`. The import every tutorial gives —
`from langchain.retrievers import EnsembleRetriever` — raises
`ModuleNotFoundError` against these pins.

**3. Then the full suite and the gate.**

```bash
pytest -q
lca eval --env test
```

The gate matters here specifically because a version bump can change *behaviour*
without breaking an import: a different default in a text splitter, a changed
tie-break in a retriever, a reducer that now replaces instead of appending.
Those show up as a metric moving, not as an exception.

**4. Update the pin and commit.** `pyproject.toml` and the environment must
agree — `test_the_pinned_versions_are_the_ones_installed` fails if they drift,
because otherwise the suite validated something other than what will be
installed.

**5. Deploy to staging and watch `lcagent_route` for an hour.** A behavioural
change in retrieval or grading shows up as a shift in which branches fire, long
before anyone files a ticket about answer quality.

**If you need to roll back**, the pins are exact, so `pip install -e .` returns
you to a known state. That is the whole argument for exact pins.

---

## Reading a trace to debug a bad decision

### With LangSmith

`tracing.backend=langsmith` and a key. Every run appears as a tree: the graph
at the root, one child per node, retrieval and model calls beneath those.

Work top down, and in this order:

1. **The `trail`.** It is in the response body and in the run's output, and it
   is the fastest question to answer: which way did it go?
   `retrieve → grade_documents → rewrite_query → retrieve → grade_documents →
   web_search` tells you retrieval failed twice before the agent gave up on the
   corpus.
2. **`grade_documents`.** Its output carries a per-document verdict with a score
   and a reason. If good documents were graded irrelevant, the problem is the
   grader or the question's phrasing, not retrieval.
3. **The retriever span.** Look at `matched_on` on each result. All `lexical`
   means the embedding contributed nothing. All `dense` on a question with an
   exact identifier in it means BM25 is not seeing the term — usually
   tokenisation.
4. **`generate`.** Compare the context the node was given against the answer.
   If the answer is right but the context does not contain it, the model is
   drawing on its own knowledge, which the groundedness grader should have
   caught — check `grade_answer` next.
5. **`grade_answer`.** `unsupported` lists the sentences it could not trace.

### Without LangSmith

`tracing.backend=otel` sends the same spans to your collector. If neither is
available, everything above is still reachable:

```bash
lca ask "the question that went wrong" --env dev --json | jq '.trail, .citations, .rewrites, .groundedness'
lca search "the same question" --env dev --json | jq '.[].metadata | {citation, matched_on, rerank_score}'
```

`lca search` is the cheap one. Most "the agent gave a bad answer" reports are
retrieval problems, and this skips the model entirely.

---

## Managing the checkpoint store

### Seeing where you are

```bash
lca status --env prod --json | jq .memory
# {"checkpointer":"sqlite","threads":18422,"rows":too many,"bytes":...}
```

`lcagent_checkpoints` carries the same row count as a gauge.

### Pruning

```bash
lca prune --env prod                 # dry run: what WOULD be deleted
lca prune --env prod --apply         # actually delete
lca prune --env prod --ttl-hours 24 --apply
```

Or over HTTP, which needs the `admin:write` scope — a token that can read
answers must not be able to delete conversations:

```bash
curl -X POST "$HOST/admin/prune?dry_run=false" -H "Authorization: Bearer $ADMIN_TOKEN"
```

Three things to know:

* **It deletes whole threads, never individual rows.** Half a conversation is
  worse than none: the graph would resume from a state whose history has holes.
* **It VACUUMs afterwards.** SQLite does not return freed pages to the
  filesystem on its own, so without it the file keeps its high-water mark and
  the disk alert never clears.
* **An unparseable checkpoint id is treated as new, not old.** Recency comes
  from the checkpoint id's embedded timestamp; if an id is in a format we do not
  understand, the thread is kept. A format we cannot read is a reason to keep
  data, not to delete it.

### Scheduling it

A daily cron against the TTL is enough for most deployments:

```
17 3 * * *  lca prune --env prod --apply >> /var/log/lcagent-prune.log 2>&1
```

For Postgres, the same TTL policy belongs in a scheduled job next to your other
retention jobs; `prune` currently implements SQLite only and says so rather than
pretending to have done something.

### Choosing a saver

| Deployment | Saver | Why |
|---|---|---|
| Tests | `memory` | No file to leak between tests |
| One node, modest traffic | `sqlite` | A file, a backup, no extra service |
| More than one replica | `postgres` | SQLite is not shared; half the requests would find no history |

`prod` refuses to start with `memory`.

---

## Adding a tool to the agent

1. **Write it with `@tool`** in `src/lcagent/tools/`. The docstring is not
   decoration — it is what the model reads when deciding whether to call it. Say
   what it is for *and when not to use it*.
2. **Validate the arguments as though they were hostile**, because they are: the
   argument comes from a model, which got it from a user. The calculator is the
   worked example — it is an AST walk over a whitelist precisely because the
   obvious `eval(expression)` is remote code execution in one line.
3. **Never raise out of a tool.** Return a message. A tool that raises fails the
   whole turn; a tool that explains lets the graph continue and lets the grader
   judge the result.
4. **Register it** in `AgentService.__init__`'s `tools` list. That is the only
   place; `Nodes` binds whatever it is given.
5. **Add metrics**: `TOOL_CALLS.labels(tool=..., outcome=...)`, with `ok`,
   `rejected` and `error` as outcomes. Tool failures that are invisible become
   answer-quality problems with no cause.
6. **Add golden examples** — one where the tool should fire, one where it should
   not. The second matters more: a tool the model reaches for too eagerly costs
   latency and money on every question.
7. **Check `max_tool_calls`.** The budget is shared across all tools.

A new tool changes what the model does on *every* question, not only the ones
it was added for. Watch `lcagent_tool_calls` for a day after deploying.

---

## Monitoring

| Series | Watch for |
|---|---|
| `lcagent_route_total{decision="after_grading:rewrite_query"}` | A fall to zero. The agent has stopped correcting itself. |
| `lcagent_route_total{decision="after_grading:web_search"}` | A rise means the corpus is falling behind what people ask. |
| `lcagent_answers_total{outcome="refused"}` | A rise means questions have moved away from the corpus; a fall to zero means refusal has stopped working. |
| `lcagent_node_seconds{node="generate"}` | The dominant cost. A jump usually means the context grew. |
| `lcagent_grades_total{grader="documents",verdict="irrelevant"}` | A rise precedes a rise in rewrites and in cost. |
| `lcagent_tokens_total` | Per node. A correction loop that runs twice shows up here before it shows up in latency. |
| `lcagent_checkpoints` | Monotonic growth means retention is not running. |
| `lcagent_streams_cancelled_total` | Healthy in small numbers. A spike means clients are timing out. |
| `lcagent_rerank_dropped_total` | A rise means candidates are getting worse before the answer does. |

Suggested alerts. Note the `_total` suffixes: a Prometheus counter named
`lcagent_answers` is *exposed* as `lcagent_answers_total`, and an alert written
against the bare name matches nothing and stays green forever.

```yaml
- alert: AgentStoppedCorrecting
  expr: |
    sum(rate(lcagent_route_total{decision=~"after_grading:(rewrite_query|web_search)"}[6h])) == 0
    and sum(rate(lcagent_answers_total[6h])) > 0
  for: 6h
  annotations:
    summary: "No corrective branch has fired in six hours — check the graders, not the model"

- alert: CheckpointStoreGrowing
  expr: lcagent_checkpoints > 500000
  for: 1h

- alert: RefusalsSpiking
  expr: |
    sum(rate(lcagent_answers_total{outcome="refused"}[1h]))
      / sum(rate(lcagent_answers_total[1h])) > 0.3
  for: 1h
```

Also sample: log the question, `trail` and citations for a small random
fraction of requests and read fifty a week. Every quiet failure in this
repository's history was visible in a handful of transcripts long before it was
visible in a number.

---

## Deployment notes

* **`prod` refuses to start** with the development signing secret, the
  deterministic model, an in-memory checkpointer, auth disabled, or a node
  delay set. There is no override, and CI asserts the refusal.
* **The index is built at startup.** The container is not ready when the port
  opens; the healthcheck allows for it. A larger corpus needs a longer
  `start-period`.
* **The persisted Chroma collection carries a corpus fingerprint** and is
  rebuilt when the corpus changes. Without it, editing a document and
  restarting leaves the service answering confidently from text that no longer
  exists.
* **`var/` is derived state.** Delete it and re-ingest if anything looks stale.
* **Logs go to stderr, results to stdout.** That is what keeps `lca ask --json |
  jq` working; a single log line on stdout makes the output unparseable.
* **Secrets never appear in logs or health output.** `insecure_defaults()`
  reports the signing secret by name and length, never by value.

---

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `ModuleNotFoundError: langchain.retrievers` after an upgrade | The 1.x split: `EnsembleRetriever` and `ContextualCompressionRetriever` are in `langchain-classic` | Import from `langchain_classic.retrievers`; run the smoke suite for the rest |
| Every answer is suddenly a refusal | The grader is rejecting everything, or the index is empty | `lca status` → `index.chunks`. If non-zero, `lca search` the failing question and look at `rerank_score` — a reranker floor set too high empties the context |
| The agent never corrects itself | A threshold moved, or the branches are unreachable | `lca ask --json | jq .trail` on a question the corpus cannot answer. It should reach `rewrite_query`. Check `agent.max_rewrites` is not 0 |
| The agent corrects on *every* question | The document grader is too strict, or retrieval is genuinely poor | `lcagent_grades_total{verdict="irrelevant"}`. If retrieval looks right and grading rejects it, lower the grader's coverage floor before touching retrieval |
| Answers cite documents they did not use | Citations are built from what was retrieved, not from what was quoted | Expected in an extractive path; with a real model, check that `render_context` markers appear verbatim in the answer |
| The checkpoint file grows without bound | Nothing is pruning it | `lca prune --env prod --apply`, then schedule it. LangGraph's savers expire nothing on their own |
| Follow-up questions are answered as if they were the first | `messages` lost its reducer, or the thread id is not being sent | `GET /history/{thread}`: if it holds only the latest turn, the `add_messages` annotation is missing |
| The second turn on a thread never corrects itself | Per-turn counters carried over from the first | `_turn_input` must reset `rewrites`/`generations`; check `trail` — if it contains two `finish:` entries it is the previous turn's state |
| A streamed response arrives all at once at the end | Something is buffering: a proxy, or an endpoint that computes before streaming | `X-Accel-Buffering: no` is already set; if a proxy still buffers, check its own config. If `trail` is complete in the first event, the endpoint is materialising |
| Tokens keep being billed after a client disconnects | The stream is not being closed | Should be impossible here (`astream` is pull-based, plus the disconnect poll); if it recurs, check that no new code materialises the turn before streaming |
| A tool is never called | The model's binding changed, or the docstring is unclear | `test_a_custom_chat_model_can_still_bind_tools_and_return_tool_calls` in the smoke suite; then read the tool's docstring as the model sees it |
| A tool is called on every question | Its description is too broad | Say when *not* to use it. Watch `lcagent_tool_calls_total` |
| `lca ask --json | jq` fails with "Extra data" | Something is logging to stdout | Diagnostics belong on stderr; check any new `print()` |
| 401 with a token that looks fine | Audience, issuer, or a missing `exp` | All three are verified and `exp` is required. The reason is logged, never returned |
| 422 on a real question | Sanitisation removed too much | `sanitise()` strips instruction framing; under three characters remained |
| Health is 503 in dev | The development signing secret | That is the check working. Set `LCA_JWT_SECRET` |
| Traces are missing | The backend fell back | `lca status` → `tracing`. `langsmith` with no key silently becomes `none`, and `/health` reports the mismatch |
| The eval passes locally, fails in CI | Stale `var/`, or a `.env` file locally | `rm -rf var/ && lca eval --env test`. CI has no `.env` |
| Answers regressed but every test passes | Quality drift below the thresholds | Compare against `eval_baseline.json`; the regression tolerance is 0.02 per metric |

---

## Runbook: "the answers got worse this week"

1. `lca eval --env test`. If the gate fails, the change is in the code or the
   corpus and the failing examples name it.
2. If the gate passes, compare `lcagent_route` week over week. A shift in which
   branches fire is a behavioural change even when the metrics hold.
3. Sample twenty production transcripts and read the `trail` on each. Look for
   questions taking the straight path that should have corrected.
4. `lca search` those questions. If retrieval is right and the answer is wrong,
   it is generation; if retrieval is wrong, it is the index or the query.
5. Check what changed: a corpus edit, a version bump, a threshold, a new tool.
   In that order — corpus edits are the most common and the least logged.
6. Reproduce offline before changing anything:
   `LCA_LLM__PROVIDER=deterministic lca ask "<question>" --env dev`. If the
   offline path is correct, the problem is the provider, not the pipeline.
