# Operations

Running this in front of real documents and real users. Written as procedures,
because the failures here are specific and the right move is rarely obvious
from a stack trace — most of them produce no stack trace at all.

---

## The one paragraph to read first

This system's characteristic failure is **silent**. Retrieval stops returning
figures; every chart question gets answered from the prose around the chart;
answers stay fluent, stay cited, and stay wrong in exactly the cases the system
was bought for. Latency does not move. Error rates do not move. Text-quality
metrics do not move. The two things that do move are
`multirag_answer_modalities{modality="figure"}` and the `visual_grounding`
score, and if you alert on nothing else from this document, alert on those.

---

## Bringing up a new document type

Never point the ingest at a new corpus and trust the answers. The layout
heuristics are tuned against a page geometry, and a new publisher, template or
export tool is a new geometry. Budget an hour.

**1. Parse one document and read the blocks.**

```bash
mr parse /path/to/new-document.pdf --env dev --compare
```

Read the `col=` column first. On a two-column page you should see a run of
`col=0` blocks and a run of `col=1` blocks. If everything is `col=0`, the
gutter was not found. If a sentence from one column runs into a sentence from
the other, columns were found but words were bucketed after line grouping
(which should be impossible — file a bug with the PDF).

**2. Check the reading order and the fragments.**

Look for very short blocks: `"basis."`, `"(continued)"`, a lone number. A
one-word block is almost always a full-width line that was split at the gutter,
or a table cell that escaped table detection. Both are retrievable as sources
once indexed, which is why they matter.

**3. Check the tables.**

```bash
mr tables --env dev
```

Every table should be rectangular with a sensible header. The failure to look
for: one enormous "table" covering the whole page, which means the unruled
strategy ran over prose. It also *removes* that prose from the text stream, so
the damage shows up as missing paragraphs, not as a bad table.

**4. Check the figures.**

```bash
mr figures --env dev
```

`chart` should say `bar` or `line` for charts, `diagram`/`photo` for anything
else, and `conf` should be at or above `vision.min_chart_confidence` (0.5) for
anything claiming to be a chart. A schematic read as a `bar` chart with three
invented values is the worst outcome on this page — check it specifically.

**5. Tune, in this order.**

| Symptom | Setting | Direction |
|---|---|---|
| Columns not found | `ingest.min_column_gap` | down (narrow gutters) |
| Two columns merged into one block | `ingest.min_column_gap` | up |
| Every line is its own paragraph | `ingest.paragraph_gap` | up |
| Paragraphs merged together | `ingest.paragraph_gap` | down |
| Captions not attached to figures | `ingest.caption_max_gap` | up, a little |
| Wrong caption attached | `ingest.caption_min_overlap` | up |
| Charts declined that should be read | `vision.min_chart_confidence` | down, carefully |

Change one, re-run steps 1–4, and **write the new values into
`configs/<env>.yaml`** rather than leaving them in a shell. A tuning that lives
in someone's terminal history is a tuning that is lost at the next deploy.

**6. Add two golden examples** for the new document — one image-only, one from
a table — before you route traffic at it. See CONTRIBUTING.md; the
image-only one must survive the ablation test.

---

## Monitoring visual-grounding accuracy

### In CI

`mr eval` is the gate. It runs offline, deterministically, on every pull
request, and fails the build when any threshold is missed or any metric has
regressed by more than `eval.regression_tolerance` (0.02) against
`eval_baseline.json`.

Refresh the baseline only deliberately, in its own commit:

```bash
mr eval --env test --write-baseline
git add eval_baseline.json && git commit -m "eval: rebaseline after <change>"
```

A baseline refreshed in the same commit as the change it excuses is how a
quality gate becomes a formality.

### In production

There is no golden answer for live traffic, so measure the *shape* of answers
instead. These are the Prometheus series that matter:

| Series | Watch for |
|---|---|
| `multirag_answer_modalities{modality="figure"}` | A drop. This is the canary — if it falls and text answers stay flat, figures have stopped being retrieved. |
| `multirag_matched_on{signal="image"}` vs `{signal="caption"}` | A shift toward `caption`. The joint space has stopped contributing and figures are being found by their captions, which is text retrieval wearing a figure's name. |
| `multirag_visual_grounding` | The gauge, set by every eval run. |
| `multirag_degradations{stage=...}` | Any sustained non-zero rate. One spike is a provider blip; a plateau is a system running on its fallback. |
| `multirag_chart_reads{outcome="declined"}` | A rise after an ingest means a new document's charts are not being read. |
| `multirag_captions_missing` | Figures arriving with no caption — usually a layout change at the publisher. |
| `multirag_answers{outcome="abstained"}` | A rise means questions have moved away from the corpus; a fall to zero means abstention has stopped working. |

Suggested alerts:

```yaml
# The canary. Ratio, not absolute count, so it survives traffic changes.
# Note the `_total` suffixes: a Prometheus counter named `multirag_answers`
# is *exposed* as `multirag_answers_total`. An alert written against the bare
# name matches nothing and stays green forever.
- alert: FiguresNoLongerRetrieved
  expr: |
    sum(rate(multirag_answer_modalities_total{modality="figure"}[30m]))
      / sum(rate(multirag_answers_total[30m])) < 0.15
  for: 30m
  annotations:
    summary: "Under 15% of answers cite a figure — check retrieval, not the VLM"

- alert: RunningOnFallback
  expr: sum(rate(multirag_degradations_total[15m])) > 0.1
  for: 15m

- alert: ChartsNotBeingRead
  expr: |
    sum(rate(multirag_chart_reads_total{outcome="declined"}[1h]))
      / sum(rate(multirag_chart_reads_total[1h])) > 0.5
  for: 1h
```

Also sample: log the question, `matched_on` and the citations for a small
random fraction of requests, and read fifty of them a week. Every silent
failure in this repository's history was visible in a handful of transcripts
long before it was visible in a number.

---

## A VLM rate limit or outage

**What happens automatically.** `FallbackVision` wraps the configured provider.
On `VisionUnavailable` — a 429, a timeout, an auth failure, a circuit breaker
opening — it falls back to `OfflineVision` (the pixel reader), records a
`Degradation`, increments `multirag_degradations`, and the request completes.
Nothing 500s. The fallback is recorded once per request per stage, so one
outage is one record and not one per rerank candidate.

**What you lose.** Cross-modal reranking quality, and descriptions of anything
the pixel reader cannot read — schematics, photographs, complex plots. Bar and
line charts are still read, so ranking and trend questions keep working. The
answer says so, in `degradations`.

**What to do, in order.**

1. Confirm it is the provider and not you:

   ```bash
   curl -s localhost:8000/status | jq '.vision, .ingest'
   ```

   `vision` reporting `offline` when you configured `openai` means the fallback
   is engaged.

2. If it is a rate limit, lower demand before raising limits.
   `vision.max_images_per_call` and `retrieval.rerank_candidates` are the two
   biggest consumers; `MM_RETRIEVAL__RERANK=false` removes the query-time
   vision calls entirely and leaves fusion ordering, which is a real degradation
   but a controlled one.

3. If it is an outage, decide whether to **stay degraded** (answers keep
   flowing, less grounded) or **stop ingesting** (`MM_VISION__DESCRIBE_ON_INGEST=false`
   and re-ingest later). Never let an ingest run to completion against a dead
   vision model and then forget: those documents are now indexed with pixel-only
   descriptions and nothing will revisit them. If it happens, re-ingest when the
   provider returns.

4. After recovery, confirm with the gate:

   ```bash
   mr eval --env test
   ```

**Never** catch `VisionUnavailable` at a new call site and return a default.
The one place that decides what happens when vision is down is
`MultimodalService.__init__`, and it is one place on purpose.

---

## Adding a new image type

Say invoices arrive with pie charts, or drawings arrive with dimension
callouts. The work is the same shape every time.

1. **Add one to the corpus first.** `scripts/make_corpus.py` generates the
   sample PDFs deterministically; add a generator for the new kind. A fixture
   that cannot be regenerated is a fixture nobody can extend.

2. **Decide what "reading" it means** — and be willing to answer "nothing". A
   pie chart yields an ordering and rough proportions. A photograph of damaged
   equipment yields a description and no values. Deciding this *before* writing
   the reader is what stops it inventing numbers.

3. **Extend `ChartKind` and `vision/chart.py`.** Keep the refusal path: if the
   new detector is not confident, return the kind with no series rather than a
   low-confidence series. `min_chart_confidence` is the knob, and the default
   direction is to decline.

4. **Teach the joint space the words.** Add slots to `SLOTS` and entries to
   `VISUAL_LEXICON` in `embeddings/joint.py` so questions about the new kind
   ("which slice is biggest", "what is the labelled dimension") project into
   dimensions the image descriptor actually measures. Without this the new
   figures are only reachable through their captions.

5. **Add golden examples**, at least one `image_only`, and run the ablation:

   ```bash
   pytest tests/unit/test_eval.py -q
   ```

6. **Re-baseline in its own commit** once the gate passes.

---

## Deployment notes

* **`prod` refuses to start** with a `dev-only` signing secret, with
  `generation.require_citations` off, or with `ingest.parser=linear`. This is
  deliberate and there is no override — the CI pipeline asserts the refusal.
* **Ingestion happens at startup.** The container is not ready when the port
  opens. The healthcheck has a 90-second `start-period` for that reason; give a
  larger corpus more.
* **`var/` is derived state** — parsed pages, figure crops, embedding caches —
  rebuilt from `data/corpus/`. It is not in `.gitignore` by accident. If
  something looks stale, delete it and re-ingest.
* **Rate limiting is in-process.** With N replicas the effective limit is N
  times the configured one. For a real shared limit, put it at the gateway or
  back `SlidingWindowRateLimiter` with Redis.
* **The corpus is a mount, not part of the image.** `configs/` and `data/` are
  copied into the image so it runs out of the box; both are meant to be
  replaced. `MM_REPO_ROOT` is what tells an installed wheel where they are, and
  a deployment without it fails with an instruction rather than an empty index.
* **Secrets never appear in logs or health output.** `insecure_defaults()`
  reports the signing secret by *name and length*, never by value.

---

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| Answers are fluent but cite no figures | Figures not retrieved. Check `mr status` → `index.figure`; if it is 0, ingestion never produced them | `mr ingest --env <env>`, then `mr figures`. If still 0, the layout pass is not finding images — go to "Bringing up a new document type" |
| A figure is retrieved but the answer is wrong | The chart was misread | `mr figures --env <env>` and compare the read values to the image; if `conf` is low the reader was guessing — it should have declined |
| `matched_on` says `caption` for everything | The joint space is contributing nothing | Check `embeddings.joint_provider`; with `clip`, confirm the extra is installed and the model loaded — it falls back silently otherwise |
| Sentences from two columns run together | Column detection failed | `mr parse <pdf> --compare`. Adjust `ingest.min_column_gap`. If both extractions look identical, the PDF is single-column with wide tabs |
| A block reads like a fragment (`"basis."`) | A full-width line split at the gutter | Should be handled by `baseline_crosses_gutter`; if it recurs, the gutter is narrower than `min_column_gap` and the gap test is mis-scaled |
| The whole page came back as one table | The unruled strategy ran over prose | Confirm with `mr tables`. The aligned-region guard should prevent it; if a page defeats it, disable the unruled strategy for that corpus |
| A caption appears twice in the text | The caption was not consumed by its figure | `associate_caption` did not match: raise `ingest.caption_max_gap` or lower `caption_min_overlap`, then re-ingest |
| `visual_grounding` is 1.000 and nobody believes it | The golden set may have leaked | `pytest tests/unit/test_eval.py -q`. The ablation test is the answer to this question |
| Eval passes locally, fails in CI | Stale `var/` locally, or an unregenerated corpus | `rm -rf var/ && python scripts/make_corpus.py && mr eval --env test` |
| Every question abstains | Empty or wrong corpus | `mr status` → `corpus_pdfs`. Zero means `MM_REPO_ROOT` or `ingest.corpus_dir` is wrong |
| Nothing abstains, including nonsense | Abstention thresholds too permissive | Check `generation.abstain_below`; verify with golden example `R01` |
| `/ask` returns 401 with a valid-looking token | Audience, issuer or `exp` | All three are verified and `exp` is required. The reason is logged, never returned |
| `/ask` returns 422 for a real question | Sanitisation removed too much | The question was mostly instruction-style framing. `sanitise()` strips rather than rejects; under 3 characters remained |
| Responses are large and slow | Inline base64 images | Lower `generation.max_images`, or switch `generation.inline_images` to `url` and serve from `/images/{name}` |
| Container is healthy but answers nothing | Ingest failed after startup | `docker logs` for `ingested`; `blocks=0` means the corpus mount is empty or unreadable |
| A figure crop is blank | The page rendered before its images | Delete `var/` and re-ingest. If it persists on one PDF, that PDF's images are in a form Pillow could not decode — the note is in `mr ingest` output |

---

## Runbook: "the answers stopped citing figures"

The page you will actually get woken for.

1. `curl -s localhost:8000/status | jq '.index'` — is `figure` non-zero? If
   zero, ingestion is the problem, not retrieval. Re-ingest.
2. `mr search "<the question that failed>" --env <env> --json | jq '.[] | {modality: .chunk.modality, matched_on}'`
   — are figures in the candidate list at all?
3. If they are in the list but not in the answer: fusion or the rerank is
   burying them. Check `retrieval.weight_figure` and
   `retrieval.min_figures_when_visual` against what is deployed —
   `mr status` prints the live values.
4. If they are not in the list: the joint space. Check
   `multirag_matched_on{signal="image"}` over the last day; a cliff means the
   embedder changed or its model failed to load.
5. If nothing has changed on your side, check `multirag_degradations` — a
   provider outage degrades reranking and description quality, which can push
   figures below prose without anything else looking wrong.
6. Reproduce offline before changing anything:
   `MM_VISION__PROVIDER=offline mr ask "<the question>" --env dev`. If the
   offline path answers correctly, the problem is the provider, not the
   pipeline.
