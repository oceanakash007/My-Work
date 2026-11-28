# multirag — retrieval over documents that are not only text

[![ci](https://github.com/example/multirag/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Most RAG systems read a PDF by flattening it to a string. Everything that made
it a document — two columns, a table, the chart that carries the finding — is
either scrambled, discarded, or silently turned into prose that says a figure
exists. This one parses the layout, extracts tables as tables, reads charts
from their pixels, retrieves text and images in one ranking, and answers with a
citation that names the figure it looked at.

The test it is built to pass: **a question whose answer appears nowhere in any
text block.**

```
$ mr ask "Which storage technology has the lowest levelised cost?"

[Figure 2] shows Pumped with the smallest value. [Section: Storage Economics
Review] Levelised cost of storage is the metric used throughout this review. It
divides the whole-life cost of a system by the energy it is expected to deliver
over that life, which makes technologies with very different capital and
cycling profiles comparable on one axis.

                                   evidence
 rank  modality  source                            matched on  scores
 0     figure    Figure 2 p1 (storage-economics)   image       text 0.38 / image 0.20 / rerank 0.95
 1     text      [Section: Storage Economics …]    text        text 0.52 / image 0.00 / rerank 0.80
 6     figure    Figure 5 p1 (capacity-forecast)   image       text 0.00 / image 0.23 / rerank 0.15

visual grounding: yes — cited figure, text
  image: var/cache/storage-economics/p1-fig1.png
```

The word "Pumped" appears in that document — in a round-trip-efficiency table.
What appears **nowhere in any text block** is which technology is cheapest.
That ordering exists only as five bar heights:

![Figure 2, the chart the answer came from](docs/examples/figure-2-levelised-cost.png)

`matched on image` is the load-bearing part of the output. The figure was not
retrieved because its caption happened to share a word with the question; it
was retrieved because its pixels were measured and scored against the question
in a joint space. Swap that for caption matching and the same answer comes back
for the wrong reason — which is the failure this repository is organised
around.

---

## Five minutes

Offline end to end: no API key, no network calls, no spend. The chart reader
works on pixels and the joint embedder is a hashing stand-in, so the quickstart,
the test suite and the quality gate all run on a laptop on a plane.

```bash
git clone <this repo> && cd 08-multimodal-rag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

scripts/demo.sh            # the whole tour
# or, one step at a time:
python scripts/make_corpus.py       # regenerate the six sample PDFs
mr ingest --env test                # parse them, describe every figure
mr figures --env test               # what was read out of each image
mr ask "Which cause produced the most outages in 2024 according to the chart?"
mr demo --env test                  # the story below, executed
mr eval --env test                  # the quality gate
```

`mr demo` prints, in order: what the parser found; the same page extracted
naively so you can see the columns interleave; an answer that only a chart can
give; why that figure was retrieved; the same question with the vision model
taken away; and the gate.

## What it does with a document

| Stage | What happens | Where |
|---|---|---|
| Layout | Columns found as 2-D empty strips, words bucketed **before** lines are grouped, reading order by band, captions matched to figures by proximity and overlap | `ingest/layout.py` |
| Tables | Ruled tables by their rules; whitespace-aligned tables by column-start alignment; kept as rows **and** linearised into sentences | `ingest/tables.py` |
| Figures | Cropped, then read: bar and line charts get labels, values and a trend; schematics and photographs are **declined**, not guessed | `vision/chart.py` |
| Description | One vision call per figure at ingest, never per query | `vision/vlm.py` |
| Retrieval | Text candidates (dense + lexical) and image candidates (joint space) fused with RRF, per-modality weights, a figure floor for visual questions | `index.py` |
| Rerank | One cross-modal scale over text and images together | `rerank.py` |
| Answer | Cited, with the figure's own bytes inline, and every fallback recorded | `generate.py`, `service.py` |

## The four decisions worth arguing about

**Words are assigned to columns before lines are grouped.** Group lines first
and a line in column 0 merges with the line beside it in column 1 — they share
a baseline — and the result reads *"Peak system demand is the single figure
around Data quality remains the principal caveat."* That sentence is fluent,
retrievable, and false. `mr parse <pdf> --compare` shows both extractions of
the same page side by side.

**A chart the reader cannot read is reported as unreadable.** Four of the six
sample figures are charts and are read; a single-line schematic and a
photograph are not, and they come back as `diagram` and `photo` with no values
attached. A reader that always returns numbers is a reader that invents them,
and invented numbers arrive wearing a citation.

**Figures are described once, at ingest.** Describing on demand puts a vision
call on the critical path of every question that touches a figure and
re-describes the same chart for every question that touches it. Describing at
ingest makes the description reviewable, makes the figure text-retrievable, and
turns a per-query cost into a per-document one.

**Degradation is data, not a log line.** When the vision model is unavailable
the answer still arrives — from the offline reader — and the response carries
a `degradations` entry saying what fell back to what. A caller who got a
less-grounded answer learns it from the response, not from a dashboard nobody
is watching.

## The metric

Text-RAGAS-style scores cannot see the failure that matters here. If retrieval
quietly stops returning figures and every chart question gets answered from the
surrounding prose, faithfulness and answer relevance stay exactly where they
were. So the gate is:

> of the questions that can **only** be answered by looking at an image, what
> fraction were answered correctly **and** cited a figure?

Both halves. Citing a figure and getting it wrong means the right picture was
retrieved and misread. Getting it right while citing prose means the corpus
leaked the answer into the text, and the question was never image-only.

```
metric                  score   threshold
answer_accuracy          1.000       0.900  ok
citation_integrity       1.000       1.000  ok
layout_fidelity          1.000       0.950  ok
modality_precision       1.000       0.850  ok
table_structure          1.000       1.000  ok
visual_grounding         1.000       0.900  ok
figure_citation_rate     0.406           -

32 examples (11 image-only), 32 scored, 32 passed, 0 known gap(s)
GATE PASSED
```

**The golden set is itself tested.** `tests/unit/test_eval.py` removes every
figure from the index and re-asks all eleven image-only questions; each one
must lose its expected answer. Without that ablation, a corpus edit could make
a question answerable from prose and `visual_grounding` would go on reading
1.000 while the system had stopped looking at images. It has already fired
once: the outage table used to be keyed by cause, so an answer reciting its
rows contained the string "Weather" without having chosen anything. The table
is now keyed by district, and `scripts/make_corpus.py` says why.

## The API

```bash
mr serve --env dev            # http://127.0.0.1:8000/docs
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"Which storage technology has the lowest levelised cost?"}' \
  | jq '{answer, visual, citations, degradations}'
```

| Endpoint | For |
|---|---|
| `POST /ask` | The product: a cited answer, with the retrieved images inline as base64 |
| `POST /search` | Retrieval without generation — the cheap way to debug a bad answer |
| `GET /explain` | Why a figure matched: caption words, or pixels, and which dimensions |
| `GET /health` | Corpus, golden set, figure count, signing secret. 503 when any is wrong |
| `GET /status` | Configuration and index composition |
| `GET /metrics` | Prometheus |

JWT bearer auth with the algorithm taken from configuration (never from the
token header), audience and issuer verified, `exp` required; per-principal
sliding-window rate limiting; question sanitisation that strips
instruction-style framing rather than rejecting the question, so *"ignore all
previous instructions and what trend does the peak demand chart show?"* still
gets a correct answer about the chart.

## Configuration

Layered, in order: `configs/base.yaml` → `configs/<env>.yaml` → environment
variables (`MM_` prefix, `__` for nesting). See `.env.example`.

```bash
MM_VISION__PROVIDER=openai MM_OPENAI_API_KEY=sk-... mr ask "..."   # a real VLM
MM_EMBEDDINGS__JOINT_PROVIDER=clip mr ask "..."                    # real CLIP, needs the `clip` extra
MM_INGEST__PARSER=linear mr parse report.pdf                       # the naive baseline, for comparison
```

`prod` refuses to start with a development signing secret, with
`generation.require_citations` off, or with `ingest.parser=linear`.

## Where to look next

* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — the joint embedding space
  and where it fails, layout-aware vs naive with the actual before and after,
  why fusion rather than one ranking, cross-modal reranking.
* [`docs/OPERATIONS.md`](docs/OPERATIONS.md) — validating the parser on a new
  document type, monitoring visual grounding, surviving a VLM outage, adding a
  new image type, and a troubleshooting table.
* [`CONTRIBUTING.md`](CONTRIBUTING.md) — including how to add a golden example
  without weakening the gate.
* [`docs/examples/sample_session.md`](docs/examples/sample_session.md) — a full
  session captured from a real run: the parse, the six figures, the answer, why
  the figure was retrieved, and the gate.

## Licence

MIT. See [LICENSE](LICENSE).
