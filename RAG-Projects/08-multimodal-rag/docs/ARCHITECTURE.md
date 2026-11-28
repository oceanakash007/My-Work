# Architecture

How a PDF becomes a cited, visually grounded answer — and, more usefully, why
each stage is shaped the way it is and where it stops working.

---

## The shape of it

```mermaid
flowchart TB
    subgraph ingest["ingestion — once per document"]
        PDF[PDF] --> LAY["layout pass<br/>columns · lines · blocks · reading order"]
        LAY --> TXT["text blocks<br/>heading · body · caption · footer"]
        LAY --> TAB["tables<br/>ruled + whitespace-aligned"]
        LAY --> FIG["figure crops<br/>PNG per figure"]
        FIG --> READ["chart reader<br/>bars · lines · refusals"]
        READ --> DESC["description<br/>one VLM call per figure"]
    end

    subgraph index["two vector spaces, deliberately not one"]
        TXT --> TE["text space<br/>dense + IDF-lexical"]
        TAB --> TE
        DESC --> TE
        FIG --> JE["joint space<br/>image ↔ query"]
    end

    subgraph query["per question"]
        Q[question] --> TC["text candidates"]
        Q --> IC["image candidates"]
        TE --> TC
        JE --> IC
        TC --> RRF["reciprocal rank fusion<br/>+ per-modality weights<br/>+ figure floor"]
        IC --> RRF
        RRF --> RR["cross-modal rerank<br/>one scale over text and images"]
        RR --> GEN["generation<br/>markers handed in, not invented"]
        GEN --> ANS["answer<br/>citations · inline images · degradations"]
    end
```

Three things in that diagram are the whole design: the figure branch stays a
*figure* all the way to retrieval instead of being flattened into a sentence;
the two vector spaces are never compared numerically; and the description is
produced at ingest, so nothing in the query path depends on a vision model
being up.

---

## 1. Layout, and what naive extraction costs

`pdfplumber`'s `extract_text()` walks characters in document order. On a
single-column page that is the reading order. On a two-column page it is not,
and the failure is worse than scrambling — it is *fluent* scrambling.

Page 1 of `data/corpus/annual-load-report.pdf`, naively:

```
Peak system demand is the single figure around Data quality remains the principal caveat. Two
which the whole capital plan is built. It is measured at substations reported estimated rather than metered
the transmission interface in half-hour settlement values for part of the year following a telemetry fault,
```

The same page through the layout pass:

```
col=0 'Figure 1: System peak demand by year (2019-2024), revised basis.'
col=0 'Peak system demand is the single figure around which the whole capital plan is built…'
col=1 'Data quality remains the principal caveat. Two substations reported estimated rather…'
col=0 'Northwind Grid — Annual Load Report 2024 — page 1'
```

`mr parse <pdf> --compare` prints both. The first version is not merely ugly:
"the single figure around Data quality remains the principal caveat" is a
grammatical sentence that will embed, retrieve and be cited like any other.
Layout-aware ingestion is not a formatting nicety; it is the difference between
evidence and plausible noise.

### Columns are found in two dimensions

A gutter is a vertical strip that no word touches. The obvious implementation
is a one-dimensional histogram of word coverage across x, and it breaks on the
first wide line: one caption, one long heading, one full-width table row covers
the gutter and the page collapses to a single column.

That is not hypothetical. Lengthening one caption from *"System peak demand by
year"* to *"…by year (2019-2024)"* merged the two columns of the sample report
and reproduced, inside the parser, the exact interleaving the parser exists to
prevent.

So coverage is measured per `(x-bin, y-band)` and a strip counts as a gutter
when it is empty in all but a small fraction of occupied bands
(`max_band_occupancy = 0.12`). A few wide lines cannot close a gutter that most
of the page keeps open.

### Words are bucketed before lines are grouped

Order of operations, and the most expensive thing to get wrong. Group lines
first and column 0's line merges with column 1's line beside it, because they
share a baseline — the interleaving reappears *inside* the layout parser.
Assign words to columns first and the two lines are never candidates to merge,
because they are never in the same bucket.

### …except for lines that really do cross the gutter

The mirror-image bug, found later: bucketing word by word split the Figure 1
caption at the gutter and left its last word as a separate block reading
`"basis."` — a meaningless fragment, indexed and retrievable as a source.

A full-width line and two side-by-side lines look identical to a pass that
considers words one at a time. The signal is the **gap at the gutter**: a line
running across the page continues over it with ordinary word spacing; two
column lines are separated by the whole gutter, which is at least `min_gap`
wide by construction. `baseline_crosses_gutter()` measures exactly that, and
`tests/unit/test_layout.py` pins both directions — the caption stays whole
*and* the two body lines stay apart.

### Captions

Matched to figures by vertical proximity plus horizontal overlap, below
preferred over above (`associate_caption`). Overlap matters: a caption 20
points under a figure but off to one side belongs to something else. A caption
consumed by a figure or a table is removed from the text stream — emitted
twice, it is chunked, embedded and retrieved as though two sources had said the
same thing.

---

## 2. Tables as tables

Two strategies, because two kinds of table exist in the wild.

**Ruled** tables are found from their rule lines — reliable, and `pdfplumber`
does it well.

**Whitespace-aligned** tables have no rules at all. `pdfplumber`'s whitespace
strategy, run over a whole page, cheerfully returns the entire page as one
29-row "table" and masks all the prose out of the text stream. So the unruled
strategy runs only over *aligned regions*: runs of three or more consecutive
lines sharing at least three x-start positions. A candidate is then accepted
only if it is rectangular, mostly short cells, and — for unruled — at least 30%
numeric.

Every table is kept **twice**:

* as `rows`, so `mr tables` can print it and an agent can index into it;
* linearised into sentences — *"For District Northern, Mean restoration (min)
  is 142, Crews dispatched is 38, Repeat rate is 0.11."* — because that is what
  survives embedding.

A flattened table (`Northern 142 38 0.11`) embeds as a bag of numbers with no
idea which column each belongs to, and retrieves for any question mentioning
any of them.

---

## 3. Reading a chart from its pixels

`vision/chart.py` finds the plot area, isolates the dominant chromatic colour
as the series mask, and then decides what it is looking at:

* fill ratio above 0.6 → **bars**: column heights become values, ordered
  extremes become the ranking;
* otherwise → **line**: the topmost lit pixel per column becomes the series,
  and its slope becomes a trend;
* neither → **not a chart**: blank fraction above 0.5 → `diagram`, else
  `photo`, and no values at all.

Values come back in `axis-relative` units unless the axis is labelled. That is
a deliberate refusal to invent precision: *"the shortest bar is Pumped"* is
true and useful; *"Pumped is £34/MWh"* would require reading tick labels this
reader does not read.

Bar labels come from the caption (`caption_labels`), which is why captions
listing the series in plot order matter to the sample corpus. With a real VLM
the labels are read off the axis instead and the caption becomes redundant.

The two non-charts are in the corpus on purpose. A reader that returns a series
for a single-line diagram is a reader that hallucinates numbers, and numbers
arrive wearing the authority of a citation. `V09` and `V10` in the golden set
require the refusal.

---

## 4. Two vector spaces, and why they are never averaged

Text chunks live in a text space (dense embedding + IDF-lexical, blended
0.6/0.4 — dense alone misses rare exact terms, lexical alone misses
paraphrase). Figures live in a **joint** space where a question and an image
land in comparable coordinates.

The offline joint embedder is 29 interpretable dimensions: 17 named slots
(`chart_bar`, `chart_line`, `trend_up`, `value_spread`, `has_axes`,
`photographic`, …) plus 12 hue buckets. `image_descriptor()` measures them from
the pixels; `text_descriptor()` projects the question into the same slots
through `VISUAL_LEXICON` — "cheapest" and "lowest" load `value_spread` and
`chart_bar`, "trend" loads `chart_line` and `trend_*`.

This is what makes `mr explain` possible:

```
$ mr explain "which storage technology is cheapest"
  [0] figure  Figure 2   matched=image  text=0.259 image=0.201
  …
joint-space dimensions that matched:
  value_spread       0.3585
```

A 512-dimension CLIP vector cannot tell you that. `MM_EMBEDDINGS__JOINT_PROVIDER=clip`
swaps in real CLIP/SigLIP (the `clip` extra), which is far stronger on natural
images and photographs — and gives up the explanation.

**Where the joint space fails, either implementation.** CLIP-style spaces are
trained on natural images with short captions. They are weak on dense
scientific figures, weak on text *inside* an image, and — the one that bites in
RAG — the image and text sub-spaces are only loosely aligned, so a
text-to-image similarity and a text-to-text similarity are **not the same
quantity**. An image scoring 0.23 is not "worse" than a paragraph scoring 0.38.
Averaging them, or thresholding them together, silently buries every figure.

Which is why the two lists are fused by **rank**, not by score.

---

## 5. Fusion, the figure floor, and reranking

Reciprocal rank fusion:

```
score(d) = Σ  w_modality / (k + rank_in_that_list(d))
```

RRF only ever compares positions within a single list, so the incomparability
above never becomes an arithmetic error. Per-modality weights
(`retrieval.weight_figure`, `weight_table`, `weight_text`) then say how much a
figure's rank is worth relative to a paragraph's.

Even so, a question phrased in ordinary words retrieves plenty of prose and can
push every figure off the end of a short candidate list. So a question the
lexicon marks as visual ("chart", "figure", "trend", "tallest", "cheapest", …)
gets a **figure floor**: at least `min_figures_when_visual` figures are kept.
It is a blunt instrument and it is set to 1 — enough that a visual question
always sees at least one image, small enough that it cannot drown a text
answer.

Every result carries `matched_on`: `image`, `caption`, `text`, or `both`. When
a retrieval looks wrong, this is the first thing to read. "The caption shared a
word" and "the pixels matched" are different bugs with different fixes, and
without this field the investigation starts with guesswork.

**Reranking** then puts everything on one scale. The reranker sees the question
alongside each candidate — the paragraph's text, or the figure's image and
description — and returns one comparable score. With a real VLM this is a
genuine cross-modal judgement; offline it is a deterministic scorer that
prefers images for visual questions. Either way the *ordering* the generator
sees is single-scale, which is the property that matters.

---

## 6. Generation, citation, abstention

The generator is handed the markers; it never invents them. Each piece of
evidence arrives prefixed with the marker it must cite (`[Figure 2]`,
`[Table 1]`, `[Section: Storage Economics Review]`), and `judge_citation_integrity`
fails any answer whose markers do not resolve to retrieved chunks. A citation
that resolves to nothing is worse than no citation: it is a claim wearing a
receipt.

Markers name a *place in a document*, not a chunk, so several retrieved chunks
can share one — the citation list is deduplicated while the context keeps a
line per chunk. Otherwise a four-source answer reports eight sources.

**Abstention is checked before generation, not after.** A generator handed
irrelevant context writes a fluent answer from it, which is the most expensive
kind of wrong: it reads exactly like the right one and carries citations to
prove it. So `unknown_ratio()` measures what fraction of the question's terms
appear in no document at all, and a high ratio with weak retrieval scores
returns a refusal naming the ratio.

**Degradations are returned, not logged.** Every fallback — vision model
unavailable, rerank skipped, description missing — is recorded per request and
serialised with the answer, deduplicated so one outage is one record rather
than one per candidate.

---

## 7. The evaluation, and the test under the test

`visual_grounding` is the metric this system exists for: of the questions
answerable **only** by looking at an image, what fraction were answered
correctly **and** cited a figure. Both halves, or zero.

The subtle failure is in the *golden set*, not the system. If a corpus edit
makes an image-only question answerable from prose, the question stops
measuring anything and the metric keeps reading 1.000. So
`tests/unit/test_eval.py` ablates: every figure is removed from the index and
all eleven image-only questions are re-asked. Each must lose its expected
answer.

That check has already earned its place. The outage table was originally keyed
by cause, with restoration times rather than incident counts — different
numbers, so surely no leak. But linearising the table emits every cause name,
so an answer that merely recited its rows contained the string "Weather", and
the ablation read that as the question surviving without the image. **A leak is
a leak at the level of the label, not the value**: an enumeration of every
candidate is indistinguishable, to a substring test, from having chosen one.
The table is now keyed by district.

---

## What this design is not good at

* **Scanned documents.** There is no OCR anywhere in this pipeline. A PDF of
  page photographs yields figures and no text at all; `mr ingest` will report
  the blocks it did not find, and `mr health` will report an index with no text
  chunks. Adding OCR means adding a stage before the layout pass that produces
  `Word` objects with positions — everything downstream already works in those
  terms.
* **Dense scientific plots.** The pixel reader handles single-series bar and
  line charts. Stacked bars, dual axes, log scales, scatter plots with fitted
  curves: unreadable, and reported as such rather than guessed.
* **Tick-label precision.** Values are axis-relative unless a real VLM reads
  the axis. Rankings and trends are reliable; absolute numbers are not.
* **Cross-page tables.** A table split across a page break is extracted as two
  tables.
* **Rotated or vertical text.** Words are bucketed by horizontal position; a
  sideways table header defeats it.
* **Scale.** The index is in-process NumPy, sized for tens of thousands of
  chunks. Beyond that, the retrieval interface is the seam to put a real vector
  database behind — the fusion, the floor and the rerank do not change.
