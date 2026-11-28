# Architecture

Why every fact in this system carries a rectangle, how the schemas and the
validation rules are built, and where the design stops working.

---

## 1. Why page-level citation is not enough

A general-purpose RAG system cites a document. A good one cites a page. In a
legal or compliance setting, neither is sufficient, and the reason is not
pedantry:

**A page is not an address.** A forty-page master agreement has perhaps twenty
clauses on a page of schedules. "Page 12" tells a reviewer where to start
reading, which is most of the work the extraction was supposed to save. The
address a contract actually has is its clause number — "Section 5.1" — because
that is how the counterparty's email, the variation letter and the dispute
pleading all refer to it.

**A page cannot be verified quickly.** The question a reviewer answers is "does
the document really say the cap is £1.2m?". With a page they read the page. With
a rectangle around eleven words they answer in two seconds. The difference
decides whether human review actually happens or becomes a rubber stamp, and a
rubber stamp is worse than no review because it produces an audit trail
asserting that someone checked.

**A page cannot be re-found.** Documents get re-rendered — a different PDF
producer, a re-export from a document management system, a redacted copy for
disclosure. Coordinates move. An anchor that carries only coordinates becomes
silently wrong; one that carries the quoted text can be re-found and the drift
detected (`di verify`).

So the unit of citation here is the `Anchor`:

```python
class Anchor(BaseModel):
    doc_id: str
    page: int
    bbox: BBox  # the rectangle, top-left origin, PDF points
    quote: str  # the exact sentence, for re-finding after a re-render
    clause_label: str  # "Section 5.1" — the address the document itself uses
    clause_id: str
    block_ids: tuple[str, ...]
```

Enough to highlight the value in a PDF viewer, enough to cite in a memo, and
enough to check a year later against a re-rendered copy.

---

## 2. The pipeline

```mermaid
flowchart TB
    PDF[PDF] --> LAY["layout pass<br/>words → lines → blocks, each with a bbox"]
    LAY --> WM["drop decorative glyphs<br/>(watermarks, stamps)"]
    WM --> CL["clause detection<br/>Section 5.1 · ARTICLE IV · §7.2 · (a)"]
    WM --> TAB["tables<br/>rows AND a bbox per cell"]

    CL --> EX["schema-driven extraction<br/>rules per field"]
    TAB --> EX
    EX --> SPAN["span location<br/>tight bbox around the quoted sentence"]
    SPAN --> CONF["confidence<br/>named signals, each recorded"]
    CONF --> VAL["cross-field validation<br/>dates · reconciliations · currencies"]

    VAL --> POLICY{"review policy"}
    POLICY -->|"confidence ≥ threshold<br/>and no error"| STORE[("structured store<br/>SQLite, versioned")]
    POLICY -->|"low confidence<br/>OR failed rule"| QUEUE["review queue"]
    QUEUE --> HUMAN["reviewer<br/>value · reason · highlighted page"]
    HUMAN --> STORE
    HUMAN --> FEWSHOT["corrections →<br/>few-shot examples"]
    FEWSHOT -.-> EX

    STORE --> SQ["structured questions<br/>a WHERE clause"]
    CL --> RET["clause chunks"]
    RET --> OQ["open questions<br/>retrieval + citation"]

    EX --> AUDIT[("audit log<br/>append-only, hash-chained")]
    HUMAN --> AUDIT
    SQ --> AUDIT
    OQ --> AUDIT
```

Two branches leave the parse, and they stay separate all the way to the
question: structured facts go to a table you can query, prose goes to clause
chunks you can retrieve. Section 6 explains why merging them is the mistake.

---

## 3. Getting the rectangles right

### Coordinates flip exactly once

pdfplumber reports `top` growing downwards from the top of the page. PDF's own
coordinate space grows upwards from the bottom. PIL's image space grows
downwards.

`BBox` is documented as top-left throughout, and `to_pdf_space()` is the only
conversion in the codebase — used only by code drawing *into* a PDF. Rendering
for the review UI needs a scale and no flip. Every misplaced-highlight bug in a
system like this comes from doing that conversion twice, or in two places with
different page heights, and `tests/unit/test_anchoring.py` pins it.

### Span-level, not block-level

`pdfplumber.Page.search()` locates a phrase and returns its box. The extractor
uses it to narrow the anchor from "the paragraph" to "the sentence", and records
which it got: `span_anchored` (+0.03) or `block_anchored_only` (−0.05). The
quote is whitespace-normalised before searching and the pattern joins words with
`\s+`, because the stored text has been through line-joining and de-hyphenation
and no longer matches the page byte for byte — searching literally finds
nothing, which shows up as "every anchor is block-level" rather than as an
error.

### Table cells get their own boxes

A financial fact is one number in one cell. `TableBlock` keeps `rows[r][c]` and
`cell_boxes[r][c]` in the same shape, and the header row's boxes are dropped
along with its text so the two stay aligned — an off-by-one between text and
geometry is what puts a highlight one row above the number it claims to show.

### Watermarks

Rotated overlays — "DRAFT", "CONFIDENTIAL", and this repository's own "SYNTHETIC
SAMPLE" — are rasterised glyph by glyph by most producers, so each letter
arrives as its own word at 40–55pt and interleaves into the body text:

```
'Section 3. Termination L'
'3.1 Either party may terminate this Agreement by giving P the other party...'
```

A liability clause that reads "giving P the other party" is one no reviewer will
trust and no pattern will match. `drop_decorative()` removes glyphs that are both
more than three times the modal body size *and* no longer than two characters.
Both conditions are needed: a cover-page title is large but made of real words,
and the letter "I" in a sentence is short but body-sized.

Its limit is stated rather than hidden: a watermark drawn as one unrotated text
run ("CONFIDENTIAL" as a single 44pt word) is indistinguishable from a title by
size and length, and needs a page-region exclusion instead.

The same filter runs inside `verify_anchor`, because verifying against a
different reading of the page than the one that produced the anchor is not a
verification — that mismatch made every anchor on a watermarked page report as
drifted.

---

## 4. Clause detection

A legal document's structure is its address space, and there is no single
numbering convention. This corpus alone contains three:

```
Section 1. Definitions           named, numbered, titled
3.1 Either party may ...         decimal sub-clause, inline
ARTICLE IV — ENDING THIS ...     roman numerals, em dash, all caps
Schedule 1                       an annex, numbered separately
```

and real sets add `(a)`, `(i)`, `§ 5`, `Clause 4.2.1`, and numbering that
restarts inside schedules. So `PATTERNS` is an ordered list, most specific
first, each producing a **label as printed** and a **normalised** form:

| Printed | Normalised |
|---|---|
| `Section 5.1` | `5.1` |
| `ARTICLE IV` | `4` |
| `§ 7.2` | `7.2` |
| `(a)` | `a` |

Roman numerals are converted because "ARTICLE IV" and "Section 4" are one
address written two ways, and a reviewer searching for one expects the other.
The printed form is kept for display: a citation shown to a human must read the
way the document reads.

A clause owns every block from its heading to the next clause at the same depth
or shallower, so "Section 5" contains 5.1, 5.2 and 5.3 — which is what a reader
means by "what does section 5 say". `clause_containing()` returns the *deepest*
clause covering a rectangle: a fact in 5.1 cited as "Section 5" sends a reviewer
to the right page and the wrong sentence.

**A known gap**, asserted in the tests rather than left to be discovered:
"Effective Date" is defined in the recital, before Section 1, so it belongs to
no numbered clause and does not appear in any clause's `defined_terms`. A
document-level term index covering recitals and schedules is the fix.

---

## 5. The schemas, in full

### Contract

```python
class Party(BaseModel):
    name: str
    role: str  # "Supplier", "Customer", "Contractor"
    registration_number: str  # the join key a real integration uses
    jurisdiction_of_incorporation: str


class Contract(BaseModel):
    doc_id: str
    document_type: str
    parties: list[Party]
    effective_date: date | None
    expiry_date: date | None
    initial_term_months: int | None
    auto_renews: bool | None
    renewal_notice_days: int | None
    termination_notice_days: int | None
    cure_period_days: int | None
    liability_cap: Money | None
    liability_cap_excluded: bool | None  # carve-outs; a cap alone is misleading
    payment_terms_days: int | None
    charges_cap: Money | None
    governing_law: str
    jurisdiction: str
    data_breach_notice_hours: int | None
    insurance_requirement: Money | None
    key_obligations: list[str]
```

Every field is optional. A schema that *requires* a field it cannot always find
forces the extractor to guess, and a guess in a contract register is worse than
a gap: a gap gets investigated, a guess gets relied on.

`Money` is amount plus currency, never a bare float — a cap of 850,000 is
meaningless without knowing which currency, and two caps in different currencies
cannot be compared. Keeping them together is what lets the structured query
"caps above one million" report that it is comparing across currencies instead
of silently doing so.

`liability_cap_excluded` exists because almost every agreement carves out death,
personal injury and fraud. A register showing a £1.2m cap with no note that some
liabilities are uncapped invites exactly the wrong conclusion.

### Financial statement

```python
class LineItem(BaseModel):
    label: str
    value: float
    period: str  # the column header as printed: "2025", "FY24"
    currency: str
    units: str  # "units" | "thousands" | "millions"


class FinancialStatement(BaseModel):
    doc_id: str
    entity_name: str
    statement_type: str
    period_end: str
    currency: str
    units: str
    periods: list[str]
    line_items: list[LineItem]
```

`units` is on every item rather than once on the statement, because a single
document can mix them — accounts in thousands with a remuneration note in units
is entirely normal, and a query summing across them is off by a thousand. Units
are *read* from the statement's own note and scored 0.35 when absent, which
trips the `units_not_stated` error: every figure is then ambiguous by a factor
of a thousand while looking perfectly plausible, so nobody downstream catches
it.

### Rules as data

Fields are found by `FieldRule` entries — patterns, clause hints, a base
confidence — rather than by code, which is what makes adding a document type a
new module rather than a new branch in an extractor.

`clause_hints` is a **hint, not a filter**, and that distinction cost something
to learn. Searching only the hinted clause is precise and brittle:
`effective_date` hints at the Term clause, but every agreement in this corpus
states its effective date in the recital, so a single hinted pass found the
expiry date under "Section 2. Term" and no effective date at all — in all three
contracts. The engine now searches hinted clauses first, then the whole
document, and pays `outside_hinted_clause` (−0.12) when it finds it in the
second pass. The value is right; the evidence for it is weaker than it would
have been in the expected place, and the score says so.

---

## 6. Confidence: what the number is, and what it is not

A number between 0 and 1 attached to an extracted value is the easiest thing in
this domain to fabricate and the most consequential: a threshold is set against
it, a review queue is filled from it, and an auditor will eventually ask what it
means.

**It is not a probability.** Nothing here is calibrated against a labelled
population. A field scoring 0.9 is not "90% likely correct", and presenting it as
one would be a lie with a decimal point.

**It is a weighted sum of named signals**, each recorded on the field:

| Signal | Δ | Meaning |
|---|---|---|
| `contradicted` | −0.30 | another passage gives a different value |
| `model_unsure` | −0.20 | the extraction model reported low confidence |
| `unit_ambiguous` | −0.18 | the unit had to be inferred rather than read |
| `words_only` | −0.15 | a number in words, with no figure to check it against |
| `multiple_candidates` | −0.14 | several passages matched |
| `outside_hinted_clause` | −0.12 | found outside the clause it belongs to |
| `pattern_fallback` | −0.10 | matched a fallback pattern |
| `cross_page` | −0.08 | value and context on different pages |
| `no_clause_context` | −0.06 | no clause structure to check against |
| `block_anchored_only` | −0.05 | only the paragraph could be located |
| `span_anchored` | +0.03 | the exact quoted span was located |
| `model_confident` | +0.03 | the model reported high confidence |
| `defined_term_nearby` | +0.04 | sits beside the defined term for this field |
| `bracketed_figure` | +0.05 | stated as a figure in brackets |
| `in_hinted_clause` | +0.05 | found where it belongs |
| `single_candidate` | +0.05 | nothing else matched |

`di signals` prints this table, because a threshold nobody can inspect is a
threshold nobody can defend, and it is the first question in any model-risk
review.

The properties that matter more than calibration:

* **Explicability** — "0.62: matched a fallback pattern, found outside the
  expected clause, value stated in words" is something a reviewer can act on.
* **Monotonicity** — more corroboration never lowers the score.
* **Tunability** — because the signals are named and counted, the threshold can
  be set from *observed correction rates per signal*. `docs/OPERATIONS.md` gives
  the procedure, and it is the only defensible way to choose the number.

With a real model (`extraction.provider=openai`), the model's self-reported
confidence becomes one more signal rather than the answer. A model's certainty
is famously uncorrelated with its correctness, and using it alone is how a
confidently wrong liability cap gets auto-accepted.

---

## 7. Cross-field validation

Confidence says how well-evidenced one value is. It says nothing about whether
two well-evidenced values can both be true, and that is where the expensive
errors live.

`sow-harbourgate.pdf` states an effective date of 1 June 2026 and an expiry of
12 January 2026. Each is stated plainly, each scores 0.88, and together they are
impossible. No confidence threshold can catch that. A rule can:

| Rule | Severity | Catches |
|---|---|---|
| `expiry_after_effective` | error | a term that ends before it starts |
| `notice_exceeds_term` | error | a notice period longer than the whole term |
| `currency_mismatch` | error | caps quoted in different currencies |
| `too_few_parties` / `duplicate_party_roles` | error | a mis-parsed recital |
| `reconcile_<line>` | error | a subtotal that does not add up |
| `units_not_stated` | error | figures ambiguous by ×1000 |
| `term_unusually_long` | warning | over ten years |
| `notice_unusually_long` | warning | over a year |
| `cap_disproportionate` | warning | cap more than 10× the charges cap |
| `insurance_below_cap` | warning | insured for less than the cap |
| `law_jurisdiction_mismatch` | warning | English law, German courts |

Three principles:

**Contradiction routes to a human, never to a repair.** When a subtotal is out
by 41, the system does not know whether that is a restatement, a rounding
convention or a transcription error — three different remedies. It says which
figures disagree and by how much, and stops.

**Every issue names the fields.** `fields=("effective_date", "expiry_date")` is
what lets the review UI show both values, both anchors and both page images.
"Validation failed" is useless in a queue.

**Warnings are not errors.** An unusually long notice period is worth a look and
is not a contradiction. Conflating them either buries real errors in noise or
trains reviewers to approve without reading — and the second is worse, because
the queue still looks healthy.

Two details worth stating because getting them backwards is so easy:

*Deductions are added, not subtracted.* "(19,280)" already reads as minus
nineteen thousand. Subtracting it doubles the deduction and makes every
statement in the world fail reconciliation.

*Tolerance is 2 units, not 0.* Published accounts round each line
independently, so a subtotal can legitimately differ by about one unit per
component. Two absorbs that and nothing else — the 41-unit discrepancy in
`fs-brightline-2025.pdf` is forty times larger than rounding can explain.

---

## 8. The review policy

```python
threshold   = settings.review.confidence_threshold     # 0.80
error_rules = {issue.fields for issue in issues if issue.severity == "error"}

for field in extraction.fields:
    if field.status in {HUMAN_APPROVED, HUMAN_CORRECTED}:  continue   # never overwritten
    if field.name in error_rules:            → NEEDS_REVIEW ("failed cross-field validation: …")
    elif field.confidence < threshold:        → NEEDS_REVIEW ("confidence 0.70 below 0.80")
    else:                                     → AUTO_ACCEPTED
```

"Auto-accepted" is itself an auditable fact, not an absence of one. An auditor
asking why nobody checked a figure is entitled to an answer, and "it scored 0.98
against a threshold of 0.80, for these recorded reasons" is one.

A field flagged by a rule keeps its high confidence. That is not a bug in the
display: the value *is* well-evidenced, and what is wrong is its relationship to
another value. The review UI shows both numbers for exactly that reason.

---

## 9. Two kinds of question, two mechanisms

**Structured** — *"which contracts have a termination notice shorter than thirty
days"* — is a predicate over a table, and is answered by a `WHERE` clause over
the extracted fields. Answering it by retrieval returns the contracts that *talk
about* notice periods, ranked by similarity: a different set, silently, with the
omissions invisible. In a compliance context that is not a quality issue, it is
a wrong answer with a citation attached.

**Open-ended** — *"what happens to confidential information on termination?"* —
is answered by retrieval over clause chunks, quoting the clause and citing it.

`StructuredQuery` recognises a fixed set of question shapes (`di shapes` prints
them) and returns `None` when none matches, so the caller falls back to
retrieval and the answer's `source` field says which path ran. Deliberately not
a natural-language-to-SQL translator: that is a much larger system with a much
worse failure mode, because a subtly wrong `WHERE` clause produces a confident,
plausible, incomplete answer that nobody can detect by reading it. A fixed set
of shapes can only fail by not matching, and that failure is visible.

Structured results still carry anchors, so a table of answers is as checkable as
a quoted clause.

Retrieval is IDF-weighted lexical over **clause** chunks, which is a domain
choice rather than a limitation: the questions asked of contracts are full of
literal strings ("Section 5.1", "GBP 1,200,000", "seventy-two hours") — exactly
where dense retrieval is weakest — and a compliance answer that depends on which
embedding-model version was loaded cannot be reproduced for an auditor.
`ClauseRetriever` is the seam for a hybrid retriever on a larger corpus; the
anchoring and the citation format do not change.

Generation is extractive by default, and that is also a domain choice: a
paraphrase of a liability clause is a new text nobody agreed to, and a reader
who must rely on it has to read the original anyway.

---

## 10. Storage, versioning and the audit trail

**The structured store** (SQLite) holds one row per extracted field, with
`value_number` and `value_text` beside `value_json` so a predicate can use an
index and an operator rather than a full scan with a JSON parse per row.

**Versions are kept, not overwritten.** Re-extracting writes a new row; the old
one stays. An auditor asking "what did the system say in March" has an answer,
and a store keeping only the latest values does not.

**Idempotency is enforced, not hoped for.** `Extraction.fingerprint()` covers
the doc id, the schema, the extractor and prompt versions, and every field's
value, anchor, confidence **and status** — but not `created_at` or the
extraction id. Re-extracting unchanged bytes produces an identical fingerprint,
and the service records `extraction_unchanged` rather than writing a duplicate.

Including `status` in that hash was a correction. Without it the fingerprint was
blind to routing: changing the review policy so contradictions no longer reached
a human produced the *same* fingerprint, so nothing was re-saved, and the store
kept its old, correct-looking routing while the live policy had stopped flagging
anything. The eval read the stale rows and passed.

**Human decisions survive re-extraction.** A field a reviewer approved or
corrected keeps its status *and its value* when the document is re-processed by
the same extractor version. A decision made against a *different* version is
re-queued rather than carried forward — the conservative direction, since an
unnecessary review costs a minute and a stale correction survives an audit
unnoticed.

The order inside `DocumentService.extract` carries that weight, and it is not
the obvious order:

1. extract,
2. re-apply corrected **values**,
3. validate — so the cross-field rules compare the values now on the record,
4. route,
5. re-apply human **statuses** — so the policy cannot re-flag a field a
   reviewer has already settled.

Steps 2 and 3 were once the other way round, and the result was a saved record
that read `human_corrected`, carried the value the reviewer had rejected, still
carried the contradiction they had resolved, and had their name against all
three. A correction is also read as the field's own type (`coerce_like`) and
written to `value_json`, `value_number` *and* `value_text`: updating only the
text column left every structured predicate — which reads the numeric column —
answering with the pre-correction figure, visibly corrected in the review UI and
in the audit log, and wrong everywhere a decision gets made. A correction whose
text cannot be read as the field's type is refused with the reason, and a
composite field (a list of parties) cannot be corrected from a text box at all.

Correcting a value does not move its anchor: the rectangle and the quote still
point at the sentence the original reading came from, which is where the value
*was* found, and the divergence is recorded in words on the field. `di verify`
therefore stays green, because it checks the quote against the page rather than
the value against the quote.

**The audit log** is append-only JSONL, each entry carrying the hash of the one
before it. Editing or deleting a line breaks every link after it, and
`di audit --verify` reports the line number.

It is **tamper-evident, not tamper-proof**, and the distinction is stated
everywhere it appears rather than glossed: anyone who can write the file can
rewrite the chain from the point of the change. Real tamper-proofing needs
append-only storage or an external notary. What the chain buys is that a change
made *in place* — the thing someone does when covering a mistake rather than
mounting an attack — cannot be hidden.

---

## 11. Where this design stops working

* **Scanned documents.** There is no OCR. An image-only PDF raises
  `ScannedDocumentError` with an instruction rather than returning an empty
  document — because a contract in the store with zero clauses is one that every
  structured query silently excludes. The `ocr` extra and the procedure are in
  `docs/OPERATIONS.md`.
* **The rule-based extractor is corpus-shaped.** The patterns handle the
  drafting conventions in this corpus and will miss unusual phrasings. That is
  the trade for reproducibility; `extraction.provider=openai` swaps in a model
  at one seam, and the anchoring, validation, review and audit layers do not
  change.
* **Redaction is structured identifiers only.** Emails, phone numbers, IBANs,
  company and NI numbers. **Not** names, addresses, or free-text personal
  details — `di redaction` prints the blind spots, because a redactor that hides
  what it cannot do gets trusted for it.
* **Document classification is by filename prefix.** `fs-` means a financial
  statement. A real deployment classifies by content; the seam is `schema_for()`.
* **Months are 30 days.** "Three months' notice" becomes 90 so that "notice
  under 100 days" is answerable at all. The original wording stays in
  `ExtractedField.raw`, and a reviewer always sees what the document said.
* **Single-tenant.** There is no tenant boundary in the store; a multi-tenant
  deployment needs filtering at the query layer, not at the API.
* **Cross-page clauses and cross-page tables.** A clause spanning a page break
  gets a box on its first page only; a table split across pages is extracted as
  two tables.
