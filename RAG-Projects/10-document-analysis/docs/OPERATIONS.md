# Operations

Running this in front of real contracts and real reviewers. Procedures, because
the failures here are specific and most of them produce no stack trace.

---

## The one paragraph to read first

Three things go wrong quietly in this system. Everything else announces itself.

**The review queue stops being worked.** Extraction keeps running, fields keep
being flagged, and nobody looks. Six weeks later there are nine hundred entries
and the register is full of values nobody checked — which is worse than having
no review step, because the audit trail says there is one.

**The confidence threshold drifts out of calibration.** Set too high, everything
is flagged and reviewers start approving without reading. Set too low, nothing
is flagged and the queue looks healthy because it is empty. Both look fine on a
dashboard. The signal is the **correction rate**: of the fields a human looked
at, how many did they change. Section 3 has the procedure.

**Anchors go stale after a re-render.** A document re-exported by a different
system has different coordinates. The values stay right and the citations start
pointing at the wrong paragraph, silently. `di verify` catches it and
`docint_anchor_drift` is the series to alert on.

---

## 1. Adding an extraction schema for a new document type

Say invoices arrive, or insurance policies, or SOC reports. The work is the same
shape every time.

**1. Add one real example to the corpus first.** A schema written without a
document in front of you encodes what you imagine the documents say.

**2. Write the pydantic model** in `src/docint/schemas/<type>.py`. Two rules:
every field optional (a schema that requires a field it cannot always find
forces the extractor to guess), and every value that has a unit carries it
(`Money`, not `float`).

**3. Write the `FieldRule` list.** For each field:

```python
FieldRule(
    name="excess_amount",
    kind=Kind.MONEY,
    description="The policy excess per claim.",
    patterns=[
        r"(?i)excess[^.]{0,80}?(?:of|is)\s*(?P<value>[^.;]{3,60})",
    ],
    clause_hints=("excess", "deductible", "claims"),
    base_confidence=0.85,
)
```

Order the patterns most explicit first. Treat `clause_hints` as a hint: the
engine searches hinted clauses first and the whole document second, paying a
confidence penalty. Do not be tempted to restrict — the field you are sure lives
in one clause will turn out to live in a recital.

**4. Write the cross-field rules.** This is the part that is easy to skip and
the part that earns its keep. What two fields, each plausible alone, are
impossible together? For an invoice: net + VAT ≠ gross. For a policy: cover
start after cover end. Add them to `extract/validate.py` with a *named* rule and
the `fields` tuple populated, so the review UI can show both values.

**5. Route the document type.** `schema_for()` in `service.py` maps a document
to a schema — by filename prefix today, by content in a real deployment.

**6. Add golden cases.** At least: one field per rule with its expected page and
clause, one contradiction the document contains on purpose, and one question.
Anchors and routing are gated at 1.0, so a new case must anchor correctly or the
build fails.

**7. Bump `extraction.extractor_version`.** New logic is a new opinion about
every document. The version is stored on every record, and existing human
decisions made against the old version are re-queued rather than carried
forward.

**8. Re-baseline in its own commit.** `di eval --env test --write-baseline`.

---

## 2. How a reviewer actually works the queue

What a reviewer does, twenty times an hour, in about forty seconds each.

**Open the queue.** `GET /review`, or `di queue`. Ordered by confidence
ascending, so the least-evidenced values come first. The last column says why
each one is there.

**Open a field.** The page shows four things and nothing else: the extracted
value, why it was flagged in plain words, the quoted source sentence, and the
page image with a box around the exact rectangle the value was read from.

**Decide.**

* The box contains the value and the value is right → **Approve as extracted**.
* The box contains the value and the value is wrong (the system misread it) →
  **Save correction** with the right value and a note.
* The box contains something else entirely → the *anchor* is wrong. Correct the
  value if you can see it elsewhere, and note "anchor wrong" — that note is what
  turns a one-off into a pattern somebody investigates.
* The document genuinely contradicts itself (`sow-harbourgate.pdf` and its
  impossible dates) → this is not a system error. Go back to the source: the
  counterparty, the deal file, the amendment nobody filed. Correct with the real
  value and record how you established it.

**Type the value as the field holds it.** `2027-01-12` for a date, `GBP
1,200,000` for a cap, `45` for a number of days. The correction is read as the
field's own type and becomes the value every query and export uses; if it cannot
be read that way it is refused with the reason, rather than stored as text that
no predicate would ever match.

**Name yourself.** The field is required. An approval with no identity is a
status change, not an audit trail, and "who checked this" is the first question
of any compliance review.

Two things worth telling a new reviewer explicitly:

*A flagged field is not necessarily a wrong field.* Roughly half of what a
well-tuned queue contains is correct. The job is confirmation, not repair.

*A high-confidence field in the queue was flagged by a cross-field rule, not by
doubt about the value.* Both dates in the SOW are correct readings; it is their
relationship that is impossible. The page shows both, and the decision usually
belongs to whoever owns the contract rather than to the reviewer.

---

## 3. Tuning the confidence threshold from correction rates

The default is 0.80 and it is a starting point, not a truth. The only defensible
way to set it is from what reviewers actually change.

**Collect at least two hundred decisions.** Below that the buckets are noise.

```bash
di audit --env prod --export /tmp/decisions.jsonl --no-redact
jq -r 'select(.event=="review_decision") | [.confidence, .decision] | @tsv' /tmp/decisions.jsonl \
  | awk '{ b=int($1*10)/10; n[b]++; if ($2=="corrected") c[b]++ }
         END { for (k in n) printf "%.1f  n=%-5d corrected=%.0f%%\n", k, n[k], 100*c[k]/n[k] }' \
  | sort
```

You get something like:

```
0.5  n=41    corrected=61%
0.6  n=88    corrected=44%
0.7  n=132   corrected=23%
0.8  n=96    corrected=7%
0.9  n=54    corrected=2%
```

**Read it as a cost decision, not an accuracy one.** Each bucket's correction
rate is the probability that reviewing a field at that confidence changes
something. Below the threshold you pay a reviewer's minute; above it you accept
that rate of error into the register.

* If the bucket just above your threshold corrects at more than a few per cent,
  the threshold is **too low** — errors are getting through.
* If the bucket just below corrects at almost nothing, the threshold is **too
  high** — reviewers are confirming values that were already right, which is how
  a queue teaches people to click Approve.

For the table above, 0.80 is about right: 7% at the boundary, 2% above it.

**Then look per signal**, which is what the named signals are for:

```bash
jq -r 'select(.event=="review_decision") | .decision' /tmp/decisions.jsonl | sort | uniq -c
```

Cross-reference with `di explain <doc> <field>` on a sample. If everything
carrying `words_only` gets corrected, the word-number parser needs work rather
than the threshold. If `outside_hinted_clause` fields are almost always right,
that penalty is too harsh and is filling the queue with nothing.

**Change one thing, in its own commit, and re-baseline.** A threshold and a
penalty moved together cannot be attributed.

---

## 4. A document that fails parsing entirely

An image-only PDF raises `ScannedDocumentError` and is **skipped, loudly** —
recorded in `di status` under `skipped` and in the audit log. It is not ingested
as an empty document, because a contract in the store with zero clauses is one
that every structured query silently excludes.

**Confirm it is a scan:**

```bash
python -c "
import pdfplumber, sys
with pdfplumber.open(sys.argv[1]) as pdf:
    for i, p in enumerate(pdf.pages, 1):
        print(i, len(p.extract_words()), 'words', len(p.images), 'images')
" /path/to/document.pdf
```

Zero words and one large image per page is a scan. Zero words and zero images is
a corrupt or encrypted file — check `pdf.is_encrypted` before anything else.

**OCR it, keeping the coordinates.** The point of this system is anchored
extraction, so OCR must produce a *searchable* PDF with a text layer positioned
over the image — not a text dump. `ocrmypdf` does this:

```bash
pip install 'docint[ocr]'
ocrmypdf --rotate-pages --deskew --output-type pdfa input.pdf output.pdf
di ingest --env prod        # output.pdf now parses like any other document
```

**Treat OCR'd documents as lower-confidence by policy.** OCR mis-reads digits —
`1,200,000` and `l,2OO,OOO` — and every number in a contract matters. Run them
under a higher threshold:

```bash
DI_REVIEW__CONFIDENCE_THRESHOLD=0.95 di ingest --env prod
```

and tell reviewers which documents came through OCR, because the failure mode is
different: not "the wrong sentence" but "the right sentence with a wrong digit".

**If OCR is not available**, `DI_PARSING__ALLOW_EMPTY=true` ingests the document
as an image-only record. It is refused in `prod` for the reason above; use it in
a staging environment to inventory what needs OCR, never to make a corpus look
complete.

---

## 5. Exporting an audit trail for a compliance request

A typical request is "everything you did with the Calderdale contracts between
March and June, including who reviewed what".

```bash
di audit --env prod --verify                       # always first
di audit --env prod --export /secure/calderdale.jsonl \
         --since 2026-03-01T00:00:00Z --doc msa-northwind
```

**Verify before exporting, every time.** An export from a chain that is already
broken is worse than no export: it looks authoritative and is not. If
verification fails, stop and follow the runbook below — do not export "the good
part".

**The export is redacted by default.** Emails, phone numbers, IBANs, company and
NI numbers in quotes and reviewer notes become `[REDACTED:email]` and so on.
`--no-redact` is a deliberate act and is itself recorded in the log.

**Redaction does not cover names, addresses or free-text personal details.**
`di redaction` prints the blind spots. An export leaving the organisation needs a
human read of the notes field — reviewers write things like "spoke to Jane at
the client" — and that check is short precisely because the structured
identifiers are already gone.

**What an export contains,** so you can say so in a covering letter: every
ingestion with the document hash; every extraction with its extractor and prompt
versions, model name and result fingerprint; every auto-acceptance; every review
decision with the reviewer's identity, timestamp, old value, new value and note;
every question asked and by whom; and every previous export.

**Reproducing a historical extraction** is what the versions are for:

```bash
sqlite3 var/docint.sqlite \
  "SELECT extraction_id, extractor_version, prompt_version, model_name, fingerprint, created_at
     FROM extractions WHERE doc_id='msa-northwind' ORDER BY created_at"
```

Check out the matching tag, set `DI_EXTRACTION__EXTRACTOR_VERSION` to the
recorded value, re-run, and compare fingerprints. Identical fingerprints are the
claim that the process is reproducible; that is what an auditor is really asking
when they ask whether it is.

---

## 6. Monitoring

| Series | Watch for |
|---|---|
| `docint_review_queue` | Monotonic growth. Nobody is working the queue. |
| `docint_review_decisions_total{decision="corrected"}` ÷ all decisions | The correction rate. Under ~5%, the threshold is too high; over ~30%, extraction quality has dropped. |
| `docint_fields_total{status="auto_accepted"}` ÷ all fields | A sudden rise means the threshold moved or the graders stopped firing. |
| `docint_validation_issues_total{rule=...}` | A rule firing on nearly everything is usually a wrong rule, not a corpus of errors. A rule that stops firing entirely is the dangerous one. |
| `docint_anchor_drift_total` | Any non-zero value. Citations have gone stale. |
| `docint_scanned_documents_total` | Documents skipped for OCR. |
| `docint_watermark_glyphs_total` | A jump means a new document template with an overlay — check the parse. |
| `docint_field_confidence` (histogram) | A shift in the distribution is a change in extraction behaviour, visible before any accuracy metric moves. |
| `docint_redactions_total{pattern=...}` | Zero on exports that should contain identifiers means redaction is misconfigured. |

Alerts. Note the `_total` suffixes — a Prometheus counter named
`docint_answers` is *exposed* as `docint_answers_total`, and an alert written
against the bare name matches nothing and stays green forever.

```yaml
- alert: ReviewQueueNotBeingWorked
  expr: docint_review_queue > 50 and rate(docint_review_decisions_total[24h]) == 0
  for: 24h
  annotations:
    summary: "Fields are being flagged and nobody is deciding on them"

- alert: AnchorsHaveDrifted
  expr: increase(docint_anchor_drift_total[1h]) > 0
  for: 5m
  annotations:
    summary: "A stored citation no longer resolves to its quoted text — run di verify"

- alert: ValidationStoppedFiring
  expr: |
    sum(increase(docint_validation_issues_total[7d])) == 0
    and sum(increase(docint_extractions_total[7d])) > 20
  for: 1d
  annotations:
    summary: "No cross-field rule has fired in a week across 20+ extractions"

- alert: CorrectionRateCollapsed
  expr: |
    sum(rate(docint_review_decisions_total{decision="corrected"}[7d]))
      / sum(rate(docint_review_decisions_total[7d])) < 0.05
  for: 2d
  annotations:
    summary: "Reviewers are approving nearly everything — the threshold is probably too high"
```

Also sample: read twenty review decisions a week, notes included. Every quiet
failure in this repository's history was visible in a handful of transcripts long
before it was visible in a number.

---

## 7. Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| The highlight box is one paragraph off | A coordinate flip applied twice, or applied with the wrong page height | `BBox` is top-left throughout; `to_pdf_space()` is the only conversion and is used only when drawing into a PDF. Check any new rendering code |
| Every anchor on a template reports as drifted | The document was re-rendered by a different producer | `di verify` lists them. The quote makes them re-findable — re-extract those documents; the values will be unchanged and the boxes updated |
| Body text contains stray capital letters | A watermark or stamp whose glyphs survived the filter | `drop_decorative` catches rotated per-glyph overlays. A single unrotated large text run needs a page-region exclusion — add it in `blocks_for_page`'s `mask` |
| A whole page came back as one table | pdfplumber's whitespace strategy ran over prose | `looks_like_a_table` should prevent it. Symptom is missing *paragraphs*, not a bad table, because the region is masked out of the text stream |
| No clauses detected in a contract | An unrecognised numbering scheme | `di extract <doc>` and look at the clause column. Add a pattern to `PATTERNS` in `parsing/clauses.py`, most specific first, and add a case to `test_numbering_schemes` |
| Clause labels are right but citations name the parent | `clause_containing` returned a shallow clause | It picks the deepest match; if a clause's box is wrong the depth ordering breaks. Check for a clause spanning a page break |
| A field is always extracted from the wrong clause | `clause_hints` are matching the wrong heading | `di explain <doc> <field>` shows where it was found. Tighten the hints, or make the first pattern more explicit |
| A field is never found in one template | The drafting convention differs | Add a pattern. Resist restricting `clause_hints` to "fix" it — that breaks the templates that currently work |
| The queue is enormous | The threshold is too high, or one rule fires on everything | `docint_validation_issues_total{rule=...}` first — a runaway rule is the usual cause and is a five-minute fix |
| The queue is empty and the register looks too clean | The threshold is too low, or validation is disabled | Check `DI_REVIEW__REVIEW_ON_VALIDATION_ERROR`; then §3 |
| A reviewer's correction disappeared after a re-run | The extractor version changed | Decisions made against a different version are re-queued by design, not lost — they are in the `reviews` table and in the audit log |
| `di eval` exits 2 with "holds human review decisions" | The store being evaluated has been reviewed | The golden set describes the extractor's unaided output. Run `di eval --env test`, or point `DI_STORE__SQLITE_PATH` at a fresh file. Exit 2 is unscorable, not a failing gate (which is exit 1) |
| A correction shows in the review UI but not in an answer | A value column was not updated | A correction writes `value_json`, `value_number` and `value_text`; predicates read the numeric column. Compare the three for that field before suspecting the query |
| A correction was refused with "is not a number" / "cannot be corrected from a text box" | The text could not be read as the field's type, or the field is a list | Type it as the field holds it (`2027-01-12`, `GBP 1,200,000`, `45`). A list-valued field is fixed in the rule, not from the form — the message says which |
| Re-extraction creates a new record every time | Something in the fingerprint is not stable | It covers values, anchors, confidences and statuses, not timestamps. A non-deterministic provider (`temperature > 0`) will do this |
| `di audit --verify` reports a broken chain | A line was edited, inserted or removed | See the runbook below |
| A structured question returns fewer documents than expected | The field was never extracted for those documents | `di queue` — they may be sitting in review. A `NEEDS_REVIEW` row is still in the store and still queryable; an absent field is not |
| A structured question fell through to retrieval | No shape matched | `di shapes` lists the recognised forms. The answer's `source` field says `retrieval`, which is the signal that it is relevant rather than complete |
| Financial figures are out by a factor of 1000 | The units note was not found | `units_not_stated` should be firing. If the note is phrased unusually, add it to `UNIT_PHRASES` |
| Every subtotal fails reconciliation | Deductions are being subtracted instead of added | "(19,280)" already means minus nineteen thousand |
| A cap comparison mixed currencies | Expected, and reported | The answer carries the caveat. `Money` keeps the currency precisely so this can be said rather than hidden |
| `di ask --json | jq` fails with "Extra data" | Something is logging to stdout | Diagnostics go to stderr; check any new `print()` |
| Health is 503 in dev | The development signing secret | That is the check working. Set `DI_JWT_SECRET` |
| A PDF fails with `ScannedDocumentError` | It is an image | §4 |

---

## 8. Runbook: "the audit chain is broken"

Treat this as an integrity incident until proven otherwise.

1. **Stop writing.** Take the service out of rotation. Every further entry
   extends a chain whose history is in question.
2. **Copy the file** before touching anything: `cp var/audit.jsonl
   /secure/audit-$(date +%s).jsonl`.
3. **Find the break.** `di audit --verify` names the line number. Everything
   before it is intact and verifiable; everything from it onward is unproven.
4. **Read the lines either side.** Most breaks are operational rather than
   malicious: a log-rotation tool truncating the file, a rsync copying it
   mid-write, two processes writing concurrently, an editor stripping a trailing
   newline.
5. **Cross-check against the database.** The `reviews` and `extractions` tables
   hold the same facts with their own timestamps. If they agree with the entries
   after the break, you have corroboration; if they disagree, you have a
   finding.
6. **Do not repair the chain.** Re-hashing to make verification pass destroys
   the only evidence that something happened. Start a new file, record the break
   in it as its first entry with the old file's final hash, and keep the old
   file.
7. **Fix the cause**, then prevent it: ship the audit log to write-once storage
   (S3 Object Lock, an append-only syslog sink, or a WORM volume). The chain is
   tamper-*evident*; an append-only medium is what makes it tamper-*proof*, and
   that is where this belongs in production.
