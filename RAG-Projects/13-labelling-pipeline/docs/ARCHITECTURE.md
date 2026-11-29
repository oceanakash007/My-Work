# Architecture

The README argues that raw percent agreement measures the imbalance and shows the measurements.
This document is the arithmetic behind the replacement, the alternatives that were rejected and why,
and — at the end — the annotation projects where this design is the wrong one. It assumes you have
read the README.

---

## 1. Shape

```
                  ┌──────────────────────── HTTP (api/app.py) ────────┐
                  │  GET  /queue/{task}        scope: annotate        │
                  │  POST /annotations         scope: annotate        │
                  │  POST /batch               scope: review          │
                  │  GET  /gold/{task}         scope: admin          │
                  └───────────────┬──────────────────────────────────┘
                                  │
                          LabelService (service.py)
                                  │
        ┌─────────────────────────┼──────────────────────────────┐
        │                         │                              │
   Corpus + log              Pipeline                    quality + agreement
   (store.py)               (pipeline.py)            (quality.py, agreement.py)
   items, schemas,        the five gates, in          annotator scores, the
   guideline versions,    order, and the verdict      coefficients, the interval
   append-only            they produce
        │                         │                              │
        └──────────────── adjudicate.py ───────────────────────────┘
                     gold labels, ties, leave-one-out
```

Every entry point — the CLI, the HTTP API, the eval harness, the tests — constructs `LabelService`
and nothing else. A harness that assembles its own aggregation is a harness that can report a green
gate while the served path is broken, and the failure is invisible precisely because both halves
were written by the same person on the same afternoon.

### The batch path, in order

1. **One guideline version**, or refuse (§5).
2. **Score the annotators** — leave-one-out, chance-corrected, plus honeypots (§4).
3. **Remove the suspended ones**, before any coefficient is computed (§6).
4. **Adjudicate**: gold labels, with unresolved as a first-class outcome (§3).
5. **Measure agreement** with a bootstrapped interval, and gate on the lower bound (§2).
6. **Check the composition**: coverage, and the unresolved share.

Step 3 before step 5 is the part that gets reordered by somebody tidying up, and it is the one that
matters most: a straight-liner agrees with the majority class, so leaving them in until after the
verdict means the number that passed the gate was partly produced by the person who was not working.

---

## 2. The coefficients

### Why Krippendorff's alpha rather than Cohen's kappa

Kappa is what reviewers ask for and it cannot express the data. Two reasons:

**Missing data.** Real annotation is not a rectangle. Three people label item 1, two label item 2,
one quits halfway through the batch. Kappa is defined for two annotators who both labelled
everything, so a pipeline built on it drops every partially annotated item — and those are not a
random subset. They are disproportionately the items that were sent for a third opinion, which is to
say the ambiguous ones.

**More than two annotators.** Averaging pairwise kappas is not a coefficient; it weights an item
with five annotations ten times as heavily as one with two, and nothing in the average says so.

Alpha handles both because it is computed from the coincidence of *pairs within each item*, with each
item's pairs weighted by `1/(m_u - 1)`:

```
observed disagreement   D_o = (1/n) Σ_u Σ_{pairs in u} δ² / (m_u - 1)      n = Σ_u m_u
expected disagreement   D_e = (1/(n(n-1))) Σ_c Σ_k n_c n_k δ²_ck
alpha                   = 1 - D_o / D_e
```

`n_c` there is the **plain count** of label c, unweighted, and that is the line a reimplementation
gets wrong. The `1/(m_u - 1)` weight cancels exactly in the marginals of the coincidence matrix:
each unit contributes `n_uc` labels of class c through `(m_u - 1)` pairings each. Applying the weight
to the marginals as well — which looks symmetric with the observed term — gave 0.695 on
Krippendorff's worked example where the hand-computed value is 0.675. Small enough to survive
review, large enough to move a batch across a 0.667 floor. Both numbers are pinned by a test.

Cohen's kappa and Scott's pi are still implemented and reported, for one reason: the gap between
them *is* the annotator bias, and that gap is a diagnosis (§7).

### The interval, and why it resamples items

A point estimate from fifty items is noise. `bootstrap_interval` resamples **items**, 1000 times by
default, and takes percentiles.

Items, not annotations. The annotations within an item are the opposite of independent — that
dependence is the entire thing being measured — so resampling them individually produces an interval
several times too narrow. That is worse than having no interval, because a narrow interval looks like
precision. A unit test asserts the interval on forty items is wide enough to be useless as a
precision claim; an implementation that resampled annotations would report something tight and
"better".

The gate applies the floor to the interval's **lower bound**. A batch at alpha 0.71 whose 95%
interval is [0.52, 0.86] has not demonstrated 0.667, and `prod` refuses to start with that check
off.

A resample can legitimately contain one class only, where alpha is undefined. Those resamples are
dropped, which biases the interval very slightly upward; treating them as zero biases it downward
and invents data. Dropping is the smaller lie and it is stated in the code — and if it happens to
more than half the resamples, the interval is refused outright, because a corpus that lopsided
cannot support one.

### The two paradoxes, reported rather than hidden

**Prevalence.** The same 95%-accurate annotators score alpha 0.82, 0.64 and 0.44 as a task goes from
balanced to 95% one class. Nobody got worse. On a lopsided task, being right 95% of the time is close
to what always answering the majority class would achieve, so the evidence that these annotators can
tell the classes apart is genuinely thin — the coefficient is right, and it is right about something
other than diligence. `prevalence_index` (the gap between the two most common labels' shares) is
printed next to every coefficient so a reader can tell "the annotators are guessing" from "this task
is lopsided". The responses differ: retrain, or resample the pool towards the rare class, or measure
on the subset where the decision is actually made. The response that does not work is lowering the
floor.

**Bias.** Two annotators who disagree about where a threshold sits, while agreeing about the
ordering, produce a low kappa and a high Scott's pi. `bias_index` is that gap generalised: the
largest total-variation distance between one annotator's label distribution and the pooled one, over
annotators with at least ten items. It was originally defined only for the two-annotator case, which
means it read 0.0 on every real corpus — a field that always reads zero is a field nobody looks at.

Low agreement with **low** bias means the annotators are inconsistent: retrain, or simplify the task.
Low agreement with **high** bias means somebody is systematically applying a different reading:
nobody is careless, the guideline means two things, and editing it is the fix. On the shipped corpus
those are 0.02 and 0.28, and the batch verdict says which one it is looking at.

### Ordinal scales

`none < mild < severe` is not three unrelated categories. Nominal agreement charges `none vs severe`
and `mild vs severe` identically, which understates agreement on an ordered scale — on the shipped
severity task, 0.72 nominal against 0.85 ordinal. Pass `Metric.ORDINAL` and the distance is the
squared rank difference, normalised by the scale's span.

The label order must be given. Inferring it from the data — alphabetically, say — would score
`mild < none < severe` and look like it worked, so `LabelSchema.ordinal` is declared and the order
comes from `labels`. Ordinal is also not a free upgrade: with confusions spread across the scale
rather than landing next door, the two metrics agree to within noise, and a test asserts that too. A
coefficient that was higher on *any* data would just be a coefficient with a bonus.

---

## 3. Adjudication

`gold[item] = Counter(labels).most_common(1)[0][0]` is wrong in three ways at once.

**It cannot say "we do not know".** `Resolution.UNRESOLVED` is a first-class outcome with a `None`
label — not the string `"unresolved"`, which ends up in somebody's training set as a class. Two out
of three is a 67% majority and a coin flip away from being the other label; `min_majority_support`
(0.6 by default, 0.67 in prod) is the share required, and it is strictly above 0.5 because at exactly
0.5 a two-two split resolves to whichever label the tie-break favours.

**It treats a tie as a decision.** `most_common` breaks ties by insertion order, which is submission
order, which is nothing. Ties are unresolved, and the ordering of the tally is by weight then by
*label*, so the same annotations produce the same dataset in every process. A test runs the same four
votes in both orders.

**It pools what cannot be pooled.** See §5.

A lowered threshold resolves pluralities and **never** ties. That asymmetry is asserted, because
lowering the dial is the obvious way to make a batch look better and somebody will try it: fewer
unresolved items, a higher resolved count, the same annotations. The unresolved share has its own
threshold (15%) and it is not zero — forcing a label onto every contested item is the failure
`UNRESOLVED` exists to prevent, and a *large* share is the signal that the guideline is ambiguous.

`write_gold` writes the unresolved rows too. Dropping them produces a dataset that looks complete and
is quietly missing exactly its hardest examples, which is how a model ships with a blind spot shaped
like the guideline's ambiguity.

### The review queue

`disagreement_queue` orders unresolved items first, then the weakest majorities, then the most evenly
split. A reviewer's time is the scarcest thing in an annotation project, and an unresolved three-way
split teaches more about the guideline than a 4–1 majority does. An operation that works the queue in
order finds the ambiguous rule rather than relabelling one item at a time.

---

## 4. Annotator scoring, and the circularity

### The mistake

Gold from the majority vote, then "agreement with gold" per annotator. The annotator's own label is
inside the majority they are being compared against, so voting is rewarded — and the inflation is not
a constant offset. It is largest for the annotators who deserve it least, because a careless
annotator's own vote is a larger share of the noise it is being compared against.

`scripts/circularity_demo.py` measures it: a colluding pair that is half the pool scores **1.000**
circular and **0.003** honest.

### Leave-one-out, and the second correction

`leave_one_out_gold` computes, for each annotator, the gold labels from *everybody else*. Items where
fewer than two other opinions remain are **absent** from that annotator's map rather than present
with a `None` label: absent means "no independent consensus to compare against", which is not "the
others could not agree", and code that conflates them charges an annotator for other people's
disagreement.

Then the same correction the corpus-level coefficient gets, applied to one annotator:

```
expected = Σ_labels  P(this annotator says l) × P(the consensus says l)
kappa    = (observed - expected) / (1 - expected)
```

This is the annotator-level prevalence paradox. On the shipped corpus, `eli` — who answers `question`
for almost everything in under two seconds — agrees with the independent consensus **69.6%** of the
time and scores **-0.014** corrected. A raw threshold passes them. Both numbers are on
`AnnotatorScore` and both are printed.

When there is no variance to correct for (this annotator and the consensus both used one label
throughout) the coefficient is *undefined*. The code returned 0.0, and 0.0 reads as "no better than
chance" — which suspended every annotator on a single-class batch for agreeing perfectly. That is now
the flag `no_variance_to_judge`, and a test pins it.

### Honeypots

Items with known answers, seeded into the queue and indistinguishable in the payload: no honeypot
field on the response model, so a future endpoint cannot leak one by accident. This is the only
measurement that does not depend on what anybody else said, and it is *sparse* — every honeypot is a
paid annotation that produces no data.

`honeypot_report` reports per **item** as well as per annotator, because a honeypot nearly everybody
fails is usually a wrong answer key or an item the guideline does not actually determine. Those get
retired. A pipeline that cannot see the difference suspends its whole workforce over a bad question.

### What suspends, and the conjunction rule

| flag | signal | |
|---|---|---|
| `failed_honeypots` | absolute, with enough items behind it | suspends |
| `straight_lining` | unusually fast **and** nearly one label | suspends |
| `no_signal` | corrected consensus agreement at or below chance, no passing honeypot record | suspends |
| `consensus_disputed` | as above **but** a strong honeypot record | flags, loudly |
| `low_corrected_agreement` | below the flag threshold, above chance | flags |
| `unusually_fast`, `nearly_one_label` | one signal only | flags |
| `too_few_items_to_judge`, `no_variance_to_judge` | nothing measurable yet | flags |

Every suspension is an absolute fact or a conjunction. A single-signal check suspends the fastest
good annotator on the team — `hal` in the fixtures is four times faster than the median and the most
accurate person in the batch — and a week later somebody switches the check off, which is worse than
having none because then nobody is looking. `false_suspension_rate` is a gated metric for exactly
this reason.

`consensus_disputed` deserves its own paragraph. An annotator who agrees with nobody has the
strongest suspension signal available, and that is *also* what the one person who read the guideline
properly looks like on a batch where everybody else is wrong together. Overturning the majority needs
better evidence than avoiding suspension does, so the honeypot bar for it is higher
(`disputed_honeypot_accuracy` 0.9, over at least ten honeypots) than the bar for not being suspended
(0.6 over five). A colluder whose item-independent label happened to match 8 of 12 honeypot answers
was being read as the one person in the room who was right, before that distinction existed.

---

## 5. Guideline versions

Every annotation carries the version of the guideline it was produced against, and aggregation
**refuses** to pool versions rather than reporting across them.

This is the most expensive ordinary mistake in annotation projects. The guideline is clarified
mid-batch — a perfectly good thing to do — agreement drops, the team retrains the annotators, and the
annotators were never the problem. There is no way to tell from a coefficient that this is what
happened to it, so reporting is not enough.

The refusal is raised before grouping, so the message names the real cause. Without that, a log
holding two versions failed with "X annotated item Y more than once" — true, and a symptom: the same
annotator labelled that item under each version. An operator reading that message goes looking for a
duplicate-submission bug that does not exist.

Guidelines are keyed by `(task, version)`. Two tasks both calling their first guideline `v1` is
normal, and a single-key dict silently kept whichever loaded last — so `lq guidelines` showed the
severity guideline's summary against the triage annotations, and `Corpus.write` dropped a guideline
row from the committed corpus. Both were found by reading the output of a command nobody had checked
against its input.

---

## 6. The store

JSONL, deliberately. An annotation store has one hot path (append one row) and one cold path (read a
batch). A database is the right answer at a scale this repository is not about, and choosing one here
would put a schema migration between the reader and the argument.

Two properties are enforced at the boundary rather than trusted:

**Labels are validated against the schema**, and the failure is re-raised as a `StoreError` so the
HTTP layer answers 400 rather than 500. An out-of-schema label is a bug in the annotation tool or a
stale guideline; accepted silently, it puts a class in the dataset that no model consumer knows
about.

**Duplicate items are detected by content, not by id.** The same text arriving twice under two ids
means one annotator labels it twice, the pair reads as independent agreement, and every coefficient
over the corpus is inflated by an unmeasured amount.

The log is **append-only**. An annotation is a record of what somebody said at a time, and editing
one destroys the only evidence about how a gold label came to be. A correction is a *new* annotation,
and since aggregation refuses a duplicate annotator on an item, the correction has to be explicit
rather than silent.

The committed `data/` is generated by `scripts/make_corpus.py` and verified byte for byte by
`--check` in CI and a pre-commit hook. Generated *and* committed is the only arrangement that works:
the golden set asserts numbers read out of this data, so a hand-edited row would make the gate
quietly wrong, and a corpus generated at test time could not be asserted against at all. Its
timestamps are derived from a fixed epoch rather than the wall clock, because a fixture that differs
on every run makes `--check` fail, and a check that fails for no reason gets deleted.

---

## 7. Where this design stops working

Stated plainly, because a design document that lists only strengths is a sales page.

**Collusion at half the pool defeats leave-one-out.** With two careful annotators and two colluders,
every annotator's "independent consensus" is decided by the other three, two of whom are whoever they
are. Everybody scores near zero, everybody is suspended, and the batch is rejected. That is the right
*failure* — loud, and not a quietly shipped dataset of the colluders' labels — but it is a failure:
the pipeline cannot tell you which pair was working. The golden set pins the behaviour
(`collusion_at_half_the_pool_fails_loudly`) so nobody discovers it during an incident. Honeypots are
the escape, and honeypot coverage is the thing to spend on in a pool you do not trust.

**Alpha assumes the annotators are exchangeable.** The coefficient is about a population of
annotators applying one guideline to one sample. It says nothing useful when different annotators saw
systematically different items — a queue sorted by difficulty, a language split, an expert reviewing
only escalations. The pipeline cannot detect that; `bias_index` catches label-distribution
differences, not assignment differences.

**A single coefficient over a heterogeneous task hides the part that matters.** A corpus that is 90%
trivial and 10% genuinely hard reports high agreement and tells you nothing about the 10% that the
model will get wrong. Measuring on strata — by source, by length, by suspected difficulty — is the
fix, and this pipeline offers no help with it beyond letting you run a batch per stratum.

**Honeypots are only as good as their answers.** A honeypot that is arguable measures the guideline
rather than the annotator and suspends careful people. `honeypot_report` flags the ones nearly
everybody fails, which is a smoke alarm, not a solution: choosing unmistakable items is a human job.

**The unresolved share is not free.** A pipeline that refuses to guess produces a dataset with holes,
and somebody downstream has to decide what to do with them. The alternative — a bare majority
promoted to gold — is worse and invisible, which is why this repository chooses the hole. But "we
shipped 85% of the items" is a real cost that has to be spent, not a number to hide.

**No inter-annotator agreement measure validates a *task*.** Three annotators can agree perfectly on
a labelling scheme that has nothing to do with what the model needs to predict. High alpha means the
guideline is *reproducible*, not that it is *right*. The `disputed_consensus` fixture is the small
version of this; the large version is a project where everybody agrees and the labels do not help.

**Spam thresholds are absolute numbers somebody has to choose.** `max_label_entropy_bits: 0.35` is a
line in a YAML file. Set it high and straight-lining is never caught; set it low on a task whose
items genuinely are 90% one class and every honest annotator trips it. The conjunction rule reduces
the damage; it does not choose the numbers.

---

## 8. Reading the code

| File | What lives there |
|---|---|
| `agreement.py` | The coefficients, the interval, the two indices. Read this one first. |
| `adjudicate.py` | Gold labels, ties, unresolved, leave-one-out, the review queue. |
| `quality.py` | Annotator scores, honeypots, the conjunction rule. |
| `pipeline.py` | The five gates, in order, and the verdict. |
| `store.py` | The corpus, the append-only log, the boundary checks. |
| `settings.py` | Every tunable, each with the reason it is a choice. |
| `eval/harness.py` | The gate: six scoring passes over 47 golden cases. |
| `tests/unit/test_ablations.py` | Breaks one property at a time, asserts the gate notices. |

`docs/OPERATIONS.md` covers choosing the numbers and running the thing.
