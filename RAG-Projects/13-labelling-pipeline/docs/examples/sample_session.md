# A session, captured

Every block below is real output, copied from a run of the committed code (`lq --env dev`, terminal
width 96). The only editing is line wrapping, where a long `detail` string is folded to fit this
page.

---

## 1. What is in the corpus, and what bar will be applied

```
$ lq status

env: dev
tasks:        severity, triage
corpus:       332 items (8 seeded), 1556 annotations
guidelines:   in use ['v1', 'v2'], known ['v1', 'v2']
quality bar:  alpha >= 0.667 on the lower bound of a 95% interval (400 resamples)
              3 annotations per item, coverage >= 95%, majority >= 60%, unresolved <= 15%
  triage     nominal  ['spam', 'question', 'complaint', 'praise']
  severity   ordinal  ['none', 'mild', 'severe']
```

Three things are on that screen on purpose. The bar is applied to the **lower bound** of an
interval, not to the point estimate. `severity` is declared **ordinal**, which is a different
question from `triage`'s. And two guideline versions are in use, which the next command refuses to
pool.

## 2. Raw agreement, and what is left of it after chance

```
$ lq agreement --task triage --guideline v1

triage at guideline v1, 272 items, 8 annotators, 3176 pairings
Everybody's annotations, including annotators `lq batch` would suspend: this command answers
'what does the raw log say', and the batch applies the quality bar.
  raw agreement:          58.8%   what an annotation tool reports
  Krippendorff's alpha:   0.353   0.297 to 0.399   nominal
  prevalence index:       0.392   how lopsided the labels are
  bias index:             0.656   how differently the most divergent annotator uses them

  the gap is 23.6%: that much of the raw figure is what these label frequencies would produce
  by chance.
```

This is the raw log, spammers included. Nearly a quarter of the reported agreement is chance.

## 3. The quality bar on the same batch

```
$ lq batch --task triage --guideline v1

HOLD — interval_too_wide
  alpha 0.697 clears the floor but its 95% interval is [0.616, 0.756], whose lower bound does
  not. 272 items is not enough evidence for this claim -- the remedy is more items, not better
  annotators. Before adding either, look at the bias index: 0.28 against about 0.02 in a healthy
  batch means at least one annotator is systematically using the labels differently. `lq
  annotators` names them and `lq batch --exclude <name>` tests it. If it is one person applying a
  consistent reading, the guideline means two things and editing it is the fix -- more items and
  more training will not move this number.

  272 items, 1034 annotations, coverage 100.0%, 260 resolved / 12 unresolved
  alpha 0.697 [0.616, 0.756]   raw 85.0%   prevalence 0.46   bias 0.28
  suspended: eli, fay, gus
```

Compare the numbers with §2. Alpha went from 0.353 to 0.697 and raw agreement from 58.8% to 85.0%,
because three annotators were **suspended before the coefficient was computed**. That ordering is
the point: a straight-liner agrees with the majority class, so scoring first and suspending second
means the number that passed the gate was partly produced by the person who was not working.

The verdict is HOLD, not REJECT — more items of the same kind would fix a thin sample. But the detail
says to check the bias index first, and at 0.28 against a healthy 0.02 the sample is not the problem.

## 4. Who is doing the work

```
$ lq annotators --task triage --guideline v1

annotator  items  loo acc  loo kappa  honeypots  sec   entropy  flags
ana        272    0.920    +0.810     100% of 8  17.9  1.12     —
ben        272    0.917    +0.807     88% of 8   16.4  1.19     —
cara       272    0.938    +0.853     88% of 8   17.3  1.21     —
dev        144    0.633    +0.333     —          16.6  1.38     low_corrected_agreement
eli        150    0.696    -0.014     —          1.8   0.20     unusually_fast,
                                                                nearly_one_label,
                                                                straight_lining, no_signal
fay        90     0.046    -0.030     —          8.9   1.00     no_signal
gus        90     0.046    -0.030     —          9.1   1.08     no_signal
hal        74     0.985    +0.966     100% of 4  4.5   1.13     unusually_fast,
                                                                too_few_honeypots_to_judge
```

Four readings worth having.

**`eli` is the trap.** Agreement with the independent consensus: **0.696**. By that number, a
mediocre-but-real annotator. Corrected for their own label habits: **-0.014**. They answer `question`
for almost everything in under two seconds, and on a corpus where `question` is the majority class
that scores 70% and means nothing. This is the prevalence paradox one level down, which is why both
columns exist.

**`fay` and `gus` are a colluding pair** with no honeypot record to condemn them. Their speed is
unremarkable and their label distribution is not flat; only the chance-corrected comparison against
the *independent* consensus sees them.

**`hal` is why the spam checks fire on conjunctions.** Four times faster than the median and the most
accurate annotator in the batch — flagged, not suspended. A speed check on its own removes the best
contributor, and a week later somebody switches the check off.

**`dev` is flagged and kept.** `low_corrected_agreement` is what a systematic reading of an ambiguous
rule looks like, and it is also what carelessness looks like from here. A human reads the items.

## 5. Testing the bias hypothesis

```
$ lq batch --task triage --guideline v1 --exclude dev

SHIP — ok
  alpha 0.825 [0.763, 0.884] over 272 items and 4 annotators; 271 of 272 items resolved. Raw
  agreement was 93.3% -- quoted next to the corrected figure, because the gap is the whole point.

  272 items, 890 annotations, coverage 100.0%, 271 resolved / 1 unresolved
  alpha 0.825 [0.763, 0.884]   raw 93.3%   prevalence 0.55   bias 0.02
  suspended: eli, fay, gus
  excluded by hand: dev — a what-if, recorded on the report so a batch cannot be quietly passed
  this way
```

One annotator accounts for the whole gap: 0.697 → 0.825, and the bias index collapses from 0.28 to
0.02. `dev` passes every honeypot, is not fast, and reads "question about a problem" as `complaint`.

**That is a finding about the guideline, not about `dev`.** The fix is the v2 edit, not removing a
person — and `excluded_by_hand` is on the report precisely so that removing a person to make a number
work cannot be done quietly.

## 6. What a reviewer should look at

```
$ lq queue --task triage --guideline v1 --limit 6

item   resolution  label  support  distribution                     text
t0029  unresolved  —      0.50     complaint 0.50, question 0.50    How do I change the billing
                                                                    address on invoice 29?
t0048  unresolved  —      0.50     complaint 0.50, question 0.50    Does plan 48 include the
                                                                    audit log?
t0088  unresolved  —      0.50     complaint 0.50, question 0.50    Where can I find the export
                                                                    button for report 88?
t9001  unresolved  —      0.50     complaint 0.50, question 0.50    Why is invoice 101 wrong
                                                                    again? This is the third
                                                                    time and I want it f
t9002  unresolved  —      0.50     complaint 0.50, question 0.50    Can someone explain why the
                                                                    export broke on the 102th?
                                                                    We lost a day.
t9003  unresolved  —      0.50     complaint 0.50, question 0.50    Is it normal for support to
                                                                    take 103 days? I am getting
                                                                    nowhere.
```

Every row is the same disagreement: `complaint` against `question`, on a ticket that asks a question
about a problem. That is not twelve hard items, it is **one sentence missing from the guideline**, and
reading the queue in order is how you find that in an hour rather than relabelling for a week.

## 7. The guideline edit, and why pooling is refused

```
$ lq guidelines --task triage

version  annotations  summary
v1       1364         First pass. A ticket asking a question about a problem counts as a question.
v2       12           A ticket that asks a question *and* reports harm counts as a complaint. This
                      is the edit that makes agreement across versions meaningless: the same item
                      has a different correct label under v1 and v2.

More than one version is in use. These are answers to different questions: agreement computed
across the edit measures the edit, so `lq batch` requires --guideline and refuses to pool them.
```

```
$ lq batch --task triage          # no --guideline

REJECT — guideline_mixed
  annotations span guideline versions ['v1', 'v2']. These are answers to different questions, and
  agreement computed across the edit measures the edit. Aggregate each version separately, or
  re-annotate the older items against the new guideline.
```

The v2 edit is exactly the rule `dev` was already applying in §5. Refused rather than reported,
because there is no way to tell from a coefficient that this is what happened to it.

## 8. An ordinal scale, scored both ways

```
$ lq agreement --task severity

severity at guideline v1, 60 items, 3 annotators, 180 pairings
  raw agreement:          82.2%   what an annotation tool reports
  Krippendorff's alpha:   0.852   0.743 to 0.919   ordinal
  prevalence index:       0.133   how lopsided the labels are
  bias index:             0.033   how differently the most divergent annotator uses them

  scored as nominal instead: 0.720. This scale is declared ordinal, so `none vs severe` costs
  more than `mild vs severe` -- a different question, and the reason the schema has to say which
  one is being asked.
```

0.85 against 0.72 on identical annotations. Neither is wrong; they answer different questions, and
the schema has to declare which one is being asked. Note also what this batch looks like next to
§3: a prevalence index of 0.13 and a bias index of 0.03 is a healthy batch, and that is the baseline
those two numbers are read against.

## 9. The honeypots, per item

```
$ lq honeypots --task triage

8 seeded items, 28 annotations, accuracy 92.9%
```

No suspect honeypots here. When there are, the report names them, because a honeypot nearly everybody
fails is usually a wrong answer key or an item the guideline does not determine — and retiring it is
the fix, not suspending the workforce over it.

## 10. The dataset, holes included

```
$ lq gold --task triage --guideline v1 --out gold.jsonl

wrote 272 rows to gold.jsonl (260 resolved, 12 unresolved)
```

```json
{"item_id":"h0001","label":"spam","resolution":"unanimous","support":1.0,
 "annotators":["ana","ben","cara"],"guideline":"v1","distribution":{"spam":1.0}}

{"item_id":"t0029","label":null,"resolution":"unresolved","support":0.5,
 "annotators":["ana","ben","cara","dev"],"guideline":"v1",
 "distribution":{"complaint":0.5,"question":0.5},
 "note":"tie between 'complaint' and 'question'. A tie-break is not evidence; this item needs a
  reviewer or a clearer guideline."}
```

Both rows matter. The first carries its provenance: which rule resolved it, how much support it had,
who voted, and under which guideline. The second is the row most pipelines cannot produce — `label`
is `null`, not the string `"unresolved"`, which would end up in somebody's training set as a class.

Writing it is deliberate. Dropping the unresolved rows produces a dataset that looks complete and is
quietly missing exactly its hardest examples, which is how a model ships with a blind spot shaped
like the guideline's ambiguity. A consumer who knows which twelve items could not be decided is
better off than one handed a confident guess.

## 11. The gate

```
$ lq eval --env test

metric                         score   threshold
circularity_detection          1.000       1.000  ok
coefficient_accuracy           1.000       1.000  ok
false_suspension_rate          0.000       0.050  ok
redaction                      1.000       1.000  ok
spam_detection                 1.000       1.000  ok
verdict_accuracy               1.000       1.000  ok

47 cases, 47 passed, 3.5s

GATE PASSED
```

`false_suspension_rate` is the metric that keeps the other five honest: a check that suspends
everybody catches every spammer. It aggregates by **worst case** rather than averaging, because one
archetype at 25% hidden behind three at 0% averages to 6% and passes.
