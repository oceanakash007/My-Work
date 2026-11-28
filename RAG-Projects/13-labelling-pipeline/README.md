# labelq — an annotation pipeline whose agreement numbers mean something

[![ci](https://github.com/example/labelq/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Almost every annotation tool reports this number, and almost every dataset card quotes it:

```python
agreement = matches / comparisons
if agreement > 0.8:
    ship_the_dataset()
```

On imbalanced data — which is all real labelling work — that number mostly measures the
imbalance. Two annotators who **ignore the item entirely** and guess the majority class with its
own frequency agree 90% of the time on a task that is 95% one class. They know nothing about the
data, about each other, or about the guideline, and they clear the bar.

## The demonstration

`scripts/prevalence_demo.py` measures it. Two simulated annotators, 2000 items, no reading:

```
    majority class   raw agreement     alpha    kappa  Scott pi
              50%           50.0%     0.000    0.000   -0.000
              70%           58.4%     0.000    0.000    0.000
              90%           80.8%    -0.021   -0.021   -0.021
              95%           90.7%     0.012    0.012    0.012
              99%           98.2%    -0.009   -0.009   -0.009
```

Raw agreement climbs past 90%. The chance-corrected coefficients stay at zero, because zero is the
amount of information those annotators produced.

And the other half of the argument, because a coefficient that always said zero would pass the
first half too — the same annotators, now 95% accurate:

```
    majority class   raw agreement     alpha    kappa  Scott pi
              50%           90.8%     0.817    0.817    0.817
              90%           90.8%     0.637    0.637    0.637
              95%           89.5%     0.443    0.443    0.443
```

Read down that column. The *same* 95%-accurate annotators score 0.82, 0.64 and 0.44 as the task
gets more lopsided, and nobody got worse at their job between the rows. That is the **prevalence
paradox**, it is not a bug in the coefficient, and it is why `prevalence_index` is printed next to
every figure this pipeline produces: a low coefficient on balanced data and a low coefficient on a
97%-negative corpus are different problems with opposite fixes.

---

## Five minutes

```bash
git clone <this repo> && cd 13-labelling-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

scripts/demo.sh                              # the whole tour
# or a piece at a time:
lq status                                    # the corpus, and the quality bar that will be applied
lq agreement --task triage                   # raw and corrected, side by side
lq batch --task triage --guideline v1         # ship, hold or reject
lq annotators --task triage --guideline v1    # who is doing the work, measured without circularity
lq queue --task triage --guideline v1         # what a reviewer should look at first
lq eval --env test                            # the quality gate
```

Everything runs offline against a committed, regenerable corpus (`scripts/make_corpus.py --check`
verifies it byte for byte). No API keys, no network, no spend.

---

## What the pipeline does with a real batch

The shipped corpus is a support-ticket triage task with eight annotators, three of whom are not
doing the job. Here is `lq batch` on it, unedited:

```
$ lq batch --task triage --guideline v1

HOLD — interval_too_wide
  alpha 0.697 clears the floor but its 95% interval is [0.616, 0.756], whose lower bound does
  not. 272 items is not enough evidence for this claim — the remedy is more items, not better
  annotators. Before adding either, look at the bias index: 0.28 against about 0.02 in a healthy
  batch means at least one annotator is systematically using the labels differently.

  272 items, 1034 annotations, coverage 100.0%, 260 resolved / 12 unresolved
  alpha 0.697 [0.616, 0.756]   raw 85.0%   prevalence 0.46   bias 0.28
  suspended: eli, fay, gus
```

Four things happened there that a percent-agreement pipeline cannot do.

**Raw agreement was 85% and the corrected coefficient was 0.70.** Both are printed. The gap is the
part of the raw figure that these label frequencies would produce by chance.

**Three annotators were suspended before the coefficient was computed**, not after the verdict.
A straight-liner agrees with the majority class on a lopsided corpus, so leaving them in until
after the decision means the number that passed the gate was partly produced by the person who was
not reading the items.

**The verdict is HOLD, not REJECT.** Those are different claims: HOLD means "not enough evidence
yet, more items will fix it", REJECT means "the annotators or the guideline are the problem, more
of the same will not". A pipeline with one failure verdict sends both cases to the same person.

**It named the next step.** The bias index says the disagreement is systematic. `lq annotators`
identifies who, and `lq batch --exclude` tests the hypothesis in a second:

```
$ lq batch --task triage --guideline v1 --exclude dev

SHIP — ok
  alpha 0.825 [0.763, 0.884] over 272 items and 4 annotators; 271 of 272 items resolved. Raw
  agreement was 93.3% — quoted next to the corrected figure, because the gap is the whole point.

  excluded by hand: dev — a what-if, recorded on the report so a batch cannot be quietly passed
  this way
```

One annotator accounts for the whole gap. `dev` passes every honeypot, is not fast, and reads
"question about a problem" as `complaint` — which is what guideline v2 later rules. **The fix is
the guideline, not the annotator**, and `excluded_by_hand` is on the report so that removing
somebody to make a number work cannot be done quietly.

---

## The three measurements, kept separate

**Chance-corrected agreement, with an interval.** Krippendorff's alpha, because it takes any number
of annotators and *missing data* — real annotation is not a rectangle, and a pipeline built on
Cohen's kappa quietly drops the partially annotated items, which are the hard ones. The floor
applies to the **lower bound** of a bootstrapped interval: a batch at alpha 0.71 whose interval is
[0.52, 0.86] has not demonstrated 0.667. The bootstrap resamples *items*, never annotations — the
annotations within an item are the opposite of independent, and resampling them produces an
interval several times too narrow, which looks like precision.

**Adjudication that can say "we do not know".** `Resolution.UNRESOLVED` is a first-class outcome.
Two out of three is a 67% majority and also a coin flip away from being the other label; promoting
it to gold turns a guideline ambiguity into a training label, and afterwards that row looks exactly
like an easy one. Ties are never broken — `Counter.most_common` breaks them by insertion order,
which is submission order, which is nothing. The share of a batch that is unresolved is a *signal
about the guideline*, which is why it has its own threshold and why that threshold is not zero.

**Annotator scoring that is not circular.** See below. It is the second argument of this repository
and the one that surprises people.

---

## Circularity: the measurement everybody gets wrong

Every platform reports "agreement with gold" per annotator, and in most of them the gold label is
the majority vote of the same annotations. The annotator's own label is inside the majority they are
being compared against, so voting is rewarded — and not uniformly. `scripts/circularity_demo.py`
measures it on constructions whose true properties are known:

```
  who                                           circular   honest  inflated by
  a careful annotator                              0.930    0.920        0.009
  a careless annotator                             0.730    0.487        0.243
  a colluder, outnumbered 3-2                      0.115    0.026        0.089
  a colluder, half the pool                        1.000    0.003        0.997
  a careful annotator, in that same batch          0.877   -0.035        0.912
  one of three wrong together                      0.969    0.460        0.509
  the one who is right, alone                     -0.269   -0.365        0.096
```

The inflation is not a constant offset — it is smallest for the annotators who deserve it and
largest for the ones who do not. Two annotators submitting the same item-independent label look
like **the two most reliable people in the project** (1.000) under a circular score, and exactly as
informative as a coin (0.003) under an honest one.

`AnnotatorScore.leave_one_out_kappa` is the honest one, and the name is that long on purpose.

## And the annotator score needs the same correction as the corpus score

```
$ lq annotators --task triage --guideline v1

annotator  items  loo acc  loo kappa  honeypots  sec   entropy  flags
ana        272    0.920    +0.810     100% of 8  17.9  1.12     —
ben        272    0.917    +0.807     88% of 8   16.4  1.19     —
cara       272    0.938    +0.853     88% of 8   17.3  1.21     —
dev        144    0.633    +0.333     —          16.6  1.38     low_corrected_agreement
eli        150    0.696    -0.014     —          1.8   0.20     straight_lining, no_signal
fay        90     0.046    -0.030     —          8.9   1.00     no_signal
gus        90     0.046    -0.030     —          9.1   1.08     no_signal
hal        74     0.985    +0.966     100% of 4  4.5   1.13     unusually_fast
```

`eli` answers `question` for almost everything in under two seconds. Their raw agreement with the
independent consensus is **0.696** — a mediocre-but-real annotator, by that number. Corrected for
their own label habits it is **-0.014**: nothing. That is the prevalence paradox again, one level
down, and it is why both columns are printed.

`hal` is the reason the spam checks fire on conjunctions. Four times faster than the median, the
most accurate annotator in the batch, flagged and **not** suspended. A speed check on its own would
remove the best contributor, and a week later somebody switches the check off — which is worse than
having none, because then nobody is looking.

---

## What suspends an annotator, and what does not

| finding | why it is enough | |
|---|---|---|
| `failed_honeypots` | absolute: the answers were known in advance and enough were seen | **suspends** |
| `straight_lining` | *both* unusually fast *and* nearly one label | **suspends** |
| `no_signal` | corrected agreement with the independent consensus at or below chance, with no passing honeypot record | **suspends** |
| `consensus_disputed` | `no_signal`, **but** a strong honeypot record — the finding is about the consensus | flags |
| `low_corrected_agreement` | a systematic reading of an ambiguous rule looks identical to carelessness | flags |
| `unusually_fast` / `nearly_one_label` | either alone catches a good annotator | flags |
| `no_variance_to_judge` | this annotator and the consensus both used one label; the coefficient is undefined | flags |

`consensus_disputed` is the most important row. An annotator who agrees with nobody has the
strongest suspension signal there is — and that is also what the one person who read the guideline
properly looks like on a batch where everybody else is wrong together. The honeypots are the only
measurement that does not depend on the consensus, so they win: the flag goes up for a human and
nobody is suspended. Without that rule the pipeline fires the only person doing the job and ships
the consensus that is wrong.

`no_variance_to_judge` was a real defect found by a test: the coefficient is undefined when there is
no variance, the code returned 0.0, and 0.0 reads as "no better than chance". On a rare-event task
where a whole batch comes back negative, that suspended the entire workforce for agreeing perfectly.

---

## Ordinal scales are a different question, declared rather than assumed

```
$ lq agreement --task severity

severity at guideline v1, 60 items, 3 annotators, 180 pairings
  raw agreement:          82.2%
  Krippendorff's alpha:   0.852   0.743 to 0.919   ordinal
  prevalence index:       0.133
  bias index:             0.033
  scored as nominal instead: 0.720
```

`none`, `mild`, `severe` is not three unrelated categories. Nominal agreement charges `none vs
severe` and `mild vs severe` identically, which understates agreement on an ordered scale and has
sent more than one team into a retraining cycle it did not need. The schema declares the order, and
the label order is declared rather than inferred — inferring it alphabetically would score
`mild < none < severe` and look like it worked.

---

## A guideline edit makes agreement meaningless, so it is refused

```
$ lq batch --task triage          # no --guideline

REJECT — guideline_mixed
  annotations span guideline versions ['v1', 'v2']. These are answers to different questions, and
  agreement computed across the edit measures the edit. Aggregate each version separately, or
  re-annotate the older items against the new guideline.
```

This is the most expensive mistake in annotation projects: the guideline is clarified mid-batch,
agreement drops, the team retrains the annotators, and the annotators were never the problem. Every
annotation carries the version it was produced against, and pooling is refused rather than reported
— because there is no way to tell from a coefficient that this is what happened to it.

---

## The gate

```
metric                         score   threshold
circularity_detection          1.000       1.000  ok
coefficient_accuracy           1.000       1.000  ok
false_suspension_rate          0.000       0.050  ok
redaction                      1.000       1.000  ok
spam_detection                 1.000       1.000  ok
verdict_accuracy               1.000       1.000  ok

47 cases, 47 passed
GATE PASSED
```

Every case is a **constructed** annotator population whose expected answer follows from its
construction, and the closed form is written into the case where one exists:

```yaml
- id: two_annotators_ninety_percent_balanced
  accuracy: 0.9
  expect_alpha: 0.64
  reason: >
    Po = 0.9^2 + 0.1^2 = 0.82, Pe = 0.5, alpha = (0.82 - 0.5) / 0.5 = 0.64. Worth reading twice:
    two annotators who each get 90% of items right score 0.64, which is *below* the 0.667 floor
    this pipeline ships at.
```

`false_suspension_rate` is the metric that keeps the others honest — a check that suspends everybody
catches every spammer — and it aggregates by **worst case**, because one archetype at 25% hidden
behind three at 0% averages to 6% and passes.

`tests/unit/test_ablations.py` removes one property at a time — the chance correction, the
leave-one-out scoring, the conjunction rule, the honeypot escape hatch, the redaction — and asserts
the gate fails **and names the right metric**. A gate that fails for the wrong reason will pass for
the wrong reason later.

---

## The API

| Endpoint | Scope | For |
|---|---|---|
| `GET /queue/{task}` | `annotate` | Items to label. Honeypots are in here and indistinguishable |
| `POST /annotations` | `annotate` | Submit a label, attributed to the authenticated caller |
| `POST /batch` | `review` | The verdict and the evidence |
| `GET /review/{task}` | `review` | The disagreement queue, worst first |
| `GET /annotators/{task}` | `admin` | Scores and flags |
| `GET /gold/{task}` | `admin` | Gold labels — refused for a rejected batch |
| `GET /health` `/metrics` | — | Operations |

The scopes are separate because `annotate` is held by every annotator, often contractors on a crowd
platform. An annotator who can read the gold labels can read the answers to the honeypots they are
about to be given; one who can read their own score can optimise for agreeing with the majority,
which is not the same as reading the guideline. Item text is redacted on the way out, and
`QueuedItem` has no field for a honeypot answer, so a future endpoint cannot leak one by accident.

## Where to look next

* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — the coefficients in full, why alpha rather than
  kappa, the two paradoxes, and where this design stops working.
* [`docs/OPERATIONS.md`](docs/OPERATIONS.md) — choosing a floor, reading a verdict, what to do when
  a batch holds forever, and a troubleshooting table.
* [`docs/examples/sample_session.md`](docs/examples/sample_session.md) — a full session captured
  from a real run.
* [`CONTRIBUTING.md`](CONTRIBUTING.md) — including how to add a golden case without weakening the
  gate.

## Licence

MIT. See [LICENSE](LICENSE). The corpus is synthetic: invented support tickets, invented
annotators, and every identifier in it is made up.
