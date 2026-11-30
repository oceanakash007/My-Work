# Clinical Laboratory Analytical Quality, QC Design & Measurement Uncertainty

A FastAPI + Pydantic v2 service over a pathology network's analytical performance:
**3,600 measurement procedures** -- one measurand on one analyser -- across 36 measurands, 300
analysers and 10 laboratories, with 225,002 internal control results, six external assessment
events each, and 720 method comparisons against the sites' reference analysers. It works out
how good each method is, whether the control rules in use would catch an error that matters,
how many patients would be reported wrongly before they did, and what the result's uncertainty
actually is.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `lab_quality.json` (~15 MB): the quality policy, 36 measurands with their biological variation and allowable error, 5 analyser platforms, 10 laboratories, 300 analysers, the Westgard rule catalogue decomposed into its component rules, 3,600 procedures with thirty runs of control at two or three levels, and 720 paired method comparisons. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

Analytical quality is one of the few places in medicine where the right answer is arithmetic
and the usual answer is a chart somebody glances at. Four numbers decide everything, and three
of them are routinely taken from the wrong place.

---

## 1. Imprecision from the control, bias from the peer group

**Imprecision** is read at the control nearest the medical decision level, not pooled across
levels and not taken from the best one. A method that is tight at the top of its range and
noisy where the decision is made is noisy where it matters.

**Bias is not the difference between the control's observed mean and its assigned value.** That
difference is a property of the control lot and of how it behaves on this chemistry -- it is
matrix effect as much as method bias. Bias comes from the external quality assessment scheme,
as the mean deviation from the peer group over the scheme's events, with its own standard error
carried forward.

```
CV%   = SD of the decision-level control / its mean
bias% = mean over events of (result - peer mean) / peer mean
```

The goals they are judged against come from biological variation: desirable imprecision is half
the within-subject variation, desirable bias a quarter of the combined within- and
between-subject variation, after Fraser and Ricos.

## 2. The sigma metric, and which allowable error it uses

```
sigma = (allowable total error% - |bias%|) / CV%
```

The service computes it twice -- once against the **regulatory** allowable total error and once
against the **biological** desirable total error -- and publishes both, because they disagree
about hundreds of these methods. A measurand with wide biological variation gets a generous
biological goal and a tight regulatory one; a tightly regulated measurand is the other way
round. Which one a laboratory uses is a policy choice, and it is in the dataset rather than in
the code.

Sigma is not a grade. It is the input to everything that follows, through the critical
systematic error -- the shift, in control standard deviations, that would push results past the
allowable total error:

```
critical systematic error = sigma - 1.65
```

## 3. What a control rule would actually catch

Each rule is stored decomposed into its component rules, and each component's power is a closed
form rather than a reading off a published chart:

```
1:ks over N measurements      p = 1 - [PHI(k-d) - PHI(-k-d)]^N
m consecutive beyond ks       p = [1-PHI(k-d)]^m + [PHI(-k-d)]^m
R:4s within a run of N        p = 1 - (1-hi)^N - (1-lo)^N + (1-hi-lo)^N
2 of 3 beyond 2s              p = 3hi^2(1-hi) + hi^3 + 3lo^2(1-lo) + lo^3
```

evaluated at `d = 0` for the probability of false rejection and at the critical systematic error
for the probability of error detection. The components are combined as though independent, which
is the standard treatment and is an approximation -- 1:3s and 2:2s look at the same observations,
so the union is slightly overstated. That is stated here rather than hidden, because the
overstatement is on the side of believing the control is better than it is.

The numbers that come out are the famous ones. A 1:2s rule on two controls rejects nearly one
good run in ten. A 1:3s rule on two controls will not reliably catch anything below about five
sigma. The three-control full multirule rejects more than five per cent of acceptable runs, so
it fails the laboratory's own false-rejection limit before it is ever asked to detect anything.

## 4. The only number that is about patients

A probability of detection is about charts. Parvin's measure is about people:

```
E(Nuf) = (1/Ped - 0.5) x patients between control events
```

the expected number of patient results reported with an undetected error. It is the lever
laboratories forget, because the way to reduce it is usually not a cleverer rule -- it is
controlling more often, which does not create more patients, it just puts fewer of them behind
each control event. `POST /api/v1/qc/design` has that lever, alongside the rule and the number
of control measurements, and prices all three.

## 5. You cannot control your way out of a bad method

The design endpoint searches every combination of rule, control measurements per run and runs
per day, and returns the cheapest that meets all three targets at once. Where none does, it says
so and says which target is out of reach and by how much -- because an operator told only that
nothing works will go looking for a rule, when the answer is that at 2.4 sigma the error that
has to be caught is 0.75 control standard deviations, which is smaller than the scatter the
rules are looking through. Every method below three sigma comes back uncontrollable, and the
remedy is the chemistry.

The reverse is also reported. A six-sigma method running a full multirule on four measurements
is `QC_DESIGN_WASTEFUL`: it buys nothing a single 1:3s would not, and it costs control material
and reruns every day.

## 6. A step is not a drift

A step in the control mean makes the slope test significant and a drift makes the two-mean test
significant, so testing for one at a time gets both wrong. The service fits both -- two means
split at the declared reagent lot change, or at the midpoint where there is none, and a straight
line over the whole window -- requires each to be both statistically significant (Welch, and the
slope's t, against Student's t at the window's own degrees of freedom) and materially large, and
then **reports whichever leaves the smaller residual**. Two means and a line cost the same two
parameters, which is what makes the residual sums comparable without an information criterion.

A step at a declared lot change is a lot change. A step with nothing to explain it is an
incident.

## 7. Measurement uncertainty, built up rather than asserted

Per ISO/TS 20914, from the sources that exist rather than the ones that are convenient:

```
u(Rw)      = long-term imprecision at the decision level
u(bias)    = sqrt(bias^2 + SE(bias)^2)        -- uncorrected bias is a component
u(cal)     = the calibrator's assigned uncertainty
u(c)       = sqrt(u(Rw)^2 + u(bias)^2 + u(cal)^2)        U = k u(c), k = 2
```

The service also reports the calibrator's share of the combined variance, because when that
share is more than half, no amount of work on the analyser will reduce the uncertainty: it came
down the traceability chain and the only way out is a better reference material.

## 8. Deming, not least squares

Two analysers in the same laboratory are compared with Deming regression weighted by the ratio
of the two methods' error variances, with Linnet's jackknife for the confidence limits. Ordinary
least squares assumes the comparative method is error-free. It never is, and the consequence is
a slope attenuated towards zero, read as proportional bias that is not there -- which in this
dataset happens on the great majority of studies.

The verdict is taken **at the medical decision level**, not over the range:

```
bias at the decision level = (intercept + slope x Xc - Xc) / Xc
```

because that is the only concentration where a disagreement changes what happens to the patient.
A slope whose interval excludes one is reported separately: the analysers diverge across the
range even where they agree at the decision point, which matters for trending a patient between
sites.

## 9. Ground truth

Every record carries `synthetic_scenario` and `synthetic_expected_flags`. The expected flags are
not labels copied from the scenario -- the generator runs the same statistics over the record's
own numbers: the control statistics, the peer-group bias, the sigma metric, the power functions,
Parvin's measure, the uncertainty budget, the rule evaluation over the series actually obtained,
the step-against-drift comparison, the assessment scores, the transference rule and the Deming
fit.

The service computes its flags independently from the dataset. **The two agree exactly on all
3,600 procedures across all 23 flags: nothing predicted is missed, and nothing is raised that
was not predicted.** Seeded steps, drifts and lot changes are each recovered on more than nine
in ten of the procedures that carry them, and fewer than five per cent of clean control charts
are called unstable.

The engine never reads either synthetic field.

---

## 10. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes lab_quality.json (3,600 records)
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `LABQ_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-labq-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_DESIGN_PROCEDURES` | `600` | Procedures in one design review |
| `MAX_REPLICATES_PER_LEVEL` | `2` | |
| `MAX_RUNS_PER_DAY` | `6` | |
| `DATASET_PATH` | `./lab_quality.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The detection target, the false-rejection limit, the patient-risk limit, the sigma thresholds,
the coverage factor, the materiality thresholds for a step and a drift, and the transference
rule live in the dataset, not in the environment, because they are what the laboratory's quality
system commits to rather than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-labq-key-change-me"

# Methods that cannot be controlled at all, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/procedures/performance?flag=SIGMA_BELOW_THREE&sort_by=sigma"

# Where the control rule would not catch an error that matters
curl -s -H "$KEY" "http://localhost:8000/api/v1/procedures/performance?meets_detection_target=false&sort_by=patient_risk&sort_dir=desc"

# Control charts that are drifting
curl -s -H "$KEY" "http://localhost:8000/api/v1/procedures/performance?pattern=DRIFT"

# Analysers that disagree with their site's reference where the decision is made
curl -s -H "$KEY" "http://localhost:8000/api/v1/methods/comparison?verdict=DISAGREES_AT_DECISION_LEVEL&sort_by=bias"

# Redesign one analyser's control, then commit it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/qc/design -d '{
  "request_id": "0c7a4f61-2d83-4b19-9f52-8e6103ad47bb",
  "mode": "SIMULATE",
  "design_id": "QCD-2026-Q4-CHEM1",
  "design_name": "Quarterly control review, chemistry line 1",
  "requested_by": "r.achebe",
  "instrument_id": ["ANZ-2001"],
  "allow_extra_replicates": true,
  "allow_more_frequent_runs": true
}'
```

Query parameters for `GET /api/v1/procedures/performance`:

* filters: `site_id`, `instrument_id`, `analyte_id`, `platform_id`, `qc_rule_id`, `flag`,
  `severity` (all repeatable), `pattern`, `site_reference`, `meets_detection_target`,
  `has_comparison`, `min_sigma`, `max_sigma`;
* `sort_by`: `sigma` (default), `cv`, `bias`, `patient_risk`, `uncertainty` or `procedure_id`,
  with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/methods/comparison` takes `site_id`, `analyte_id`, `instrument_id`, `verdict`,
`agrees`, `slope_includes_unity` and `min_abs_bias_pct`, and sorts by `bias`, `slope`,
`intercept` or `comparison_id`.

Errors:

* 404 `SITE_NOT_FOUND`, `INSTRUMENT_NOT_FOUND`, `ANALYTE_NOT_FOUND`, `PLATFORM_NOT_FOUND`,
  `QC_RULE_NOT_FOUND`, `FLAG_NOT_FOUND`, `PROCEDURE_NOT_FOUND`;
* 409 `DESIGN_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_PROCEDURES`;
* 422 `NO_PROCEDURES_IN_SCOPE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 11. Data lifecycle

* Control and assessment records are evidence. Accreditation bodies expect them kept for years,
  and a quality system that cannot show the chart that was reviewed on the day a result was
  released cannot defend that result.
* Keep the control results, not only the monthly statistics. A mean and a standard deviation
  cannot be re-examined for a step, a drift or a rule violation after the fact.
* External assessment results identify the laboratory to the scheme and the scheme's peer group
  to the laboratory. Treat the peer data as confidential to the scheme.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 12. Production hardening

* Re-establish the control mean and standard deviation from the laboratory's own data, over at
  least twenty days, and never run against the manufacturer's assigned values. The assigned
  values are for the lot, not for this analyser.
* Recompute the sigma metric every time a reagent lot, a calibrator lot or a maintenance event
  changes, not quarterly. The control design is a function of sigma and sigma moves.
* Compute the expected number of unreliable results for every procedure and put it on the same
  report as the detection probability. One of them is about the chart and the other is about
  patients, and only one of them gets acted on.
* Carry the uncorrected bias into the uncertainty budget. A laboratory that knows its bias, does
  not correct for it, and then omits it from the budget is reporting an uncertainty it has
  already disproved.
* Verify a reference interval by transference before using it, and re-verify after any method
  change. Twenty specimens is a small study, which is the point: it is cheap enough that there
  is no excuse.
* Run method comparisons against a nominated reference analyser, with patient specimens spread
  across the measuring interval, and judge them at the decision level. A correlation coefficient
  is not a comparison and a mean difference over the whole range hides the one concentration
  that matters.
