# Customs Tariff: Valuation, Rules of Origin, Tariff-Rate Quotas & Duty Assessment

A FastAPI + Pydantic v2 service over six months of import declarations into a
European-style customs territory: **6,500 entries** from 380 importers buying from
320 suppliers in 26 origins, against a tariff of 28 commodity codes, eight
preferential agreements with their own product-specific rules of origin, twelve
tariff-rate quotas run first come first served, three definitive anti-dumping
measures and a steel safeguard.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `customs_declarations.json` (~7.8 MB): the tariff lines with their duty types and units, the excise and VAT treatments, the countries and currencies, the agreements with their accepted proofs, the product-specific origin rules, the preferential rates, the quotas, the trade defence measures, 380 invented importers, 320 invented suppliers, and the 6,500 declarations. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. A duty figure is the end of a chain, not a lookup

```
customs value  ->  classification  ->  origin  ->  quota  ->  rate  ->  duty
                                                                 + anti-dumping
                                                                 + safeguard
                                                                 + excise
                                                                 + value added tax
```

Each step can fail on its own terms and each failure means something different. The
service reports where in the chain an entry stopped rather than returning a number
and leaving the reason to be guessed at.

## 2. The price is not the value

```
transaction value  = invoice × the rate for the period
    + assists                 what the buyer supplied free of charge
    + royalties               where they are a condition of the sale
    + proceeds                what flows back to the seller afterwards
    + packing
    + freight to the frontier
    + insurance
    − carriage after the frontier
    − buying commission
    − duty already in the price
= customs value
```

The additions are what the valuation agreement requires and the deductions are what
it allows; neither is optional and neither is a matter of taste. Two things follow
that the service reports separately:

* A royalty declared as **a condition of the sale** with nothing added for it is a
  finding, not a rounding difference. The royalty is dutiable precisely because the
  goods could not have been bought without paying it.
* A deduction is legitimate and still worth recording. Carriage beyond the frontier,
  a buying commission and duty in the price all reduce the value lawfully, and an
  entry that claims them is an entry where the value is lower than the invoice for a
  reason that can be checked.

The **ex-works price** used by the value rules of origin is a different figure again:
it excludes the freight and insurance, because a rule about how much foreign material
is in the goods should not move when the shipping does.

## 3. A specific duty needs the measure it is quoted in

A rate of €15.4 per hectolitre cannot be applied to a consignment that declares only
a mass. The service returns **no assessment at all** rather than falling back on the
mass, because the fallback would be wrong by whatever the relationship between litres
and kilograms happens to be for these goods, and it would be wrong silently.

The same unit can be needed by the excise and not by the duty: cigarettes are charged
ad valorem at the border and by the thousand for excise, so the supplementary unit is
required even though the tariff rate does not use it.

## 4. Three kinds of origin rule, and a tolerance that rescues two of them

```
CTH     a change of tariff heading       the non-originating material was classified
                                         somewhere else before the processing
CTSH    a change of tariff subheading    the same test, one level finer
WO      wholly obtained                  there was no non-originating material at all
MAXNOM  a value rule                     non-originating material up to x% of the
                                         ex-works price
```

The de minimis tolerance — ten per cent, or fifteen for textiles — rescues a change
of heading or a wholly-obtained rule that was missed by a small margin. It does
**not** rescue a value rule: a rule that has already been tested against a
percentage cannot be given a second percentage on top. The service reports a
tolerance rescue as its own finding, because a preference that holds only on the de
minimis is a preference a verification visit will look at first.

Around the rule sit the things that fail before it is even reached: no agreement with
the origin, an agreement that did not apply on the day, a proof of a type the
agreement does not accept, and a proof older than its validity. Each is a separate
finding because each has a different remedy.

## 5. The Generalised Scheme of Preferences reduces; the agreements remove

Most agreements in the file take the duty to nil. The scheme for developing
countries does not: it takes 3.5 percentage points off an ad valorem rate and thirty
per cent off a specific one. Modelling it as "preferential equals zero" would
overstate the preference by exactly the remainder, which is the part that is still
collected.

## 6. A quota is first come first served, so order is not an implementation detail

The file is assessed **in date order and in no other**. What an entry pays depends on
every entry accepted before it, so assessing in any other order gives a different and
wrong answer for everybody near the point at which a quota runs out. Each entry
records the balance it found and the balance it left, which is what makes the
assessment auditable two years later.

Two statuses matter and are not the same thing:

* **Critical.** Once the balance falls below a tenth of the volume the quota is
  critical and a security is required against the duty at stake. The goods still come
  in at the in-quota rate; what changes is that the importer has to cover the
  difference until the entitlement is confirmed.
* **Exhausted.** There is nothing left, and the third-country rate applies — which
  for steel means the safeguard rate as well.

`POST /api/v1/quotas/allocate` re-runs one quota and exposes the rule that applies on
the day it runs out. The legal default is not pure queue order: entries accepted on
the same day are treated as arriving together, so when a day's claims exceed what is
left, the balance is shared out pro rata by a **reduction coefficient** rather than
given to whoever happens to sort first.

The coefficient does two things and the second is easy to miss. It shares the last of
the quota out instead of handing it to whoever sorts first — and it uses **all** of
it, because a pro rata share can be any size. Strict queue order can only allocate a
claim in full, so it refuses the claim that does not fit and leaves whatever was
under it stranded. The response reports both volumes side by side, and on a busy
quota the difference is thousands of kilograms of entitlement that simply went
unused.

## 7. A preference removes the customs duty. It does not remove a trade defence measure.

An anti-dumping duty sits on top of whatever the customs duty turns out to be, and so
does a safeguard. The service also reports which rate was used and why: an exporter
named in the measure pays the rate set for it, and an exporter who is not named pays
the **residual** rate, which is always the highest one in the measure. That is not a
penalty for being unknown — it is the rate for everyone who did not cooperate in the
investigation — and an importer who did not check which it was will have budgeted for
the wrong one.

## 8. Ground truth

Every declaration carries `synthetic_scenario` and `synthetic_expected_flags`. The
expected flags are not labels copied from the scenario — the generator builds the
same value, runs the same classification, origin and proof tests, and walks the same
quotas in the same date order.

The service computes its flags independently from the dataset. **The two agree
exactly on all 6,500 declarations across all 22 flags: nothing predicted is missed,
and nothing is raised that was not predicted.**

The engine never reads either synthetic field.

One consequence of deriving the truth rather than labelling it: the safeguard and the
anti-dumping findings fire on **more** entries than the scenarios that were planted
for them, because any entry of those goods from those origins attracts the measure
whether or not it was put there to. That is the measure working, not the generator
leaking.

---

## 9. What is real and what is invented

The tariff structure is the Harmonized System's: eight-digit codes whose first two
digits are the chapter and whose first four are the heading, with ad valorem,
specific and compound duty types and rates quoted per hundred kilograms, per
hectolitre or per thousand items. The valuation additions and deductions are the WTO
Valuation Agreement's Article 8. The origin rule types, the de minimis tolerance and
its wider textile allowance, the validity of a proof of origin, the first-come
first-served quota mechanics with a critical threshold and a reduction coefficient,
and the structure of definitive anti-dumping and safeguard measures are the published
ones. The duty rates and the commodity descriptions are representative of published
tariff lines rather than a live tariff on any particular day.

The importers, the suppliers, the quota volumes, the measure identifiers and every
declaration are invented. Attributing an undervaluation or a refused preference to a
real trader would be fabricating a record about a real company, so no real business
appears anywhere in the file.

## 10. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes customs_declarations.json
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `CUSTOMS_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-customs-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_ALLOCATION_CLAIMS` | `2000` | Claims in one allocation run |
| `DATASET_PATH` | `./customs_declarations.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The tolerances, the proof validity, the critical threshold, the safeguard rate, the
scheme reductions, the freight band and the valuation benchmark live in the dataset,
not in the environment, because they are what the agreements and the regulations set
rather than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-customs-key-change-me"

# Entries where less was tendered than the assessment comes to
curl -s -H "$KEY" "http://localhost:8000/api/v1/declarations?flag=DUTY_UNDERPAID&sort_by=shortfall&sort_dir=desc"

# Preferences claimed that did not hold, and what they were worth
curl -s -H "$KEY" "http://localhost:8000/api/v1/declarations?preference_refused=true"

# Preferences that hold only on the de minimis tolerance
curl -s -H "$KEY" "http://localhost:8000/api/v1/declarations?flag=TOLERANCE_RULE_APPLIED"

# Entries that cannot be assessed at all until they are corrected
curl -s -H "$KEY" "http://localhost:8000/api/v1/declarations?assessable=false"

# Suppliers paying the residual anti-dumping rate
curl -s -H "$KEY" "http://localhost:8000/api/v1/declarations?flag=RESIDUAL_ANTI_DUMPING_RATE_APPLIED&sort_by=duty&sort_dir=desc"

# Quotas that ran out, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/quotas/balances?exhausted=true&sort_by=utilisation"

# Re-run one quota with the reduction coefficient, then commit it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/quotas/allocate -d '{
  "request_id": "39d2c70b-8f14-4a65-91e7-2b0ca6d8457f",
  "mode": "SIMULATE",
  "allocation_id": "TRQ-09-4631-H1",
  "allocation_name": "Cotton t-shirts, first half",
  "requested_by": "m.delacroix",
  "order_number": "09.4631",
  "apply_reduction_coefficient": true
}'
```

Query parameters for `GET /api/v1/declarations`:

* filters: `importer_id`, `commodity_code`, `country_of_origin`, `agreement`,
  `order_number`, `flag`, `severity` (all repeatable), `declaration_date`,
  `duty_basis`, `claims_preference`, `preference_granted`, `preference_refused`,
  `assessable`, `min_duty_eur`, `min_shortfall_eur`;
* `sort_by`: `date` (default), `value`, `duty`, `shortfall` or `declaration_id`,
  with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/quotas/balances` takes `order_number`, `critical`, `exhausted` and
`min_utilisation_pct`, and sorts by `utilisation`, `volume`, `saved`, `claims` or
`order`.

Errors:

* 404 `IMPORTER_NOT_FOUND`, `COMMODITY_CODE_NOT_FOUND`, `COUNTRY_NOT_FOUND`,
  `AGREEMENT_NOT_FOUND`, `QUOTA_NOT_FOUND`, `FLAG_NOT_FOUND`,
  `SEVERITY_NOT_FOUND`;
* 409 `ALLOCATION_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_CLAIMS`;
* 422 `NO_CLAIMS_IN_SCOPE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 11. Data lifecycle

* An assessment is a tax decision. Keep the value as built up line by line, the rate
  applied and why, the quota balance found and left, and the proof relied on, for as
  long as the recovery and repayment windows run — which is years.
* Keep the proof of origin, not a note that one existed. A verification request
  arriving two years later asks for the document, and "we had one" is not an answer.
* Keep the quota balance as it stood at acceptance. Recomputing it later from the
  current balance gives the wrong answer for every entry near exhaustion, and those
  are exactly the entries that get challenged.
* Keep the exchange rate used, not just the invoice currency. A rate that is
  recalculated at audit time changes the value, the duty and the tax.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic
  dataset, for validation. The engine never reads them.

## 12. Production hardening

* Assess in date order and record the balance at acceptance. Every dispute about a
  tariff-rate quota is a dispute about what was left on a particular day, and a
  system that cannot answer that question has no defence.
* Separate "cannot be assessed" from "assessed at nil". A missing supplementary unit
  and a zero rate both produce no duty, and treating them alike loses the revenue on
  every entry where the unit was simply left off.
* Model the preference as a chain of independent tests, not a boolean. "Preference
  refused" tells an importer nothing; "the proof was of a type this agreement does
  not accept" tells them what to do next.
* Apply the tolerance only to the rules it applies to. Letting it rescue a value rule
  is the most common way a system grants a preference the agreement does not give.
* Keep trade defence duties outside the preference logic. They are not customs duty
  and a preference does not touch them; combining the two understates the liability
  on exactly the goods where it is largest.
* Implement the reduction coefficient. Strict queue order inside a day is simpler,
  defensible-sounding and not the rule, and the entries it disadvantages are the ones
  with the money to say so.
