# Building Permit Zoning & Plan Review

A FastAPI + Pydantic v2 plan-review service for a fictional municipality's building department. It
reviews a queue of 500 permit applications against the zoning ordinance and the adopted building
code, returns a finding for every standard that is not met, prices the permit, tracks the statutory
review clock, and records the decision.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `permit_applications.json`: the jurisdiction's ordinance parameters, 8 zoning districts with their bulk and use tables, 4 overlay districts, 21 use classes, the parking and egress standards, the fee schedule, the document catalogue, and the 500 permit applications. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. The zoning envelope

Every dimensional standard is reported as **required against proposed**, with the source that
governs it.

| Standard | Rule |
|---|---|
| Minimum lot area and width | Against the **net** lot area — a flag lot's pole area does not count |
| Setbacks | Front, side, rear; a **corner** lot takes a street-side yard of at least the interior side dimension, a **through** lot fronts on both streets (its rear yard is a front yard), and a **flag** lot has no street frontage, so its front yard is the side dimension |
| Lot coverage | `footprint / net lot area` |
| Floor area ratio | `gross floor area / net lot area` |
| Height | In feet and in stories, both checked |
| Daylight plane | `required side yard + (height − plane start) × slope` — every foot of wall above the plane's start height buys more side yard |

**Overlays.** Historic, flood, airport-approach and coastal overlays sit on top of the base zone.
Where both speak to a standard the **more restrictive governs**, and the response names which one
did (`governed_by`). The airport overlay applies the 14 CFR 77.19 approach surface at the published
slope, so the allowed height falls as the site approaches the runway end; the coastal overlay
applies a shoreline setback. A demolition is not judged against the building envelope at all.

## 2. Legal nonconformity and the 50 per cent rule

A structure built before the ordinance took effect may be continued even though it no longer meets
the standards. The service works out which dimensions are nonconforming, measures the expansion as
`(proposed − existing) / existing` of gross floor area, and compares it with the ordinance's
threshold. Within the threshold the encroachment is **protected** and is not written up; beyond it
the protection is forfeit, `NONCONFORMING_EXPANSION_EXCEEDED` is raised and the whole structure is
judged against today's standards.

In the special flood hazard area, 44 CFR 59.1 and 60.3 apply the **substantial improvement** test:

```
improvement cost = construction valuation + improvements over the look-back period
ratio            = improvement cost / market value of the structure
substantial      = ratio >= 0.50
```

A substantial improvement — and any new construction in the flood zone — must have its lowest
floor at **base flood elevation plus the local freeboard**. Anything below that is
`FLOOD_ELEVATION_DEFICIENT`, which the building official cannot waive: the community's standing in
the National Flood Insurance Program depends on it.

## 3. Parking, loading and accessibility

```
residential demand   stalls per unit by bedroom count, plus guest parking above the unit threshold
non-residential      stalls per 1,000 sf by use class
shared parking       demand x the use's peak factor for each period; the site is sized to its
                     worst single period, and only when that is lower than the sum of the peaks
transit reduction    a percentage off, within the proximity distance of a stop
accessible stalls    ADA 2010 Standards table 208.2 on the spaces provided
van accessible       ADA 208.2.4: one in every six accessible spaces, or fraction thereof
bicycle and loading  per unit and per 1,000 sf, with a minimum and three loading thresholds
```

The accessible and van-accessible requirements are federal, so they are in the
never-waivable set alongside the floodplain and airport findings.

## 4. Occupancy, egress and fire

| Quantity | Source |
|---|---|
| Occupant load | IBC table 1004.5 area-per-occupant factor, on gross or net area by use |
| Exits required | IBC 1006.3, with the single-exit allowance up to the group's limit, then 2 to 500 occupants, 3 to 1,000, 4 above |
| Egress capacity | IBC 1005.3: 0.3 in per occupant for stairways and 0.2 for other components, relaxed to 0.2 and 0.15 in a sprinklered building with voice evacuation |
| Minimum widths | IBC 1011.2 and 1020.3 absolute minimums, which govern at small occupant loads |
| Common path and dead ends | By occupancy group, with the longer sprinklered limits |
| Sprinklers | IBC 903.2 by group: fire area, occupant load, stories and combined area, plus 903.2.11.3 for Group R above 55 feet |

Every sprinkler requirement is returned with the IBC section that produced it.

## 5. Completeness, routing and the review clock

The required document set and the review disciplines (zoning, structural, fire, public works,
health, historic) are **derived from the facts** of the application rather than from a fixed list:
a valuation above the structural review threshold pulls in calculations and a geotechnical report,
an impervious increase above the threshold pulls in stormwater, a restaurant pulls in health, a
historic overlay pulls in the preservation commission.

The statutory clock runs from the received date and is **tolled** while a request for information
is outstanding:

```
elapsed   = as_of - received_date
tolled    = sum over RFIs of (responded_date or as_of) - issued_date
net       = max(0, elapsed - tolled)
remaining = statutory_days(work_type) - net
status    = EXPIRED if remaining < 0, AT_RISK within the at-risk window, else ON_TRACK
```

Incompleteness, outstanding discipline review and an expired clock are **process** findings: they
stop a permit from issuing but they are not code violations, and they are reported separately from
the violations and the conditions.

## 6. Fees

```
building permit fee = bracket base fee + (valuation - bracket lower) / 1000 x bracket rate
plan review         = a percentage of the building permit fee
impact fees         = per dwelling unit (school, park, transportation)
                      + per 1,000 sf of non-residential floor area (transportation, fire)
state surcharge     = max(minimum, (permit + plan review) x surcharge percentage)
```

All money is `Decimal`, rounded half-up to the cent.

## 7. The decision

The recommendation is the **worst** outcome the findings support: `DENY` for a prohibited use (only
a rezoning cures it), `CORRECTIONS_REQUIRED` for any other violation, `INCOMPLETE` for a missing
submittal, `REFER_TO_HEARING` for a conditional use or a certificate of appropriateness,
`APPROVE_WITH_CONDITIONS` for anything else conditionable, otherwise `APPROVE`.

`POST /api/v1/permits/decision` records what the official actually did. Relief is granted by
naming the instrument, and the service checks that the instrument **reaches** the finding: a
variance cures a dimensional standard, an administrative adjustment a small yard or parking
shortfall, a conditional use permit a conditional use, a certificate of appropriateness a historic
review, and an alternative means and methods approval a building-code finding. An instrument dated
in the future, or one aimed at a finding the application does not carry, is rejected with its
reason. Issuing over an unrelieved violation, over an incomplete application, over outstanding
discipline review, or without the conditions a conditional use requires, is refused with a 422; so
is a denial with nothing on the record to deny.

`PREVIEW` changes nothing; `ISSUE` commits under a lock, is reflected by the review endpoint
afterwards, and a second decision on the same application is refused with 409
`APPLICATION_ALREADY_DECIDED`. `request_id` makes the call idempotent, and the same id with a
different payload is refused with 409 `IDEMPOTENCY_KEY_REUSED`.

**Measured against the seeded ground truth**: every one of the 22 seeded finding codes is detected
on 100 per cent of the applications that carry it, and the reviewer raises nothing that was not
seeded — all 120 clean applications come back with no violation and no condition.

---

## 8. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `PERMIT_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-permit-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `DIMENSION_TOLERANCE_FT` | `0.05` | Drafting tolerance before a dimension is called short |
| `AREA_TOLERANCE_SF` | `0.5` | Same, for areas |
| `RATIO_TOLERANCE` | `1e-9` | Same, for coverage and floor area ratio |
| `MAX_CONDITIONS` | `40` | Conditions per decision |
| `MAX_WAIVERS` | `20` | Instruments of relief per decision |
| `DATASET_PATH` | `./permit_applications.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-permit-key-change-me"

# Everything that will blow the statutory clock, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/permits/review?clock_status=EXPIRED&sort_by=days_remaining"

# Flood-zone work that triggers the 50 per cent rule
curl -s -H "$KEY" "http://localhost:8000/api/v1/permits/review?in_sfha=true&finding=SUBSTANTIAL_IMPROVEMENT_TRIGGERED"

# Issue a permit over a side-yard variance, with a condition
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/permits/decision -d '{
  "request_id": "8a7b6c5d-4e3f-4a2b-9c8d-7e6f5a4b3c2d",
  "mode": "ISSUE",
  "application_id": "APP-2026-00001",
  "action": "ISSUE_WITH_CONDITIONS",
  "reviewer": "A. Okafor, Building Official",
  "conditions": [
    {"code": "SURVEY_BEFORE_FOUNDATION",
     "text": "A licensed surveyor must verify the side yard before the foundation inspection."}
  ],
  "waivers": [
    {"finding_code": "SIDE_SETBACK_ENCROACHMENT", "instrument": "VARIANCE",
     "reference": "VAR-2026-014", "granted_date": "2026-10-01"}
  ],
  "fee_paid": "12480.55"
}'
```

Query parameters for `GET /api/v1/permits/review`:

* filters: `zone_code`, `overlay`, `use_class`, `work_type`, `applicant_type`, `status`,
  `recommendation`, `finding` (all repeatable), `severity`, `clock_status`, `in_sfha`, `decided`,
  `received_from`, `received_to`, `min_valuation`;
* `sort_by`: `violations` (default), `days_remaining`, `valuation`, `fees`, `received_date` or
  `application_id`, with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

The summary is computed over the **filtered** rows, so narrowing the query narrows the totals.

Errors:

* 404 `ZONE_NOT_FOUND`, `OVERLAY_NOT_FOUND`, `USE_CLASS_NOT_FOUND`, `FINDING_CODE_NOT_FOUND`,
  `APPLICATION_NOT_FOUND`;
* 409 `APPLICATION_ALREADY_DECIDED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_CONDITIONS`, `TOO_MANY_WAIVERS`;
* 422 `INVALID_DATE_RANGE`, `INVALID_RECOMMENDATION`, `UNKNOWN_FINDING_CODE`,
  `OUTSTANDING_VIOLATIONS`, `APPLICATION_NOT_COMPLETE`, `DISCIPLINE_REVIEW_OUTSTANDING`,
  `CONDITIONS_REQUIRED`, `NO_GROUNDS_FOR_DENIAL`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 9. Data lifecycle

* Permit records are public records in most jurisdictions, and plan sets are usually not: keep the
  drawings behind the counter and publish the record, not the file.
* Keep the issued permit, its conditions and its inspection history for the life of the structure.
  A nonconforming-use determination made today is evidence in a dispute decades from now, and so is
  the elevation certificate.
* Floodplain records have their own retention: the community's NFIP standing depends on being able
  to produce the substantial-improvement arithmetic and the post-construction elevation
  certificate.
* Applicant names and addresses are personal data even in a public record; redact them in bulk
  exports and in the open-data feed unless the ordinance says otherwise.
* `synthetic_scenario` and `synthetic_expected_findings` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 10. Production hardening

* Drive the bulk table, the use table and the fee schedule from the adopted ordinance text with an
  effective date on every row, and review an application against the ordinance **in force on its
  vesting date**, not today's.
* Take the geometry from the parcel layer and the submitted survey rather than from typed
  dimensions, and compute setbacks against the actual lot lines; typed numbers are where most
  appeals start.
* Put the variance, conditional use and certificate of appropriateness records in the same system,
  so relief attaches to the parcel and is found automatically at the next application.
* Publish the review status and the shot clock to the applicant; most of the complaint volume in a
  building department is people asking where their application is.
* Reconcile the fee arithmetic against the cashiering system nightly, and keep the bracket table
  under the same change control as the ordinance — a quietly edited fee table is an audit finding.
