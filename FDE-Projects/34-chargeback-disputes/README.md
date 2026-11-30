# Card Chargeback Dispute Lifecycle

A FastAPI + Pydantic v2 decision engine for a card-accepting merchant's open chargeback inventory. It answers the two questions a disputes team asks about every case: **when must this be answered**, and **is it worth answering**. For each dispute it computes the binding deadline on the banking calendar, works out whether the issuer already owns the loss, verifies every exhibit against the transaction record, estimates the win probability from a transparent model, and recommends the action with the lowest expected loss among the filings the stage allows.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `disputes_ledger.json`: the merchant's processing profile, the four networks with their windows and fees, 54 reason codes with per-code evidence matrices, the monitoring-programme thresholds, FX rates, and 500 disputes with full authorisation, order, fulfilment, refund and evidence records. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

> Every response window, fee and monitoring threshold in the dataset is **illustrative**. Refresh them from the current Visa, Mastercard, American Express and Discover rule books before operational use.

---

## 1. Deadline arithmetic

```
window        the network's response window in calendar days for the stage the case is in
                (inquiry, first chargeback, representment, pre-arbitration, arbitration)
computed      received_date + window
binding       min(computed, the deadline the acquirer stated on the case)
                rolled BACK to the previous banking day when it lands on a weekend or a
                Federal Reserve bank holiday - networks do not extend a window
reported      business days remaining (negative when the window has closed), calendar days,
                the source of the binding date, and an internal target three business days earlier
```

The bank-holiday calendar is computed per year, with the Federal Reserve observance rule: a Sunday holiday is observed on the Monday, a Saturday holiday is not observed. On the 500-dispute ledger, every binding deadline and every business-day count matches an independent recomputation in the test suite.

## 2. Liability shift

Before any evidence is weighed, the engine decides whether the loss is the issuer's:

| Mechanism | Codes | Issuer keeps the loss when | It moves to the merchant when |
|---|---|---|---|
| EMV chip liability shift | Visa 10.1, 10.2; Mastercard 4870, 4871; Amex F30; Discover UA05 | The transaction was chip-read on an EMV-certified terminal | A magnetic-stripe fallback, or a terminal that was never certified |
| 3-D Secure | Visa 10.4; Mastercard 4837, 4863; Amex F24, F29; Discover UA02 | The transaction carries a 3-D Secure authentication with an authenticated ECI (and, on the networks that honour it, an attempted authentication) | No authentication was attempted |

When the shift lands on the issuer the recommendation is `ESCALATE_TO_ISSUER`: assert the rule rather than argue the merits, because the chargeback was raised against the network's own rules. The test proves both directions — chip-read on a certified terminal is always the issuer's, a fallback on an uncertified terminal is always the merchant's.

## 3. Evidence matrix

Every reason code carries its own required and supporting evidence set, and **every exhibit is verified against the transaction record rather than taken on trust**:

* proof of delivery needs a carrier, a tracking number and a delivery confirmation (digital goods substitute an access log);
* the compelling-evidence set for a 10.4 needs cardholder identifiers plus prior undisputed transactions on the same card;
* a 13.2 needs the cancellation policy, proof the cardholder accepted it, and the cancellation record.

Exhibits the case file claims but the data cannot back are reported in `evidence_claimed_not_verifiable` and excluded from the completeness score. Fatal defects (no proof of delivery, billed after cancellation, late presentment outside the code's window, representment not permitted, liability shifted to the merchant) are listed separately from advisories.

**Credit already issued.** A full credit issued *before* the dispute arrived is the "credit previously issued" remedy and the strongest exhibit there is, so the case is represented with that proof rather than paid twice. A credit issued *after* the dispute is a duplicate the acquirer must reverse, so the recommendation is to accept and not refund again. The two cases are distinguished by date, and both are reported on `refund_check`.

## 4. Win probability and cost-benefit

A transparent additive log-odds model, reported factor by factor so a reviewer can see what moved the number:

```
logit = base rate for the reason-code category + network effect
      + 1.2 x (evidence completeness - 0.5)
      + named contributions for each missing required exhibit, AVS and CVV results, 3-D Secure,
        EMV, delivery and access proof, prior undisputed transactions, terms acceptance,
        every detected defect, and the stage
p     = sigmoid(logit), clamped to [0.02, 0.97]
```

The recommendation is then the action with the lowest expected loss among the transitions the stage legally allows, subject to a 20 % probability floor to represent and 50 % to go to pre-arbitration, and a minimum net benefit of 5 USD over simply accepting. Expected recovery never exceeds the disputed amount, and a case is only fought when the net benefit is positive — both checked across the whole ledger in the test suite.

`DRAFT` assembles the packet and changes nothing. `SUBMIT` records the response under a lock, advances the stage through the legal transition table, and is refused for a case already answered, closed, or past its binding deadline. Overriding the recommended action requires a reason. `request_id` makes the call idempotent, and reusing a key with a different payload returns 409.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot (deadlines are anchored to "now")
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `CHARGEBACK_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-chargeback-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `INTERNAL_BUFFER_BUSINESS_DAYS` | `3` | Internal target ahead of the binding deadline |
| `DEADLINE_WARNING_BUSINESS_DAYS` | `3` | Warning window on the queue |
| `MIN_WIN_PROBABILITY_TO_REPRESENT` | `0.20` | Floor to file a representment |
| `MIN_WIN_PROBABILITY_PRE_ARBITRATION` | `0.50` | Floor to escalate to pre-arbitration |
| `MIN_NET_BENEFIT_USD` | `5.00` | Minimum advantage over accepting |
| `ARBITRATION_ESCALATION_RATE` | `0.25` | Probability an issuer pushes a case to arbitration |
| `MAX_ADDITIONAL_EVIDENCE_ITEMS` | `20` | Exhibits a caller may add to a packet |
| `WIN_PROBABILITY_FLOOR` / `_CEILING` | `0.02` / `0.97` | Clamp on the model |
| `DATASET_PATH` | `./disputes_ledger.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-chargeback-key-change-me"

# Everything due inside three business days, soonest first
curl -s -H "$KEY" "http://localhost:8000/api/v1/disputes/queue?max_business_days_to_deadline=3&sort_by=deadline"

# Fraud cases the issuer actually owns
curl -s -H "$KEY" "http://localhost:8000/api/v1/disputes/queue?category=FRAUD&liability_shift=ISSUER"

# Cases worth fighting, by net benefit
curl -s -H "$KEY" "http://localhost:8000/api/v1/disputes/queue?action=REPRESENT&sort_by=net_benefit"

# Assemble a response packet without filing it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/disputes/respond -d '{
  "request_id": "2f1e0d9c-8b7a-4695-9c4d-3e2f1a0b9c8d",
  "dispute_id": "DSP-00301",
  "mode": "DRAFT"
}'
```

Query parameters for `GET /api/v1/disputes/queue`: `network`, `reason_code`, `category`, `stage`, `currency`, `amount_band_filter`, `min_amount_usd`, `max_amount_usd`, `max_business_days_to_deadline`, `action` (repeatable), `evidence_gap`, `liability_shift`, `answered`, `min_win_probability`, `sort_by` (`deadline`, `amount`, `win_probability`, `net_benefit`, `expected_recovery`), `page`, `page_size`.

The summary reports exposure by category, stage, network and recommended action, counts by category and stage, deadlines inside the warning window, the mean win probability, and the merchant's dispute and fraud ratios against the network monitoring-programme thresholds (Visa's dispute monitoring programme and the Mastercard equivalents).

Errors: 404 `DISPUTE_NOT_FOUND`, `REASON_CODE_NOT_FOUND` or `CURRENCY_NOT_FOUND`; 409 `DISPUTE_ALREADY_ANSWERED`, `DISPUTE_CLOSED`, `PAST_RESPONSE_DEADLINE`, `NO_ACTION_AVAILABLE` or `IDEMPOTENCY_KEY_REUSED`; 413 `TOO_MANY_EVIDENCE_ITEMS`; 422 `STAGE_TRANSITION_ILLEGAL`, `REPRESENTMENT_NOT_PERMITTED`, `NO_LIABILITY_SHIFT`, `NO_VERIFIABLE_EVIDENCE`, `INVALID_RANGE` or `VALIDATION_ERROR`.

---

## 6. Data lifecycle

* Dispute case files are evidence in a financial process. Keep them for the longest applicable retention: the networks expect records to support arbitration for at least the case lifecycle plus a year, and card-industry practice is commonly seven years alongside the settlement records.
* The evidence packet contains cardholder personal data (names, addresses, device and IP data, order history). Under PCI DSS the primary account number must never be stored in the clear: the dataset carries only a token, a bank identification number and the last four digits, which is what a representment actually needs.
* Never put the full card number, the card verification value or authentication data into an evidence packet, even when the reason code asks for a "transaction record".
* `synthetic_scenario` exists only in the synthetic dataset for measuring agreement. The engine never reads it.

## 7. Production hardening

* Ingest disputes through the acquirer's or processor's API (or the network's own file feed) and reconcile case numbers both ways, so a case can never be worked twice or missed.
* Pull the rule books into a versioned policy store with effective dates, and run the engine against the version in force on the dispute's received date rather than today's.
* Replace the hand-weighted log-odds model with one fitted on the merchant's own outcomes, keeping the factor breakdown so the recommendation stays explainable to the disputes team and to the acquirer.
* Automate evidence collection from the order, fulfilment and authentication systems, and fail a representment build when a required exhibit cannot be proved rather than filing a weak packet.
* Watch the monitoring-programme ratios daily and alert before a threshold breach, since the remedies (fines, review programmes) cost far more than any individual case.
