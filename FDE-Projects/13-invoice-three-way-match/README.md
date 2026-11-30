# Invoice Three-Way Match & Fraud Screening

An accounts-payable control service built on FastAPI + Pydantic v2. Every supplier invoice is matched against its **purchase order** (what was ordered, and at what price) and its **goods receipt** (what actually arrived). The invoice is then screened for the patterns behind most AP losses, given a risk score, and routed to a payment decision.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `ap_invoice_ledger.json`: vendor master, purchase orders, goods receipts and 500 invoices, with labelled fraud and error scenarios. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Matching and screening pipeline

```
OCR / e-invoice (UBL, PEPPOL, EDI 810) ──► POST /api/v1/invoices/match
  1 Vendor master    status, currency, remit-to bank account hash vs master, recent bank change
  2 PO header        exists, same vendor, OPEN, invoice date ≥ PO date
  3 Line match       per PO line: price variance vs tolerance (max of 2% or $5 per line)
                     cumulative invoiced qty (FIFO by receipt date) vs ordered qty and GRN net received qty
  4 Arithmetic       Σ lines = subtotal; Σ qty·price·tax_rate = tax (±$0.05); subtotal + tax = total
  5 Duplicates       normalised invoice number ("INV-004512" ≡ "4512"); same vendor and same total within 30 days
  6 Fraud screens    split below approval threshold, round amounts, blocked vendor, PO vendor mismatch
  7 Risk score       weighted sum (capped at 100) → decision → approvals required → early-pay advice
```

### Exception codes

| Severity | Codes | Effect |
|---|---|---|
| **FRAUD** | `BANK_ACCOUNT_MISMATCH`, `DUPLICATE_INVOICE_NUMBER`, `SPLIT_BELOW_APPROVAL_THRESHOLD`, `VENDOR_BLOCKED`, `PO_VENDOR_MISMATCH`, `VENDOR_UNKNOWN` | `BLOCK_PAYMENT` and route to the fraud review team |
| **HARD** | `PRICE_VARIANCE`, `QTY_EXCEEDS_RECEIPT`, `QTY_EXCEEDS_PO`, `UNMATCHED_LINE`, `TAX_MISMATCH`, `TOTAL_MISMATCH`, `POSSIBLE_DUPLICATE_AMOUNT`, `PO_NOT_FOUND`, `PO_NOT_OPEN`, `NO_GOODS_RECEIPT`, `CURRENCY_MISMATCH`, `FUTURE_DATED` | `HOLD` until resolved |
| **SOFT** | `NO_PO`, `BANK_RECENTLY_CHANGED`, `INVOICE_PREDATES_PO`, `ROUND_AMOUNT` | `ROUTE_FOR_REVIEW` |

`AUTO_APPROVE` happens only when there are no exceptions and the risk score is below 20. Invoices at or above the $10,000 approval threshold always need sign-off from the budget owner and the finance controller. Non-PO invoices also need the cost-centre owner.

### Early-payment discounts

Payment terms such as `2/10 NET30` are parsed into a discount deadline and amount. The annualised return is `pct/(100−pct) × 365/(net−discount days)`; for 2/10 NET30 that is about 37%, which usually beats the cost of capital.

### Bank-change and BEC defence

Remit-to account numbers arrive in the request, are hashed with SHA-256 straight away, and only the hash and the last 4 digits are kept. A mismatch with the vendor master always blocks payment. Verify any change by calling the vendor back on a number already in the master file, never one printed on the invoice.

---

## 2. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot if missing
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `AP_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-ap-key-change-me"]` | A JSON list. Replace it before deploying. |
| `PRICE_TOLERANCE_PCT` / `PRICE_TOLERANCE_ABS` | `2.0` / `5.00` | Unit-price tolerance (percent, and dollars per line) |
| `TAX_TOLERANCE_ABS` | `0.05` | |
| `APPROVAL_THRESHOLD` | `10000.00` | |
| `SPLIT_WINDOW_DAYS` | `5` | |
| `DUPLICATE_AMOUNT_WINDOW_DAYS` | `30` | |
| `BANK_CHANGE_ALERT_DAYS` | `45` | |
| `ROUND_AMOUNT_MIN` | `1000.00` | |
| `REVIEW_RISK_THRESHOLD` | `20` | |

### Examples

```bash
KEY="X-API-Key: dev-ap-key-change-me"
# Blocked payments, highest risk first
curl -s -H "$KEY" "http://localhost:8000/api/v1/invoices/exceptions?decision=BLOCK_PAYMENT&sort_by=risk"
# Price variances older than 10 days
curl -s -H "$KEY" "http://localhost:8000/api/v1/invoices/exceptions?exception_code=PRICE_VARIANCE&min_aging_days=10"

curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/invoices/match -d '{
  "submission_id": "3c9a1f0e-7b2d-4e5f-8a6b-1c2d3e4f5a6b",
  "invoice": {
    "vendor_id": "V00001", "vendor_invoice_number": "INV-77881", "po_number": "PO-2026-000001",
    "invoice_date": "2026-10-09", "lines": [{"po_line_no": 1, "description": "Nitrile gloves", "quantity": 10,
    "unit_price": "9.80", "tax_rate": "0.0825"}], "subtotal": "98.00", "tax": "8.09", "total": "106.09",
    "remit_to_account_number": "1234567890", "remit_to_routing_number": "021000021"
  }
}'
```

To re-screen an existing invoice (for example after a goods receipt is posted), send `{"submission_id": "3f2a9c1e-7b4d-4e8a-9f0c-1d2e3f4a5b6c", "invoice_id": "API-000123"}`.

---

## 3. Data lifecycle and controls

* **Retention.** Invoices, POs and GRNs are kept for 7 years (IRS and SOX retention). Screening results are reproducible from the stored documents and the configuration version.
* **Segregation of duties.** The person who raises a PO cannot approve its invoice. Vendor-master bank changes need maker-checker approval. Exposing `approvals_required` lets the workflow engine enforce both.
* **Audit.** Log the decision, risk score and exception codes for every match with a request ID. Never log bank account numbers.

## 4. Production hardening

* Back the ledger with PostgreSQL. Add a unique index on `(vendor_id, normalized_invoice_number)` to catch duplicates at write time, and a materialised view for invoiced quantity per PO line.
* Add vendor-level Benford's-law analysis on first digits and statistical outlier detection on amounts, run as nightly batch jobs feeding `risk_tier`.
* Integrate with the ERP (SAP MIRO, Oracle AP, NetSuite) through outbound events: `invoice.blocked`, `invoice.approved`.
