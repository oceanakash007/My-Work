#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``ap_invoice_ledger.json`` for the Invoice Three-Way Match & Fraud
Screening service.

Sections
--------
* ``vendors``: vendor master (tax ID, remit-to bank account as a hash plus
  last 4 digits, bank-change date, payment terms, status, risk tier).
* ``purchase_orders``: POs with line items (SKU, quantity, unit price, unit of
  measure), approver and approval date.
* ``goods_receipts``: GRNs per PO with received and rejected quantities.
* ``invoices``: 500 supplier invoices that reference PO lines, with tax,
  totals, the remit-to account printed on the invoice, and a
  ``synthetic_scenario`` label.

Seeded scenarios: CLEAN, PRICE_VARIANCE, QTY_OVER_RECEIPT, DUPLICATE,
BANK_CHANGE_FRAUD, NO_PO, SPLIT_BELOW_THRESHOLD, TAX_MISCALC and
VENDOR_BLOCKED. All vendors are fictional. Deterministic for a given seed
and anchor. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "ap_invoice_ledger.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 13_2026
SCHEMA_VERSION = "1.0.0"
APPROVAL_THRESHOLD = Decimal("10000.00")

VENDOR_NAMES = ["Apex Industrial Supply", "Brightline Office Products", "Cascade Packaging Co.", "Delta Electrical Wholesale",
                "Evergreen Janitorial", "Foundry Metals Inc.", "Granite IT Services", "Harbor Freight Logistics LLC",
                "Ironwood Lumber", "Juniper Lab Supplies", "Keystone Safety Gear", "Lakeside Catering",
                "Meridian Chemicals", "Northstar Printing", "Orchard Fleet Parts", "Pinnacle HVAC Services",
                "Quartz Semiconductor Components", "Redwood Facilities Mgmt", "Summit Engineering Consultants",
                "Tidewater Marine Supply", "Union Plastics", "Vanguard Security Systems", "Westfield Uniforms",
                "Yellowstone Fasteners", "Zenith Software Licensing", "Atlas Tooling", "Bluebird Courier",
                "Copperleaf Electrical", "Driftwood Furniture", "Elmstone Analytics"]
CATALOG = [("SKU-1001", "Nitrile gloves (box of 100)", "BOX", 9.80), ("SKU-1002", "Safety glasses", "EA", 6.25),
           ("SKU-1003", "Copier paper A4 (case)", "CASE", 42.00), ("SKU-1004", "Corrugated box 18x12x12", "EA", 1.35),
           ("SKU-1005", "LED panel 2x4", "EA", 68.00), ("SKU-1006", "Steel sheet 4x8 16ga", "EA", 112.00),
           ("SKU-1007", "Cat6 cable 1000ft", "ROLL", 165.00), ("SKU-1008", "Hydraulic oil 5gal", "PAIL", 74.50),
           ("SKU-1009", "Laptop (14in business)", "EA", 1180.00), ("SKU-1010", "Industrial degreaser 55gal", "DRUM", 640.00),
           ("SKU-1011", "Pallet wrap 18in", "ROLL", 24.00), ("SKU-1012", "Hi-vis vest", "EA", 8.40),
           ("SKU-1013", "HVAC filter MERV13", "EA", 18.90), ("SKU-1014", "Consulting hours", "HR", 165.00),
           ("SKU-1015", "Software license seat (annual)", "EA", 420.00), ("SKU-1016", "Hex bolt M10 (box 50)", "BOX", 21.50),
           ("SKU-1017", "Forklift tire", "EA", 289.00), ("SKU-1018", "Lab pipette tips (rack)", "RACK", 14.20)]
TERMS = ["NET30", "NET30", "NET45", "NET60", "2/10 NET30", "1/15 NET45"]
SCENARIOS = (["CLEAN"] * 58 + ["PRICE_VARIANCE"] * 9 + ["QTY_OVER_RECEIPT"] * 8 + ["DUPLICATE"] * 6 + ["BANK_CHANGE_FRAUD"] * 4
             + ["NO_PO"] * 5 + ["SPLIT_BELOW_THRESHOLD"] * 4 + ["TAX_MISCALC"] * 4 + ["VENDOR_BLOCKED"] * 2)


def bank(rng: random.Random) -> dict[str, str]:
    acct = f"{rng.randint(10**9, 10**10 - 1)}"
    return {"account_hash": hashlib.sha256(f"acct|{acct}".encode()).hexdigest(), "last4": acct[-4:],
            "routing_last4": f"{rng.randint(0, 9999):04d}"}


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    vendors = []
    for i, name in enumerate(VENDOR_NAMES, start=1):
        changed = today - timedelta(days=rng.randint(5, 25)) if i % 9 == 0 else today - timedelta(days=rng.randint(200, 1500))
        vendors.append({"vendor_id": f"V{i:05d}", "name": name, "tax_id": f"{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}",
                        "country": rng.choice(["US", "US", "US", "CA", "MX"]), "currency": "USD",
                        "remit_to": bank(rng), "bank_changed_at": changed.isoformat(),
                        "payment_terms": rng.choice(TERMS), "status": "BLOCKED" if i in (7, 23) else "ACTIVE",
                        "risk_tier": rng.choice(["LOW", "LOW", "MEDIUM", "HIGH"]),
                        "onboarded_at": (today - timedelta(days=rng.randint(300, 3000))).isoformat()})
    pos, grns, invoices = [], [], []
    invoiced_numbers: dict[str, list[str]] = {}
    tax_rates = [Decimal("0.0000"), Decimal("0.0625"), Decimal("0.0725"), Decimal("0.0825")]
    for n in range(count):
        scenario = rng.choice(SCENARIOS)
        vendor = rng.choice([v for v in vendors if (v["status"] == "BLOCKED") == (scenario == "VENDOR_BLOCKED")])
        po_date = today - timedelta(days=rng.randint(20, 120))
        lines = []
        for ln in range(1, rng.randint(1, 4) + 1):
            sku, desc, uom, price = rng.choice(CATALOG)
            qty = rng.choice([1, 2, 5, 10, 20, 40, 100]) if price < 200 else rng.choice([1, 2, 3, 5, 8])
            lines.append({"line_no": ln, "sku": sku, "description": desc, "uom": uom, "quantity": qty,
                          "unit_price": str(dec(price * rng.uniform(0.95, 1.05)))})
        po_number = f"PO-{today.year}-{n + 1:06d}"
        po_total = sum(Decimal(l["unit_price"]) * l["quantity"] for l in lines)
        if scenario != "NO_PO":
            pos.append({"po_number": po_number, "vendor_id": vendor["vendor_id"], "currency": "USD",
                        "created_at": po_date.isoformat(), "approved_by": f"EMP-{rng.randint(1000, 9999)}",
                        "status": "OPEN", "lines": lines, "total": str(dec(po_total))})
            received = po_date + timedelta(days=rng.randint(3, 14))
            grn_lines = []
            for l in lines:
                rec = l["quantity"] if scenario != "QTY_OVER_RECEIPT" else max(0, l["quantity"] - rng.randint(1, max(1, l["quantity"] // 2 or 1)))
                rej = 0 if rng.random() > 0.08 or rec < 2 else 1
                grn_lines.append({"line_no": l["line_no"], "quantity_received": rec, "quantity_rejected": rej})
            grns.append({"grn_id": f"GRN-{n + 1:06d}", "po_number": po_number, "received_at": received.isoformat(),
                         "received_by": f"WH-{rng.randint(10, 99)}", "lines": grn_lines})
        inv_date = po_date + timedelta(days=rng.randint(5, 30))
        if inv_date > today:
            inv_date = today - timedelta(days=rng.randint(0, 3))
        tax_rate = rng.choice(tax_rates)
        accepted = {g["line_no"]: g["quantity_received"] - g["quantity_rejected"] for g in grn_lines} \
            if scenario != "NO_PO" else {}
        inv_lines = []
        for l in lines:
            price = Decimal(l["unit_price"])
            qty = l["quantity"]
            if scenario not in ("QTY_OVER_RECEIPT", "NO_PO") and accepted.get(l["line_no"], qty) < qty:
                qty = max(1, accepted[l["line_no"]])  # supplier bills only accepted units (rejects credited)
            if scenario == "PRICE_VARIANCE" and l["line_no"] == 1:
                price = dec(price * Decimal(str(rng.uniform(1.06, 1.25))))
            if scenario == "QTY_OVER_RECEIPT":
                qty = l["quantity"]
            inv_lines.append({"po_line_no": l["line_no"] if scenario != "NO_PO" else None, "description": l["description"],
                              "quantity": qty, "unit_price": str(price), "tax_rate": str(tax_rate)})
        subtotal = sum(Decimal(x["unit_price"]) * x["quantity"] for x in inv_lines)
        if scenario == "SPLIT_BELOW_THRESHOLD":
            subtotal = dec(rng.uniform(9300, 9950))
            inv_lines = [{"po_line_no": None, "description": "Professional services (phase work)", "quantity": 1,
                          "unit_price": str(subtotal), "tax_rate": "0.0000"}]
            tax_rate = Decimal("0")
        tax = dec(subtotal * tax_rate)
        if scenario == "TAX_MISCALC":
            tax = dec(tax + Decimal(str(rng.choice([4.17, 11.30, 27.95]))))
        total = dec(subtotal + tax)
        number = f"{rng.choice(['INV', 'IN', ''])}{rng.randint(10000, 99999)}"
        remit = vendor["remit_to"] if scenario != "BANK_CHANGE_FRAUD" else bank(rng)
        inv = {"invoice_id": f"API-{n + 1:06d}", "vendor_id": vendor["vendor_id"], "vendor_invoice_number": number,
               "po_number": po_number if scenario not in ("NO_PO", "SPLIT_BELOW_THRESHOLD") else None,
               "invoice_date": inv_date.isoformat(), "received_at": (inv_date + timedelta(days=rng.randint(0, 4))).isoformat(),
               "currency": "USD", "payment_terms": vendor["payment_terms"], "lines": inv_lines,
               "subtotal": str(dec(subtotal)), "tax": str(tax), "total": str(total), "remit_to": remit,
               "status": "RECEIVED", "synthetic_scenario": scenario}
        invoices.append(inv)
        invoiced_numbers.setdefault(vendor["vendor_id"], []).append(number)
        if scenario == "DUPLICATE":
            dup = json.loads(json.dumps(inv))
            dup["invoice_id"] = f"API-{n + 1:06d}D"
            dup["vendor_invoice_number"] = number.lstrip("INV").lstrip("IN").zfill(len(number) + 1)  # "INV04512" vs "004512"
            dup["received_at"] = (date.fromisoformat(inv["received_at"]) + timedelta(days=rng.randint(2, 9))).isoformat()
            invoices.append(dup)
        if scenario == "SPLIT_BELOW_THRESHOLD":
            twin = json.loads(json.dumps(inv))
            twin["invoice_id"] = f"API-{n + 1:06d}S"
            twin["vendor_invoice_number"] = f"{number}-2"
            sub2 = dec(rng.uniform(9100, 9950))
            twin["lines"][0]["unit_price"] = str(sub2)
            twin["subtotal"] = str(sub2)
            twin["total"] = str(sub2)
            twin["invoice_date"] = (inv_date + timedelta(days=rng.randint(0, 2))).isoformat()
            invoices.append(twin)
    return {"vendors": vendors, "purchase_orders": pos, "goods_receipts": grns, "invoices": invoices}


def validate(body: dict[str, Any]) -> None:
    v = {x["vendor_id"] for x in body["vendors"]}
    p = {x["po_number"] for x in body["purchase_orders"]}
    ids = set()
    for inv in body["invoices"]:
        if inv["invoice_id"] in ids:
            raise AssertionError("duplicate internal invoice id")
        ids.add(inv["invoice_id"])
        if inv["vendor_id"] not in v or (inv["po_number"] and inv["po_number"] not in p):
            raise AssertionError(f"{inv['invoice_id']}: dangling reference")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    body["invoices"] = body["invoices"][:count]
    validate(body)
    return {"metadata": {"dataset": "ap_invoice_ledger", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["invoices"]), "vendor_count": len(body["vendors"]),
                         "po_count": len(body["purchase_orders"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "approval_threshold": str(APPROVAL_THRESHOLD), "notes": "Fictional vendors; synthetic data."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    sc: dict[str, int] = {}
    for i in payload["invoices"]:
        sc[i["synthetic_scenario"]] = sc.get(i["synthetic_scenario"], 0) + 1
    return [f"scenarios: {dict(sorted(sc.items()))}", f"POs: {len(payload['purchase_orders'])}"]


# --------------------------------------------------------------------------- #
# Shared generator utilities                                                  #
# --------------------------------------------------------------------------- #
def iso_utc(dt: datetime) -> str:
    """ISO-8601 UTC with a trailing Z and whole seconds."""
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def dec(value: float | int | str | Decimal, places: str = "0.01") -> Decimal:
    """Exact decimal rounded half-up (monetary and measured values are stored as strings)."""
    return Decimal(str(value)).quantize(Decimal(places), rounding=ROUND_HALF_UP)


def offset_point(rng: random.Random, lat: float, lon: float, max_km: float) -> tuple[float, float]:
    """Uniform random point within max_km of (lat, lon), 6 decimal places (~0.11 m)."""
    r = math.sqrt(rng.random()) * max_km
    theta = rng.uniform(0, 2 * math.pi)
    return (round(lat + (r / 111.32) * math.cos(theta), 6),
            round(lon + (r / (111.32 * math.cos(math.radians(lat)))) * math.sin(theta), 6))


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    """Write JSON via temp file + fsync + rename so readers never see a partial file."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".dataset-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def parse_anchor(value: str | None) -> datetime:
    if not value:
        return datetime.now(timezone.utc).replace(microsecond=0)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).replace(microsecond=0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Generate {DATASET_FILENAME}.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help=f"records to generate (default {DEFAULT_COUNT})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="PRNG seed for reproducible output")
    parser.add_argument("--output", default=DATASET_FILENAME, help="output JSON path")
    parser.add_argument("--anchor", default=None, help="ISO-8601 UTC anchor time (default: now)")
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("--count must be positive")
    anchor = parse_anchor(args.anchor)
    payload = build_payload(args.count, args.seed, anchor)
    write_atomic(args.output, payload)
    print(f"Wrote {payload['metadata']['record_count']} records to {args.output} "
          f"(seed={args.seed}, anchor={iso_utc(anchor)})")
    for line in summarize(payload):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
