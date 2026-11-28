#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``corporate_lease_inventory.json``: 500 corporate lease contracts for
the Automated Lease Document Parsing & Notification Management Pipeline.

Every record maps:
    unique contract ID, corporate lessee entity, lessor, asset category
    (REAL_ESTATE | HEAVY_INDUSTRIAL_GEAR | IT_FLEET), contract execution date,
    the strict notice/penalty window, dynamic base monthly cost (with an
    escalation schedule), multi-stage alert escalation days (90/60/30 by
    default), and primary point-of-contact email targets.

Also included: the structured output of the (simulated) document-parsing
stage. That is the source file name, SHA-256, extraction engine, per-field
confidence and the extracted clause list, so the API can surface
low-confidence extractions for human review.

Monetary values are decimal strings. All email domains use the reserved
``.example`` TLD (RFC 2606). All companies are fictional.
Deterministic for a given ``--seed`` / ``--anchor-date``. Standard library only.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import random
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "corporate_lease_inventory.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 90_60_30
SCHEMA_VERSION = "3.1.0"
CENT = Decimal("0.01")

LESSEES: list[dict[str, str]] = [
    {"name": "Northbridge Logistics Inc.", "domain": "northbridge-logistics.example", "hq": "Chicago, IL"},
    {"name": "Helios Renewable Power Corp.", "domain": "helios-power.example", "hq": "Austin, TX"},
    {"name": "Meridian Health Systems LLC", "domain": "meridian-health.example", "hq": "Boston, MA"},
    {"name": "Granite Peak Construction Co.", "domain": "granitepeak.example", "hq": "Denver, CO"},
    {"name": "Bluewater Financial Group plc", "domain": "bluewater-fin.example", "hq": "London, UK"},
    {"name": "Vertex Semiconductor Ltd.", "domain": "vertex-semi.example", "hq": "Bengaluru, IN"},
    {"name": "Orchard Retail Holdings", "domain": "orchard-retail.example", "hq": "Seattle, WA"},
    {"name": "Atlas Mining Resources", "domain": "atlas-mining.example", "hq": "Perth, AU"},
    {"name": "Silverline Media Networks", "domain": "silverline-media.example", "hq": "Los Angeles, CA"},
    {"name": "Cobalt Pharmaceuticals AG", "domain": "cobalt-pharma.example", "hq": "Basel, CH"},
    {"name": "Pioneer Agritech Cooperative", "domain": "pioneer-agri.example", "hq": "Des Moines, IA"},
    {"name": "Quantum Analytics Corp.", "domain": "quantum-analytics.example", "hq": "New York, NY"},
]

LESSORS: dict[str, list[str]] = {
    "REAL_ESTATE": ["Crescent Realty Partners LLC", "Harborview Properties REIT", "Summit Office Trust",
                    "Ironclad Industrial Parks LP", "Lakeshore Commercial Holdings"],
    "HEAVY_INDUSTRIAL_GEAR": ["Titan Equipment Finance", "Forgeline Capital Leasing", "Bedrock Machinery Rentals",
                              "Continental Crane & Rigging Leasing"],
    "IT_FLEET": ["Apex IT Leasing", "Cloudway Device-as-a-Service", "Circuit Capital Technology Finance",
                 "Nimbus Infrastructure Leasing"],
}

ASSETS: dict[str, list[tuple[str, tuple[int, int]]]] = {
    # description template, base monthly cost range (USD)
    "REAL_ESTATE": [
        ("Class A office suite, floor {n}, {sqft:,} sq ft", (18_000, 160_000)),
        ("Distribution warehouse, {sqft:,} sq ft, {docks} dock doors", (35_000, 210_000)),
        ("Flex R&D lab space, {sqft:,} sq ft", (22_000, 95_000)),
        ("Retail storefront, {sqft:,} sq ft street-level", (8_000, 60_000)),
        ("Regional data-center cage, {sqft:,} sq ft white space", (40_000, 180_000)),
    ],
    "HEAVY_INDUSTRIAL_GEAR": [
        ("36-ton hydraulic excavator (unit {n})", (6_500, 14_000)),
        ("60-ton rough-terrain crane (unit {n})", (11_000, 26_000)),
        ("Electric forklift fleet, {units} units", (4_000, 18_000)),
        ("Articulated haul truck, 40-ton (unit {n})", (8_000, 17_000)),
        ("Industrial CNC machining center (cell {n})", (5_500, 15_500)),
        ("Mobile diesel generator set 1 MW (unit {n})", (7_000, 16_000)),
    ],
    "IT_FLEET": [
        ("Enterprise laptop fleet, {units} units", (9_000, 70_000)),
        ("Core network switching refresh, {units} switches", (6_000, 32_000)),
        ("Hyperconverged compute cluster, {units} nodes", (12_000, 48_000)),
        ("Managed print fleet, {units} devices", (2_500, 12_000)),
        ("Mobile device fleet (smartphones), {units} units", (5_000, 36_000)),
    ],
}

CATEGORY_TERMS: dict[str, dict[str, Any]] = {
    "REAL_ESTATE": {"term": [36, 60, 84, 120], "notice": [90, 120, 180, 270], "renewal_term": [36, 60],
                    "escalation": ["FIXED_PCT", "FIXED_PCT", "CPI_CAPPED"], "pct": (2.0, 4.0),
                    "deposit_months": [2, 3, 6], "holdover": ["1.50", "1.75", "2.00"]},
    "HEAVY_INDUSTRIAL_GEAR": {"term": [12, 24, 36, 48, 60], "notice": [30, 60, 90], "renewal_term": [6, 12],
                              "escalation": ["NONE", "FIXED_PCT"], "pct": (1.5, 3.5),
                              "deposit_months": [1, 2], "holdover": ["1.25", "1.50"]},
    "IT_FLEET": {"term": [24, 36, 48], "notice": [30, 60, 90, 120], "renewal_term": [12],
                 "escalation": ["NONE"], "pct": (0.0, 0.0), "deposit_months": [0, 1], "holdover": ["1.00", "1.25"]},
}

CATEGORY_WEIGHTS = {"REAL_ESTATE": 40, "HEAVY_INDUSTRIAL_GEAR": 30, "IT_FLEET": 30}
CITIES = ["Chicago, IL", "Austin, TX", "Boston, MA", "Denver, CO", "London, UK", "Bengaluru, IN", "Seattle, WA",
          "Perth, AU", "Los Angeles, CA", "Basel, CH", "Des Moines, IA", "New York, NY", "Atlanta, GA",
          "Toronto, ON", "Singapore, SG", "Frankfurt, DE"]
BUSINESS_UNITS = ["Corporate Real Estate", "Operations", "Field Services", "IT Infrastructure", "Manufacturing",
                  "Supply Chain", "R&D", "Sales & Marketing"]
POC_ROLES = ["facilities.lead", "lease.admin", "procurement.manager", "it.asset.manager", "ops.director",
             "real.estate.manager", "fleet.coordinator"]
CLAUSES = ["TERM", "RENT", "ESCALATION", "RENEWAL_OPTION", "AUTO_RENEWAL", "NOTICE", "EARLY_TERMINATION",
           "HOLDOVER", "SECURITY_DEPOSIT", "MAINTENANCE", "INSURANCE", "ASSIGNMENT", "GOVERNING_LAW"]


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def money(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def lei_like(rng: random.Random) -> str:
    """20-char ISO 17442-shaped identifier (synthetic; check digits computed per ISO 7064 mod 97-10)."""
    body = "".join(rng.choice("0123456789ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(18))
    numeric = "".join(str(int(ch, 36)) for ch in body + "00")
    check = 98 - (int(numeric) % 97)
    return f"{body}{check:02d}"


def generate(count: int, seed: int, anchor: date) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    cats = list(CATEGORY_WEIGHTS)
    weights = [CATEGORY_WEIGHTS[c] for c in cats]
    lessee_lei = {l["name"]: lei_like(rng) for l in LESSEES}
    records: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for i in range(count):
        cat = rng.choices(cats, weights=weights, k=1)[0]
        terms = CATEGORY_TERMS[cat]
        lessee = rng.choice(LESSEES)
        lessor = rng.choice(LESSORS[cat])
        template, (lo, hi) = rng.choice(ASSETS[cat])
        description = template.format(n=rng.randint(2, 40), sqft=rng.randint(4, 90) * 500,
                                      docks=rng.randint(6, 48), units=rng.choice([12, 25, 40, 80, 150, 300, 450]))
        term_months = rng.choice(terms["term"])
        notice_days = rng.choice(terms["notice"])

        # Spread expirations from 75 days in the past to ~3 years ahead, weighted to the near term
        # so every risk tier is populated on the dashboard.
        bucket = rng.random()
        if bucket < 0.06:
            exp_offset = rng.randint(-75, -1)
        elif bucket < 0.40:
            exp_offset = rng.randint(notice_days - 20, notice_days + 120)
        else:
            exp_offset = rng.randint(notice_days + 121, 1100)
        expiration = anchor + timedelta(days=exp_offset)
        commencement = add_months(expiration + timedelta(days=1), -term_months)
        execution = commencement - timedelta(days=rng.randint(14, 120))

        escalation_type = rng.choice(terms["escalation"])
        pct = Decimal(str(round(rng.uniform(*terms["pct"]), 2))) if escalation_type != "NONE" else Decimal("0.00")
        cap = Decimal(str(round(rng.uniform(3.0, 5.0), 2))) if escalation_type == "CPI_CAPPED" else None
        base = money(Decimal(rng.randint(lo, hi)) + Decimal(rng.randint(0, 99)) / 100)
        auto_renew = rng.random() < (0.72 if cat != "IT_FLEET" else 0.85)
        renewal_term = rng.choice(terms["renewal_term"])
        max_renewals = rng.choice([1, 2, 3]) if auto_renew else 0
        renewals_exercised = rng.randint(0, max_renewals - 1) if max_renewals > 1 else 0
        stages = [90, 60, 30] if rng.random() < 0.8 else rng.choice([[120, 90, 60, 30], [180, 90, 30],
                                                                    [90, 60, 30, 14, 7]])

        days_to_deadline = (expiration - timedelta(days=notice_days) - anchor).days
        if exp_offset < 0:
            status = rng.choice(["EXPIRED", "HOLDOVER", "ACTIVE"])
        elif days_to_deadline < 0:
            status = rng.choice(["ACTIVE", "ACTIVE", "NOTICE_SENT", "IN_RENEWAL_NEGOTIATION"])
        elif days_to_deadline <= 90:
            status = rng.choice(["ACTIVE", "ACTIVE", "ACTIVE", "IN_RENEWAL_NEGOTIATION", "NOTICE_SENT"])
        else:
            status = "ACTIVE" if rng.random() < 0.97 else "TERMINATED"
        notice_sent = None
        if status == "NOTICE_SENT":
            notice_sent = (anchor - timedelta(days=rng.randint(1, 40))).isoformat()

        domain = lessee["domain"]
        primary_role = rng.choice(POC_ROLES)
        contract_id = f"LSE-{cat[:2]}-{commencement.year}-{i + 1:05d}"
        if contract_id in used_ids:
            raise RuntimeError("contract id collision")
        used_ids.add(contract_id)
        source_file = f"{contract_id.lower()}_{lessor.split()[0].lower()}_executed.pdf"
        confidence = round(rng.uniform(0.71, 0.995), 3)
        low_conf_fields = [f for f in ("notice_period_days", "renewal_term_months", "annual_escalation_pct",
                                       "holdover_rate_multiplier") if rng.random() < (0.25 if confidence < 0.85 else 0.04)]
        pages = rng.randint(14, 160)

        records.append({
            "contract_id": contract_id,
            "lessee": {
                "entity_name": lessee["name"],
                "legal_entity_identifier": lessee_lei[lessee["name"]],
                "business_unit": rng.choice(BUSINESS_UNITS),
                "cost_center": f"CC-{rng.randint(1000, 9999)}",
                "headquarters": lessee["hq"],
            },
            "lessor": {
                "entity_name": lessor,
                "vendor_id": f"VEND-{hashlib.sha1(lessor.encode()).hexdigest()[:8].upper()}",
            },
            "asset": {
                "category": cat,
                "description": description,
                "location": rng.choice(CITIES),
                "asset_tag": f"AT-{rng.randint(100000, 999999)}",
            },
            "dates": {
                "contract_execution_date": execution.isoformat(),
                "commencement_date": commencement.isoformat(),
                "term_months": term_months,
                "expiration_date": expiration.isoformat(),
            },
            "renewal": {
                "auto_renew": auto_renew,
                "renewal_term_months": renewal_term,
                "max_renewals": max_renewals,
                "renewals_exercised": renewals_exercised,
            },
            "notice_window": {
                "notice_period_days": notice_days,
                "notice_method": rng.choice(["CERTIFIED_MAIL", "COURIER", "EMAIL_WITH_RECEIPT"]),
                "business_day_adjustment": "PRECEDING",
                "notice_sent_date": notice_sent,
            },
            "penalties": {
                "missed_notice_penalty_months": rng.choice([0, 1, 2, 3]) if not auto_renew else 0,
                "early_termination_fee_pct": str(Decimal(rng.choice([0, 10, 15, 25, 35, 50])).quantize(CENT)),
                "holdover_rate_multiplier": rng.choice(terms["holdover"]),
            },
            "financials": {
                "currency": "USD",
                "base_monthly_cost": str(base),
                "escalation_type": escalation_type,
                "annual_escalation_pct": str(pct),
                "escalation_cap_pct": str(cap) if cap is not None else None,
                "security_deposit": str(money(base * rng.choice(terms["deposit_months"]))),
            },
            "alert_escalation_days": stages,
            "contacts": {
                "primary_poc_email": f"{primary_role}@{domain}",
                "secondary_poc_email": f"{rng.choice([r for r in POC_ROLES if r != primary_role])}@{domain}",
                "legal_counsel_email": f"legal.contracts@{domain}",
                "finance_approver_email": f"finance.approvals@{domain}",
            },
            "status": status,
            "document": {
                "source_file": source_file,
                "sha256": hashlib.sha256(f"{seed}|{contract_id}|{source_file}".encode()).hexdigest(),
                "page_count": pages,
                "extraction_engine": rng.choice(["lease-parse-ocr 4.2.1", "lease-parse-ocr 4.3.0",
                                                 "lease-parse-llm 1.8.0"]),
                "overall_confidence": confidence,
                "low_confidence_fields": low_conf_fields,
                "clauses_extracted": sorted(rng.sample(CLAUSES, rng.randint(8, len(CLAUSES)))),
                "parsed_at": iso_utc(datetime.combine(execution + timedelta(days=rng.randint(1, 20)),
                                                      datetime.min.time(), tzinfo=timezone.utc)
                                     + timedelta(hours=rng.randint(0, 23), minutes=rng.randint(0, 59))),
                "human_verified": confidence >= 0.9 and not low_conf_fields,
            },
        })
    return records


def validate(records: list[dict[str, Any]]) -> None:
    ids: set[str] = set()
    for r in records:
        if r["contract_id"] in ids:
            raise AssertionError(f"duplicate contract {r['contract_id']}")
        ids.add(r["contract_id"])
        d = r["dates"]
        if not (d["contract_execution_date"] <= d["commencement_date"] < d["expiration_date"]):
            raise AssertionError(f"{r['contract_id']}: date order invalid")
        if Decimal(r["financials"]["base_monthly_cost"]) <= 0:
            raise AssertionError(f"{r['contract_id']}: non-positive cost")
        stages = r["alert_escalation_days"]
        if stages != sorted(stages, reverse=True) or len(set(stages)) != len(stages):
            raise AssertionError(f"{r['contract_id']}: escalation days must be strictly descending")
        for k, v in r["contacts"].items():
            if "@" not in v or not v.endswith(".example"):
                raise AssertionError(f"{r['contract_id']}: bad email {k}")


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".lease-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def build_payload(count: int, seed: int, anchor: date) -> dict[str, Any]:
    records = generate(count, seed, anchor)
    validate(records)
    return {
        "metadata": {
            "dataset": "corporate_lease_inventory",
            "schema_version": SCHEMA_VERSION,
            "record_count": len(records),
            "seed": seed,
            "anchor_date": anchor.isoformat(),
            "currency": "USD",
            "notice": "Fictional companies; .example domains (RFC 2606).",
        },
        "leases": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the corporate lease inventory dataset.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=DATASET_FILENAME)
    parser.add_argument("--anchor-date", default=None, help="ISO date (default: today UTC)")
    args = parser.parse_args(argv)
    anchor = date.fromisoformat(args.anchor_date) if args.anchor_date else datetime.now(timezone.utc).date()
    payload = build_payload(args.count, args.seed, anchor)
    write_atomic(args.output, payload)
    by_cat: dict[str, int] = {}
    for r in payload["leases"]:
        by_cat[r["asset"]["category"]] = by_cat.get(r["asset"]["category"], 0) + 1
    print(f"Wrote {len(payload['leases'])} leases to {args.output} (anchor {anchor.isoformat()})")
    for k, v in sorted(by_cat.items()):
        print(f"  {k:<24} {v:>4}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
