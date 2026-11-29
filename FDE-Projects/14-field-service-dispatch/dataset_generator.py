#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``field_service_tickets.json`` for the Field Service Technician
Dispatch & SLA service.

Sections
--------
* ``technicians``: 60 field engineers around Greater Chicago. Each has a home
  base, last GPS position, skill levels (1-3), certifications with expiry
  dates, today's shift window, van stock of parts, already-planned jobs,
  maximum jobs per day, overtime eligibility, hourly cost and customer rating.
* ``parts_catalog``: field-replaceable parts with warehouse stock.
* ``tickets``: 500 service tickets. Each has the customer tier, site
  coordinates, asset type and model, problem code, priority P1-P4, required
  skills and certifications, estimated duration, parts required, customer
  access window, SLA response/resolution deadlines (from the tier x priority
  matrix), status and assignment.

Deterministic for a given seed and anchor. Standard library only.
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
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "field_service_tickets.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 14_2026
SCHEMA_VERSION = "1.0.0"
CENTER = (41.8781, -87.6298)

SLA_RESPONSE_MIN = {  # priority -> tier -> minutes to arrive on site
    "P1": {"PLATINUM": 120, "GOLD": 240, "STANDARD": 240},
    "P2": {"PLATINUM": 240, "GOLD": 480, "STANDARD": 480},
    "P3": {"PLATINUM": 1440, "GOLD": 1440, "STANDARD": 2880},
    "P4": {"PLATINUM": 2880, "GOLD": 4320, "STANDARD": 4320},
}
ASSETS = {
    "HVAC": {"models": ["RTU-50 Rooftop Unit", "Chiller CX-300", "Split System SS-24"], "skills": ["HVAC", "ELECTRICAL"],
             "certs": ["EPA_608"], "problems": ["NO_COOLING", "COMPRESSOR_FAULT", "REFRIGERANT_LEAK", "PM_VISIT"],
             "parts": ["P-CAP-45", "P-CONT-30A", "P-FLT-MERV13", "P-REF-R410A"], "duration": (60, 240)},
    "ELEVATOR": {"models": ["Traction T-900", "Hydraulic H-200"], "skills": ["ELEVATOR", "ELECTRICAL"],
                 "certs": ["QEI"], "problems": ["ENTRAPMENT", "DOOR_FAULT", "LEVELING_ERROR", "ANNUAL_INSPECTION"],
                 "parts": ["P-DOOR-OP", "P-RELAY-24V"], "duration": (60, 300)},
    "POS_TERMINAL": {"models": ["CheckoutPro 5", "Kiosk K2"], "skills": ["IT_HARDWARE"], "certs": [],
                     "problems": ["SCREEN_DEAD", "PRINTER_JAM", "CARD_READER_FAIL", "INSTALL"],
                     "parts": ["P-PRN-THERM", "P-PINPAD", "P-PSU-12V"], "duration": (30, 120)},
    "FIBER": {"models": ["ONT-G2", "Splice Enclosure SE-48"], "skills": ["FIBER", "NETWORK"], "certs": ["FOA_CFOT"],
              "problems": ["LOS_ALARM", "HIGH_ATTENUATION", "NEW_DROP_INSTALL"], "parts": ["P-ONT-G2", "P-PATCH-SC"],
              "duration": (45, 180)},
    "GENERATOR": {"models": ["Standby 150kW", "Standby 500kW"], "skills": ["GENERATOR", "ELECTRICAL"],
                  "certs": ["NFPA_70E"], "problems": ["FAILS_TO_START", "TRANSFER_SWITCH_FAULT", "LOAD_BANK_TEST"],
                  "parts": ["P-BATT-12V", "P-ATS-CTRL", "P-FUEL-FLT"], "duration": (90, 360)},
}
PARTS = {"P-CAP-45": ("Run capacitor 45uF", 18.0), "P-CONT-30A": ("Contactor 30A", 42.0),
         "P-FLT-MERV13": ("Filter MERV13", 14.0), "P-REF-R410A": ("R-410A refrigerant 25lb", 260.0),
         "P-DOOR-OP": ("Door operator board", 940.0), "P-RELAY-24V": ("Control relay 24V", 38.0),
         "P-PRN-THERM": ("Thermal printer module", 120.0), "P-PINPAD": ("PIN pad", 210.0),
         "P-PSU-12V": ("12V power supply", 45.0), "P-ONT-G2": ("GPON ONT", 180.0), "P-PATCH-SC": ("SC patch cord", 9.0),
         "P-BATT-12V": ("Starting battery 12V", 165.0), "P-ATS-CTRL": ("ATS controller", 1250.0),
         "P-FUEL-FLT": ("Fuel filter", 32.0)}
CITIES = ["Chicago", "Evanston", "Oak Park", "Naperville", "Schaumburg", "Joliet", "Aurora", "Skokie", "Cicero", "Gary"]


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    all_skills = sorted({s for a in ASSETS.values() for s in a["skills"]})
    all_certs = sorted({c for a in ASSETS.values() for c in a["certs"]})
    techs = []
    for i in range(60):
        base = offset_point(rng, CENTER[0], CENTER[1], 45)
        here = offset_point(rng, base[0], base[1], 15)
        primary = rng.choice(list(ASSETS))
        skills = {s: rng.randint(2, 3) for s in ASSETS[primary]["skills"]}
        for s in rng.sample(all_skills, rng.randint(1, 3)):
            skills.setdefault(s, rng.randint(1, 2))
        certs = []
        for c in set(ASSETS[primary]["certs"]) | set(rng.sample(all_certs, rng.randint(0, 2))):
            expiry = anchor.date() + timedelta(days=rng.randint(-40, 700))
            certs.append({"code": c, "expires_on": expiry.isoformat()})
        on_shift = rng.random() > 0.15
        shift_start = anchor - timedelta(hours=rng.uniform(0.5, 5)) if on_shift else anchor + timedelta(hours=rng.uniform(10, 16))
        shift_end = shift_start + timedelta(hours=rng.choice([8, 9, 10]))
        stock_parts = set(ASSETS[primary]["parts"]) | set(rng.sample(list(PARTS), 3))
        techs.append({
            "tech_id": f"TECH-{i + 1:03d}",
            "display_name": f"Engineer {i + 1:03d}",
            "home_base": {"lat": base[0], "lon": base[1]},
            "last_location": {"lat": here[0], "lon": here[1], "at": iso_utc(anchor - timedelta(minutes=rng.randint(1, 40)))},
            "skills": skills,
            "certifications": sorted(certs, key=lambda c: c["code"]),
            "shift": {"start": iso_utc(shift_start), "end": iso_utc(shift_end)},
            "van_stock": {p: rng.randint(0, 4) for p in sorted(stock_parts)},
            "planned_jobs": [],
            "max_jobs_per_day": rng.choice([4, 5, 6]),
            "overtime_allowed": rng.random() < 0.5,
            "hourly_cost": str(dec(rng.uniform(48, 96))),
            "rating": round(rng.uniform(3.8, 5.0), 2),
            "status": "ON_SHIFT" if on_shift else "OFF_SHIFT",
        })
    tickets = []
    for n in range(count):
        asset_type = rng.choice(list(ASSETS))
        spec = ASSETS[asset_type]
        tier = rng.choices(["PLATINUM", "GOLD", "STANDARD"], weights=[15, 35, 50], k=1)[0]
        problem = rng.choice(spec["problems"])
        priority = "P1" if problem in ("ENTRAPMENT", "FAILS_TO_START", "LOS_ALARM") else rng.choices(
            ["P1", "P2", "P3", "P4"], weights=[8, 27, 45, 20], k=1)[0]
        if problem in ("PM_VISIT", "ANNUAL_INSPECTION", "LOAD_BANK_TEST", "INSTALL", "NEW_DROP_INSTALL"):
            priority = "P4"
        backlog_minutes = {"P1": 300, "P2": 600, "P3": 2160, "P4": 4320}[priority]
        created = anchor - timedelta(minutes=rng.randint(5, backlog_minutes))
        response_min = SLA_RESPONSE_MIN[priority][tier]
        duration = rng.randint(*spec["duration"])
        site = offset_point(rng, CENTER[0], CENTER[1], 50)
        # Customer availability: a window today/tomorrow (planned work) or immediate 24 h access (P1).
        access_start = max(created, anchor + timedelta(minutes=rng.randint(-60, 20 * 60)))
        access_start = access_start.replace(minute=(access_start.minute // 30) * 30, second=0, microsecond=0)
        access_end = access_start + timedelta(hours=rng.choice([4, 6, 8, 10, 24]))
        if priority == "P1":
            access_start, access_end = created, created + timedelta(hours=24)
        parts = [{"part_no": p, "quantity": 1} for p in rng.sample(spec["parts"], rng.randint(0, min(2, len(spec["parts"]))))]
        status = rng.choices(["NEW", "ASSIGNED", "COMPLETED", "CANCELLED"], weights=[62, 18, 16, 4], k=1)[0]
        tickets.append({
            "ticket_id": f"TCK-{n + 1:06d}",
            "customer": {"customer_id": f"CUST-{rng.randint(1000, 9999)}", "tier": tier, "site_name": f"{rng.choice(CITIES)} site {rng.randint(1, 80)}",
                         "lat": site[0], "lon": site[1], "contact_phone_hash": hashlib.sha256(f"ph{n}".encode()).hexdigest()},
            "asset": {"asset_type": asset_type, "model": rng.choice(spec["models"]), "serial": f"SN{rng.randint(10**7, 10**8 - 1)}"},
            "problem_code": problem,
            "priority": priority,
            "required_skills": {s: (2 if priority in ("P1", "P2") or i == 0 else 1) for i, s in enumerate(spec["skills"])},
            "required_certifications": spec["certs"],
            "estimated_duration_minutes": duration,
            "parts_required": parts,
            "created_at": iso_utc(created),
            "access_window": {"start": iso_utc(access_start), "end": iso_utc(access_end)},
            "sla": {"response_due_at": iso_utc(created + timedelta(minutes=response_min)),
                    "resolution_due_at": iso_utc(created + timedelta(minutes=response_min + duration + 240))},
            "status": status,
            "assigned_tech_id": None,
            "planned_start": None,
        })
    # Pre-assign some ASSIGNED tickets into technicians' queues (non-overlapping, inside shift).
    on_shift = [t for t in techs if t["status"] == "ON_SHIFT"]
    for tk in tickets:
        if tk["status"] != "ASSIGNED":
            continue
        tech = rng.choice(on_shift)
        cursor = datetime.fromisoformat(tech["shift"]["start"].replace("Z", "+00:00"))
        for job in tech["planned_jobs"]:
            cursor = max(cursor, datetime.fromisoformat(job["end"].replace("Z", "+00:00")))
        start = max(cursor, anchor) + timedelta(minutes=rng.randint(20, 50))
        end = start + timedelta(minutes=tk["estimated_duration_minutes"])
        if end > datetime.fromisoformat(tech["shift"]["end"].replace("Z", "+00:00")) or len(tech["planned_jobs"]) >= tech["max_jobs_per_day"] - 1:
            tk["status"] = "NEW"
            continue
        tech["planned_jobs"].append({"ticket_id": tk["ticket_id"], "start": iso_utc(start), "end": iso_utc(end),
                                     "lat": tk["customer"]["lat"], "lon": tk["customer"]["lon"]})
        tk["assigned_tech_id"] = tech["tech_id"]
        tk["planned_start"] = iso_utc(start)
    parts_catalog = [{"part_no": k, "description": v[0], "unit_cost": str(dec(v[1])), "warehouse_stock": rng.randint(0, 40)}
                     for k, v in PARTS.items()]
    return {"technicians": techs, "parts_catalog": parts_catalog, "tickets": tickets}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    techs = {t["tech_id"] for t in body["technicians"]}
    for t in body["tickets"]:
        if t["ticket_id"] in ids:
            raise AssertionError("duplicate ticket id")
        ids.add(t["ticket_id"])
        if t["assigned_tech_id"] and t["assigned_tech_id"] not in techs:
            raise AssertionError("unknown technician")
        if t["access_window"]["end"] <= t["access_window"]["start"]:
            raise AssertionError(f"{t['ticket_id']}: empty access window")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "field_service_tickets", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["tickets"]), "technician_count": len(body["technicians"]),
                         "seed": seed, "anchor_utc": iso_utc(anchor), "sla_response_minutes": SLA_RESPONSE_MIN}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    st: dict[str, int] = {}
    pr: dict[str, int] = {}
    for t in payload["tickets"]:
        st[t["status"]] = st.get(t["status"], 0) + 1
        pr[t["priority"]] = pr.get(t["priority"], 0) + 1
    return [f"status: {dict(sorted(st.items()))}", f"priority: {dict(sorted(pr.items()))}"]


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
