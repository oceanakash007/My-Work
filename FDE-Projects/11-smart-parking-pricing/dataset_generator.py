#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``parking_inventory.json`` for the Smart Parking Availability &
Dynamic Pricing service.

Sections
--------
* ``facilities``: 14 garages, surface lots and on-street zones in downtown
  Austin. Each has coordinates, local operating hours, height limit, event
  surcharge windows, and a 24-hour weekday/weekend demand curve (historic
  occupancy ratio by hour).
* ``spots``: 500 individual bays. Each records its facility, level and bay
  label, spot type (STANDARD, COMPACT, EV_CHARGER with kW rating, ACCESSIBLE,
  MOTORCYCLE, OVERSIZE), the occupancy sensor (type, battery, last heartbeat),
  live occupancy state, base hourly rate, maximum stay, permit zone, and
  upcoming reservations with hashed licence plates.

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
import uuid
from datetime import datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "parking_inventory.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 11_2026
SCHEMA_VERSION = "1.0.0"
CITY_CENTER = (30.2672, -97.7431)
TIMEZONE = "America/Chicago"

FACILITY_TEMPLATES = [
    ("Congress Ave Garage", "GARAGE", 2.1, (4.00, 6.00), None, 2.1),
    ("Second Street District Garage", "GARAGE", 2.0, (3.50, 5.50), None, 2.0),
    ("Convention Center Garage", "GARAGE", 2.2, (4.50, 7.00), None, 2.13),
    ("Rainey Street Lot", "SURFACE_LOT", None, (2.50, 4.50), None, None),
    ("Red River Surface Lot", "SURFACE_LOT", None, (2.00, 4.00), None, None),
    ("Capitol Visitors Garage", "GARAGE", 2.0, (2.00, 3.50), None, 2.0),
    ("Warehouse District Garage", "GARAGE", 2.1, (3.50, 5.00), None, 2.1),
    ("6th Street On-Street Zone", "ON_STREET", None, (2.00, 3.50), 120, None),
    ("Lavaca St On-Street Zone", "ON_STREET", None, (1.50, 3.00), 120, None),
    ("Seaholm On-Street Zone", "ON_STREET", None, (1.50, 2.50), 180, None),
    ("East Cesar Chavez Lot", "SURFACE_LOT", None, (1.75, 3.25), None, None),
    ("Medical District Garage", "GARAGE", 2.0, (3.00, 4.50), None, 2.0),
    ("Republic Square Lot", "SURFACE_LOT", None, (2.50, 4.00), None, None),
    ("Moody Center Event Garage", "GARAGE", 2.3, (5.00, 8.00), None, 2.3),
]
SPOT_TYPES = [("STANDARD", 64), ("COMPACT", 12), ("EV_CHARGER", 9), ("ACCESSIBLE", 6), ("MOTORCYCLE", 4), ("OVERSIZE", 5)]


def demand_curve(rng: random.Random, kind: str, weekend: bool) -> list[float]:
    curve = []
    for hour in range(24):
        if kind == "GARAGE" and not weekend:
            base = 0.15 + 0.75 * math.exp(-((hour - 12.5) ** 2) / 18)  # office-day plateau
        elif kind == "ON_STREET":
            base = 0.2 + 0.55 * math.exp(-((hour - 13) ** 2) / 22) + (0.25 if weekend and hour >= 19 else 0)
        else:
            base = 0.12 + 0.5 * math.exp(-((hour - 20) ** 2) / 10) + 0.25 * math.exp(-((hour - 12) ** 2) / 14)
        if weekend:
            base *= rng.uniform(0.75, 1.15)
        curve.append(round(min(0.98, max(0.03, base + rng.uniform(-0.05, 0.05))), 3))
    return curve


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    facilities = []
    for idx, (name, kind, levels_height, (lo, hi), max_stay, height_limit) in enumerate(FACILITY_TEMPLATES, start=1):
        lat, lon = offset_point(rng, CITY_CENTER[0], CITY_CENTER[1], 2.4)
        event_windows = []
        if "Event" in name or "Convention" in name:
            ev_day = (anchor + timedelta(days=rng.randint(0, 2))).date()
            event_windows.append({"name": rng.choice(["Concert", "Basketball game", "Tech conference"]),
                                  "start": iso_utc(datetime.combine(ev_day, time(23, 0), tzinfo=timezone.utc)),
                                  "end": iso_utc(datetime.combine(ev_day + timedelta(days=1), time(5, 0), tzinfo=timezone.utc)),
                                  "surcharge_flat": str(dec(rng.choice([10, 15, 20])))})
        facilities.append({
            "facility_id": f"FAC-{idx:03d}",
            "name": name,
            "facility_type": kind,
            "lat": lat,
            "lon": lon,
            "timezone": TIMEZONE,
            "operating_hours": {"open": "00:00", "close": "23:59"} if kind != "ON_STREET" else {"open": "07:00", "close": "22:00"},
            "levels": rng.randint(3, 9) if kind == "GARAGE" else 1,
            "height_limit_m": height_limit,
            "rate_band": {"min": str(dec(lo)), "max": str(dec(hi))},
            "max_stay_minutes": max_stay,
            "grace_period_minutes": 10 if kind != "ON_STREET" else 5,
            "event_surcharges": event_windows,
            "demand_curve_weekday": demand_curve(rng, kind, False),
            "demand_curve_weekend": demand_curve(rng, kind, True),
        })
    spots = []
    per_fac_counter: dict[str, int] = {}
    type_names = [t for t, _ in SPOT_TYPES]
    type_w = [w for _, w in SPOT_TYPES]
    for i in range(count):
        fac = rng.choice(facilities)
        spot_type = rng.choices(type_names, weights=type_w, k=1)[0]
        if fac["facility_type"] == "ON_STREET" and spot_type in ("OVERSIZE",):
            spot_type = "STANDARD"
        per_fac_counter[fac["facility_id"]] = per_fac_counter.get(fac["facility_id"], 0) + 1
        n = per_fac_counter[fac["facility_id"]]
        level = rng.randint(1, fac["levels"])
        lo, hi = float(fac["rate_band"]["min"]), float(fac["rate_band"]["max"])
        rate = dec(rng.uniform(lo, hi) * (0.6 if spot_type == "MOTORCYCLE" else 1.0) * (1.15 if spot_type == "OVERSIZE" else 1.0))
        hour_ratio = fac["demand_curve_weekday"][anchor.hour]
        roll = rng.random()
        if roll < 0.03:
            state = "OUT_OF_SERVICE"
        elif roll < 0.03 + hour_ratio * 0.9:
            state = "OCCUPIED"
        else:
            state = "FREE"
        occupied_since = iso_utc(anchor - timedelta(minutes=rng.randint(5, 300))) if state == "OCCUPIED" else None
        reservations = []
        if spot_type != "MOTORCYCLE" and rng.random() < 0.35:
            t = anchor + timedelta(minutes=rng.randint(30, 600))
            for _ in range(rng.randint(1, 3)):
                start = t.replace(second=0, minute=(t.minute // 15) * 15)
                end = start + timedelta(minutes=rng.choice([60, 90, 120, 180, 240]))
                reservations.append({"reservation_id": f"RSV-{uuid.UUID(int=rng.getrandbits(128), version=4).hex[:12].upper()}",
                                     "start": iso_utc(start), "end": iso_utc(end),
                                     "plate_hash": hashlib.sha256(f"plate|{rng.randint(0, 10**7)}".encode()).hexdigest()})
                t = end + timedelta(minutes=rng.randint(15, 240))
        heartbeat_age = rng.randint(1, 30) if rng.random() > 0.04 else rng.randint(60, 600)
        spots.append({
            "spot_id": f"{fac['facility_id']}-L{level}-{n:03d}",
            "facility_id": fac["facility_id"],
            "level": level,
            "bay_label": f"{chr(64 + level)}{n:03d}",
            "spot_type": spot_type,
            "ev_charger_kw": rng.choice([7.2, 11.0, 19.2, 50.0, 150.0]) if spot_type == "EV_CHARGER" else None,
            "ev_energy_rate_per_kwh": str(dec(rng.uniform(0.28, 0.55))) if spot_type == "EV_CHARGER" else None,
            "length_m": 6.7 if spot_type == "OVERSIZE" else (4.6 if spot_type == "COMPACT" else (2.5 if spot_type == "MOTORCYCLE" else 5.5)),
            "sensor": {"sensor_id": f"SNS-{rng.randint(100000, 999999)}",
                       "sensor_type": rng.choice(["MAGNETOMETER", "ULTRASONIC", "CAMERA"]),
                       "battery_pct": rng.randint(4, 100),
                       "last_heartbeat": iso_utc(anchor - timedelta(minutes=heartbeat_age))},
            "occupancy_state": state,
            "occupied_since": occupied_since,
            "base_rate_per_hour": str(rate),
            "permit_zone": f"PZ-{rng.choice(['A', 'B', 'C', 'D'])}" if fac["facility_type"] == "ON_STREET" else None,
            "reservations": reservations,
        })
    return {"facilities": facilities, "spots": spots}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    fac_ids = {f["facility_id"] for f in body["facilities"]}
    for s in body["spots"]:
        if s["spot_id"] in ids:
            raise AssertionError(f"duplicate spot {s['spot_id']}")
        ids.add(s["spot_id"])
        if s["facility_id"] not in fac_ids:
            raise AssertionError("unknown facility")
        rs = sorted(s["reservations"], key=lambda r: r["start"])
        for a, b in zip(rs, rs[1:]):
            if b["start"] < a["end"]:
                raise AssertionError(f"{s['spot_id']}: overlapping reservations")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "parking_inventory", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["spots"]), "facility_count": len(body["facilities"]),
                         "seed": seed, "anchor_utc": iso_utc(anchor), "currency": "USD", "timezone": TIMEZONE}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    st: dict[str, int] = {}
    ty: dict[str, int] = {}
    for s in payload["spots"]:
        st[s["occupancy_state"]] = st.get(s["occupancy_state"], 0) + 1
        ty[s["spot_type"]] = ty.get(s["spot_type"], 0) + 1
    return [f"occupancy: {dict(sorted(st.items()))}", f"types: {dict(sorted(ty.items()))}"]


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
