#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``cold_chain_shipments.json`` for the Pharma Cold-Chain Excursion
Monitoring (MKT) service.

Sections
--------
* ``products``: 9 temperature-sensitive product classes (refrigerated 2-8 C
  vaccines and biologics, insulin, frozen and ultra-cold mRNA vaccines,
  controlled room temperature (CRT) solids and ophthalmics). Each has a
  storage range, freeze sensitivity, an excursion allowance window and a
  stability budget in minutes, an MKT limit, and an activation energy
  (Delta H) for MKT. The budgets are illustrative and are not taken from any
  real product label.
* ``lots``: 60 lots with expiry and the stability budget still available
  after earlier excursions.
* ``packaging``: qualified passive shippers (48-120 h) and an active
  container, with their qualified durations.
* ``lanes``: 8 shipping lanes with ordered legs (pack-out, truck, airport
  handling, flight, hub tarmac, customs, last mile) and typical durations.
* ``shipments``: 500 shipments with lot, lane, carrier, packaging, pack and
  delivery times, actual leg timeline, and a compact data-logger record
  (start time, 10-minute interval, values with null for missing samples).

Seeded scenarios (``synthetic_scenario``) give ground truth: CLEAN,
MINOR_EXCURSION, MAJOR_EXCURSION, FREEZE, HEAT_SPIKE, PACKAGING_EXPIRED,
LOGGER_GAP, LOGGER_FAULT and LATE_START.

Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "cold_chain_shipments.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 23_2026
SCHEMA_VERSION = "1.0.0"
INTERVAL_MIN = 10

PRODUCTS = [
    # code, name, category, low, high, freeze_sensitive, allow_low, allow_high, budget_min, mkt_limit, dH kJ/mol,
    # label storage text
    ("VAX-FLU", "Influenza vaccine, inactivated (prefilled syringe)", "REFRIGERATED", 2.0, 8.0, True, 0.0, 25.0, 4320, 8.0, 83.144, "2-8 C, do not freeze"),
    ("VAX-HPV", "Recombinant HPV vaccine (aluminium adjuvant)", "REFRIGERATED", 2.0, 8.0, True, 0.0, 25.0, 4320, 8.0, 83.144, "2-8 C, do not freeze"),
    ("INS-GLA", "Insulin glargine pen", "REFRIGERATED", 2.0, 8.0, True, 0.0, 30.0, 40320, 8.0, 83.144, "2-8 C, do not freeze"),
    ("MAB-IGG", "Monoclonal antibody IgG1 vial", "REFRIGERATED", 2.0, 8.0, True, 0.0, 25.0, 1440, 8.0, 100.0, "2-8 C, protect from light, do not freeze"),
    ("EPO-PFS", "Epoetin prefilled syringe", "REFRIGERATED", 2.0, 8.0, True, 0.0, 25.0, 2880, 8.0, 83.144, "2-8 C, do not freeze"),
    ("MRNA-FZ", "mRNA vaccine, frozen", "FROZEN", -25.0, -15.0, False, -40.0, -5.0, 120, -15.0, 83.144, "-25 to -15 C"),
    ("MRNA-UC", "mRNA vaccine, ultra-cold", "ULTRA_COLD", -90.0, -60.0, False, -95.0, -25.0, 60, -60.0, 83.144, "-90 to -60 C"),
    ("TAB-CRT", "Film-coated tablets (bottles)", "CRT", 15.0, 30.0, False, 0.0, 40.0, 1440, 25.0, 83.144, "20-25 C; excursions 15-30 C permitted (USP CRT)"),
    ("OPH-CRT", "Ophthalmic emulsion", "CRT", 15.0, 30.0, True, 1.0, 40.0, 1440, 25.0, 83.144, "20-25 C; do not freeze"),
]
PACKAGING = [("PSV-48", "Passive EPS shipper, 2-8 C, 48 h", "PASSIVE", 48, "REFRIGERATED"),
             ("PSV-96", "Passive VIP shipper, 2-8 C, 96 h", "PASSIVE", 96, "REFRIGERATED"),
             ("PSV-120", "Passive VIP shipper, 2-8 C, 120 h", "PASSIVE", 120, "REFRIGERATED"),
             ("DRY-ICE-72", "Dry-ice shipper, 72 h", "PASSIVE", 72, "FROZEN"),
             ("DRY-ICE-120", "Dry-ice ultra-cold shipper, 120 h", "PASSIVE", 120, "ULTRA_COLD"),
             ("CRT-INS-72", "Insulated CRT shipper, 72 h", "PASSIVE", 72, "CRT"),
             ("ACTIVE-RKN", "Active container (compressor), 168 h", "ACTIVE", 168, "ANY")]
LANES = [
    ("LANE-IND-FRA", "Indianapolis, US -> Frankfurt, DE", [("PACK_OUT", 1.0), ("TRUCK_TO_AIRPORT", 2.0), ("AIRPORT_HANDLING", 5.0), ("FLIGHT", 9.0), ("TARMAC_HUB", 1.5), ("CUSTOMS", 6.0), ("LAST_MILE", 4.0)]),
    ("LANE-MEM-PHX", "Memphis hub -> Phoenix, US", [("PACK_OUT", 1.0), ("AIRPORT_HANDLING", 3.0), ("FLIGHT", 3.0), ("TARMAC_HUB", 1.0), ("LAST_MILE", 5.0)]),
    ("LANE-BOS-ORD", "Boston -> Chicago, US (winter-exposed)", [("PACK_OUT", 1.0), ("TRUCK_TO_AIRPORT", 1.0), ("AIRPORT_HANDLING", 4.0), ("FLIGHT", 2.5), ("TARMAC_HUB", 1.5), ("LAST_MILE", 4.0)]),
    ("LANE-BRU-JNB", "Brussels, BE -> Johannesburg, ZA", [("PACK_OUT", 1.0), ("TRUCK_TO_AIRPORT", 1.5), ("AIRPORT_HANDLING", 6.0), ("FLIGHT", 11.0), ("TARMAC_HUB", 2.0), ("CUSTOMS", 18.0), ("LAST_MILE", 8.0)]),
    ("LANE-SIN-SYD", "Singapore -> Sydney, AU", [("PACK_OUT", 1.0), ("AIRPORT_HANDLING", 4.0), ("FLIGHT", 8.0), ("TARMAC_HUB", 1.0), ("CUSTOMS", 8.0), ("LAST_MILE", 5.0)]),
    ("LANE-DC-CLINIC", "Regional DC -> clinics (ground, same day)", [("PACK_OUT", 0.5), ("LAST_MILE", 7.0)]),
    ("LANE-RTP-MEX", "Raleigh, US -> Mexico City, MX", [("PACK_OUT", 1.0), ("TRUCK_TO_AIRPORT", 1.0), ("AIRPORT_HANDLING", 5.0), ("FLIGHT", 4.5), ("TARMAC_HUB", 1.5), ("CUSTOMS", 24.0), ("LAST_MILE", 6.0)]),
    ("LANE-DUB-LHR", "Dublin, IE -> London, UK (road and ferry)", [("PACK_OUT", 1.0), ("TRUCK_TO_PORT", 3.0), ("FERRY", 4.0), ("TRUCK_TO_DC", 6.0), ("LAST_MILE", 4.0)]),
]
CARRIERS = ["Carrier Alpha Pharma", "Carrier Beta Express", "Carrier Gamma Logistics", "Carrier Delta Cold"]
SCENARIOS = ["CLEAN", "MINOR_EXCURSION", "MAJOR_EXCURSION", "FREEZE", "HEAT_SPIKE", "PACKAGING_EXPIRED", "LOGGER_GAP",
             "LOGGER_FAULT", "LATE_START"]
SCENARIO_WEIGHTS = [52, 14, 6, 5, 4, 5, 5, 4, 5]


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    products = [{"product_code": p[0], "name": p[1], "category": p[2], "range_low_c": p[3], "range_high_c": p[4],
                 "freeze_sensitive": p[5], "freeze_threshold_c": 0.0, "allowance_low_c": p[6], "allowance_high_c": p[7],
                 "stability_budget_minutes": p[8], "mkt_limit_c": p[9], "activation_energy_kj_mol": p[10],
                 "label_storage": p[11], "reject_on_budget_exceeded": p[2] in ("FROZEN", "ULTRA_COLD")} for p in PRODUCTS]
    by_code = {p["product_code"]: p for p in products}
    lots = []
    for i in range(60):
        prod = products[i % len(products)]
        used = rng.choice([0.0, 0.0, 0.1, 0.25, 0.5, 0.8]) * prod["stability_budget_minutes"]
        lots.append({"lot_id": f"LOT-{prod['product_code']}-{2600 + i}", "product_code": prod["product_code"],
                     "expiry_date": (anchor.date() + timedelta(days=rng.randint(60, 720))).isoformat(),
                     "stability_budget_remaining_minutes": int(prod["stability_budget_minutes"] - used)})
    packaging = [{"packaging_id": p[0], "description": p[1], "type": p[2], "qualified_hours": p[3], "for_category": p[4]}
                 for p in PACKAGING]
    lanes = [{"lane_id": l[0], "description": l[1], "legs": [{"leg": g, "typical_hours": h} for g, h in l[2]]} for l in LANES]
    shipments = []
    for i in range(count):
        lot = rng.choice(lots)
        prod = by_code[lot["product_code"]]
        cat = prod["category"]
        lane = rng.choice(LANES)
        scenario = rng.choices(SCENARIOS, weights=SCENARIO_WEIGHTS, k=1)[0]
        if scenario == "FREEZE" and not prod["freeze_sensitive"] and cat != "CRT":
            scenario = "MINOR_EXCURSION"
        if scenario == "MINOR_EXCURSION" and lot["stability_budget_remaining_minutes"] < 150:
            scenario = "CLEAN"  # a 10-minute logger cannot show an excursion small enough for this lot's budget
        fits = [p for p in PACKAGING if p[4] in (cat, "ANY")]
        pack = rng.choice(fits)
        pack_time = anchor - timedelta(days=rng.uniform(3, 60))
        pack_time = pack_time.replace(second=0, microsecond=0, minute=(pack_time.minute // 10) * 10)
        legs = []
        t = pack_time
        for leg, hours in lane[2]:
            dur = hours * rng.uniform(0.7, 1.5)
            if scenario == "PACKAGING_EXPIRED" and leg in ("CUSTOMS", "LAST_MILE", "TRUCK_TO_DC"):
                dur += pack[3] * 0.5
            legs.append({"leg": leg, "start_utc": iso_utc(t), "end_utc": iso_utc(t + timedelta(hours=dur))})
            t += timedelta(hours=dur)
        delivery = t
        transit_h = (delivery - pack_time).total_seconds() / 3600
        if scenario == "PACKAGING_EXPIRED" and transit_h <= pack[3]:
            extra = pack[3] - transit_h + rng.uniform(8, 20)
            legs[-1]["end_utc"] = iso_utc(delivery + timedelta(hours=extra))
            delivery += timedelta(hours=extra)
            transit_h = (delivery - pack_time).total_seconds() / 3600
        n = int((delivery - pack_time).total_seconds() // 60 // INTERVAL_MIN) + 1
        low, high = prod["range_low_c"], prod["range_high_c"]
        mid = (low + high) / 2 if cat != "CRT" else rng.uniform(20.5, 23.5)
        base = [mid + 0.8 * math.sin(k / 37) + rng.gauss(0, 0.15) for k in range(n)]
        if cat == "ULTRA_COLD":
            base = [-78 + 0.02 * k / 6 + rng.gauss(0, 0.3) for k in range(n)]  # dry ice slowly sublimating

        def leg_window(*names: str) -> tuple[int, int]:
            cands = [g for g in legs if g["leg"] in names] or legs
            g = rng.choice(cands)
            a = int((datetime.fromisoformat(g["start_utc"].replace("Z", "+00:00")) - pack_time).total_seconds() // 600)
            b = int((datetime.fromisoformat(g["end_utc"].replace("Z", "+00:00")) - pack_time).total_seconds() // 600)
            return max(0, a), min(n - 1, max(a + 1, b))

        def bump(start: int, length: int, peak: float) -> None:
            for k in range(start, min(n, start + length)):
                ramp = min(1.0, (k - start + 1) / 4, (start + length - k) / 4)
                base[k] = base[k] + (peak - base[k]) * ramp + rng.gauss(0, 0.1)

        budget = lot["stability_budget_remaining_minutes"]
        if scenario == "MINOR_EXCURSION":
            a, b = leg_window("TARMAC_HUB", "LAST_MILE", "AIRPORT_HANDLING", "FERRY")
            length = max(6, min(b - a, int(min(budget * 0.4, 180) / INTERVAL_MIN)))
            peak = (high + rng.uniform(1.0, 4.0)) if cat != "CRT" else rng.uniform(31, 36)
            if cat == "ULTRA_COLD":
                peak = rng.uniform(-58, -45)
            if cat == "FROZEN":
                peak = rng.uniform(-14, -9)
            bump(a, length, min(peak, prod["allowance_high_c"] - 0.5))
        elif scenario == "MAJOR_EXCURSION":
            a, _ = leg_window("CUSTOMS", "AIRPORT_HANDLING", "TRUCK_TO_DC", "LAST_MILE")
            minutes = budget * rng.uniform(1.3, 2.0) + 120
            length = min(n - a - 1, int(minutes / INTERVAL_MIN))
            if cat == "CRT":
                peak = rng.uniform(33, 37)
            elif cat == "ULTRA_COLD":
                peak = rng.uniform(-55, -40)
            elif cat == "FROZEN":
                peak = rng.uniform(-13, -8)
            else:
                peak = high + rng.uniform(2.0, 6.0)
            bump(a, max(6, length), peak)
        elif scenario == "FREEZE":
            a, b = leg_window("FLIGHT", "TARMAC_HUB", "TRUCK_TO_AIRPORT", "LAST_MILE")
            bump(a, rng.randint(6, 24), rng.uniform(-3.0, -0.6) if cat != "CRT" else rng.uniform(-2.0, 0.5))
        elif scenario == "HEAT_SPIKE":
            a, b = leg_window("TARMAC_HUB", "LAST_MILE", "AIRPORT_HANDLING")
            bump(a, rng.randint(6, 10), prod["allowance_high_c"] + rng.uniform(1.5, 5.0))
        elif scenario == "PACKAGING_EXPIRED":
            qual_idx = int(pack[3] * 6)
            for k in range(qual_idx, n):
                frac = (k - qual_idx) / max(1, n - qual_idx)
                if cat in ("REFRIGERATED",):
                    base[k] += frac * rng.uniform(6, 9)
                elif cat == "CRT":
                    base[k] += frac * 12
                else:
                    base[k] += frac * (35 if cat == "ULTRA_COLD" else 12)
        values: list[float | None] = [round(v, 1) for v in base]
        start = pack_time
        if scenario == "LOGGER_GAP":
            g0 = rng.randint(int(n * 0.2), int(n * 0.7))
            for k in range(g0, min(n, g0 + rng.randint(12, 36))):
                values[k] = None
        elif scenario == "LOGGER_FAULT":
            f0 = rng.randint(int(n * 0.2), int(n * 0.6))
            stuck = values[f0]
            for k in range(f0, min(n, f0 + rng.randint(48, 72))):
                values[k] = stuck
        elif scenario == "LATE_START":
            skip = rng.randint(6, 24)
            values = values[skip:]
            start = pack_time + timedelta(minutes=INTERVAL_MIN * skip)
        if rng.random() < 0.03 and scenario == "CLEAN":
            k = rng.randrange(len(values))
            values[k] = round((values[k] or mid) + rng.choice([-1, 1]) * rng.uniform(15, 25), 1)  # single bad sample
        shipments.append({
            "shipment_id": f"SHP-{i + 1:05d}",
            "lot_id": lot["lot_id"],
            "product_code": prod["product_code"],
            "quantity_units": rng.choice([100, 250, 500, 1000, 2400]),
            "lane_id": lane[0],
            "carrier": rng.choice(CARRIERS),
            "packaging_id": pack[0],
            "pack_time_utc": iso_utc(pack_time),
            "delivery_time_utc": iso_utc(delivery),
            "legs": legs,
            "logger": {"logger_id": f"DL-{rng.randint(1000000, 9999999)}", "calibration_due": (anchor.date() + timedelta(days=rng.randint(-20, 300))).isoformat(),
                       "start_utc": iso_utc(start), "interval_minutes": INTERVAL_MIN, "values_c": values},
            "synthetic_scenario": scenario,
        })
    return {"products": products, "lots": lots, "packaging": packaging, "lanes": lanes, "shipments": shipments}


def validate(body: dict[str, Any]) -> None:
    lots = {l["lot_id"] for l in body["lots"]}
    ids = set()
    for s in body["shipments"]:
        if s["shipment_id"] in ids:
            raise AssertionError("duplicate shipment")
        ids.add(s["shipment_id"])
        if s["lot_id"] not in lots or len(s["logger"]["values_c"]) < 10:
            raise AssertionError(f"{s['shipment_id']}: bad lot or logger")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "cold_chain_shipments", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["shipments"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "readings": sum(len(s["logger"]["values_c"]) for s in body["shipments"]),
                         "notes": "Fictional products, lots and carriers. Stability budgets are illustrative."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    sc: dict[str, int] = {}
    for s in payload["shipments"]:
        sc[s["synthetic_scenario"]] = sc.get(s["synthetic_scenario"], 0) + 1
    return [f"readings: {payload['metadata']['readings']}", f"scenarios: {dict(sorted(sc.items()))}"]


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
