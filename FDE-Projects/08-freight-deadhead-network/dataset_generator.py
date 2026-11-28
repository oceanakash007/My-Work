#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``freight_logistics_ledger.json`` for the last-mile and regional
Deadhead-Reduction Logistics Network.

Sections
--------
* ``shipments``: 500 transport logs. Each has the shipment ID, load class and
  weights, pick-up/drop-off decimal coordinates (facility geofences and time
  windows), maximum freight volume limits, assigned vehicle capacity metrics,
  independent trucker telemetry markers (last GPS ping, ELD duty status,
  hours-of-service remaining), route milestone timestamps, a dynamic payout
  rate card, and digital proof-of-delivery validation tokens.
* ``carriers``: independent owner-operators with their vehicles, equipment
  and endorsements.

Status mix: POSTED (open for matching), ASSIGNED, IN_TRANSIT, DELIVERED,
SETTLED and CANCELLED, so both API routes have realistic work to do.
Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import random
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "freight_logistics_ledger.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 8_8_2026
SCHEMA_VERSION = "2.0.0"
DEMO_POD_SECRET = "dev-freight-pod-secret-change-me"
CIRCUITY = 1.18  # road distance ≈ great-circle × circuity factor
AVG_SPEED_KMH = 72.0

HUBS = [
    ("Dallas, TX", 32.7767, -96.7970), ("Fort Worth, TX", 32.7555, -97.3308), ("Houston, TX", 29.7604, -95.3698),
    ("Austin, TX", 30.2672, -97.7431), ("San Antonio, TX", 29.4241, -98.4936), ("Oklahoma City, OK", 35.4676, -97.5164),
    ("Tulsa, OK", 36.1540, -95.9928), ("Kansas City, MO", 39.0997, -94.5786), ("St. Louis, MO", 38.6270, -90.1994),
    ("Memphis, TN", 35.1495, -90.0490), ("Little Rock, AR", 34.7465, -92.2896), ("Shreveport, LA", 32.5252, -93.7502),
    ("Waco, TX", 31.5493, -97.1467), ("Amarillo, TX", 35.2220, -101.8313), ("Wichita, KS", 37.6872, -97.3301),
]

VEHICLES: dict[str, dict[str, Any]] = {
    "CARGO_VAN": {"payload_kg": (1200, 1700), "volume_m3": (9.5, 13.0), "pallets": 2, "rate": (1.05, 1.35)},
    "BOX_TRUCK_16FT": {"payload_kg": (2500, 3600), "volume_m3": (22.0, 26.0), "pallets": 6, "rate": (1.30, 1.65)},
    "BOX_TRUCK_26FT": {"payload_kg": (4500, 5900), "volume_m3": (40.0, 46.0), "pallets": 12, "rate": (1.55, 1.95)},
    "REEFER_26FT": {"payload_kg": (4000, 5400), "volume_m3": (36.0, 42.0), "pallets": 12, "rate": (1.85, 2.35)},
    "FLATBED_48FT": {"payload_kg": (19000, 21500), "volume_m3": (60.0, 80.0), "pallets": 24, "rate": (2.05, 2.60)},
    "DRY_VAN_53FT": {"payload_kg": (19500, 20400), "volume_m3": (95.0, 101.0), "pallets": 26, "rate": (1.95, 2.45)},
}
VEHICLE_WEIGHTS = {"CARGO_VAN": 18, "BOX_TRUCK_16FT": 18, "BOX_TRUCK_26FT": 20, "REEFER_26FT": 12,
                   "FLATBED_48FT": 10, "DRY_VAN_53FT": 22}
COMMODITIES = [("General merchandise", False, False), ("Packaged beverages", False, False),
               ("Fresh produce", True, False), ("Dairy", True, False), ("Frozen foods", True, False),
               ("Building materials", False, False), ("Steel coils", False, False), ("Auto parts", False, False),
               ("E-commerce parcels", False, False), ("Pharmaceuticals (CRT)", True, False),
               ("Industrial cleaning chemicals", False, True), ("Paint & coatings", False, True),
               ("Electronics", False, False), ("Furniture", False, False)]
NMFC_CLASSES = ["50", "55", "60", "65", "70", "77.5", "85", "92.5", "100", "125", "150", "175", "200", "250"]
ACCESSORIALS = ["LIFTGATE", "INSIDE_DELIVERY", "LUMPER", "RESIDENTIAL", "APPOINTMENT"]


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def money(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(h)))


def jitter(rng: random.Random, lat: float, lon: float, km: float) -> tuple[float, float]:
    r = math.sqrt(rng.random()) * km
    t = rng.uniform(0, 2 * math.pi)
    return (round(lat + (r / 111.32) * math.cos(t), 6),
            round(lon + (r / (111.32 * math.cos(math.radians(lat)))) * math.sin(t), 6))


def pod_token(secret: str, shipment_id: str, carrier_id: str, nonce: str) -> str:
    return hmac.new(secret.encode(), f"{shipment_id}|{carrier_id}|{nonce}".encode(), hashlib.sha256).hexdigest()[:40]


def build_carriers(rng: random.Random) -> list[dict[str, Any]]:
    carriers = []
    types = list(VEHICLE_WEIGHTS)
    weights = [VEHICLE_WEIGHTS[t] for t in types]
    for i in range(140):
        vtype = rng.choices(types, weights=weights, k=1)[0]
        spec = VEHICLES[vtype]
        home = rng.choice(HUBS)
        cid = f"CAR-{hashlib.sha1(f'carrier{i}'.encode()).hexdigest()[:8].upper()}"
        carriers.append({
            "carrier_id": cid,
            "legal_name": f"{rng.choice(['Lone Star', 'Prairie', 'Red River', 'Ozark', 'Bluebonnet', 'Gulf Coast', 'Heartland', 'Crossroads'])} "
                          f"{rng.choice(['Hauling', 'Freight', 'Transport', 'Logistics', 'Express'])} {rng.choice(['LLC', 'Inc.', 'Co.'])}",
            "usdot_number": str(rng.randint(1_000_000, 3_999_999)),
            "mc_number": f"MC-{rng.randint(100_000, 999_999)}",
            "driver_id_hash": hashlib.sha256(f"driver|{cid}".encode()).hexdigest(),
            "home_base": {"city": home[0], "lat": home[1], "lon": home[2]},
            "vehicle": {
                "vehicle_id": f"VEH-{rng.randint(10000, 99999)}",
                "vehicle_type": vtype,
                "max_payload_kg": rng.randint(*spec["payload_kg"]),
                "max_volume_m3": round(rng.uniform(*spec["volume_m3"]), 1),
                "max_pallets": spec["pallets"],
                "temperature_controlled": vtype == "REEFER_26FT",
                "liftgate": vtype in ("BOX_TRUCK_16FT", "BOX_TRUCK_26FT", "REEFER_26FT") and rng.random() < 0.6,
            },
            "endorsements": sorted({"HAZMAT"} if rng.random() < 0.25 else set()),
            "insurance_cargo_limit_usd": rng.choice([100000, 150000, 250000]),
            "quickpay_enrolled": rng.random() < 0.45,
            "safety_rating": rng.choice(["SATISFACTORY", "SATISFACTORY", "SATISFACTORY", "UNRATED", "CONDITIONAL"]),
            "active": rng.random() > 0.04,
        })
    return carriers


def generate(count: int, seed: int, anchor: datetime, secret: str) -> dict[str, Any]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    carriers = build_carriers(rng)
    active_carriers = [c for c in carriers if c["active"]]
    shipments: list[dict[str, Any]] = []
    statuses = ["POSTED", "ASSIGNED", "IN_TRANSIT", "DELIVERED", "SETTLED", "CANCELLED"]
    status_w = [40, 12, 18, 20, 8, 2]

    for i in range(count):
        origin_hub, dest_hub = rng.sample(HUBS, 2)
        o = jitter(rng, origin_hub[1], origin_hub[2], 25)
        d = jitter(rng, dest_hub[1], dest_hub[2], 25)
        loaded_km = round(haversine_km(o, d) * CIRCUITY, 1)
        commodity, temp, hazmat = rng.choice(COMMODITIES)
        status = rng.choices(statuses, weights=status_w, k=1)[0]

        # Required equipment from commodity; pick a vehicle class that can physically carry it.
        if temp:
            req_type = "REEFER_26FT"
        elif commodity in ("Steel coils", "Building materials"):
            req_type = "FLATBED_48FT"
        else:
            req_type = rng.choice(["CARGO_VAN", "BOX_TRUCK_16FT", "BOX_TRUCK_26FT", "DRY_VAN_53FT"])
        spec = VEHICLES[req_type]
        frac = rng.uniform(0.15, 0.95)
        weight = int(spec["payload_kg"][0] * frac)
        volume = round(spec["volume_m3"][0] * rng.uniform(0.15, 0.9), 2)
        pallets = max(1, min(spec["pallets"], int(round(spec["pallets"] * rng.uniform(0.2, 1.0)))))
        load_class = "FTL" if frac > 0.75 and req_type in ("DRY_VAN_53FT", "FLATBED_48FT") else \
            ("PARTIAL" if frac > 0.45 else "LTL")

        if status == "POSTED":
            pick_start = anchor + timedelta(hours=rng.uniform(1, 72))
        elif status in ("ASSIGNED",):
            pick_start = anchor + timedelta(hours=rng.uniform(1, 30))
        elif status == "IN_TRANSIT":
            pick_start = anchor - timedelta(hours=rng.uniform(loaded_km / AVG_SPEED_KMH * 0.3 + 1,
                                                              loaded_km / AVG_SPEED_KMH * 0.9 + 3))
        else:
            pick_start = anchor - timedelta(hours=rng.uniform(24, 240))
        pick_start = pick_start.replace(minute=(pick_start.minute // 15) * 15, second=0, microsecond=0)
        pick_end = pick_start + timedelta(hours=rng.choice([2, 3, 4, 6]))
        transit_h = loaded_km / AVG_SPEED_KMH + (0.75 if loaded_km > 500 else 0.25)
        drop_start = pick_start + timedelta(hours=transit_h + rng.uniform(0.5, 2.0))
        drop_start = drop_start.replace(minute=(drop_start.minute // 15) * 15, second=0, microsecond=0)
        drop_end = max(drop_start + timedelta(hours=rng.choice([2, 3, 4, 6, 8])),
                       pick_end + timedelta(hours=transit_h + 1))

        rate = Decimal(str(round(rng.uniform(*spec["rate"]), 3)))
        demand_mult = Decimal(str(round(rng.uniform(0.92, 1.28), 3)))
        if hazmat:
            demand_mult += Decimal("0.15")
        linehaul = money(rate * demand_mult * Decimal(str(loaded_km)))
        min_charge = Decimal("185.00") if req_type == "CARGO_VAN" else Decimal("325.00")
        linehaul = max(linehaul, min_charge)
        fuel_pct = Decimal(str(round(rng.uniform(14.0, 22.0), 2)))
        authorized_acc = sorted(rng.sample(ACCESSORIALS, rng.randint(0, 2)))

        eligible = [c for c in active_carriers if c["vehicle"]["vehicle_type"] == req_type
                    and c["vehicle"]["max_payload_kg"] >= weight and c["vehicle"]["max_volume_m3"] >= volume
                    and (not hazmat or "HAZMAT" in c["endorsements"])]
        if status != "POSTED" and status != "CANCELLED" and not eligible:
            status = "POSTED"
        carrier = rng.choice(eligible) if status not in ("POSTED", "CANCELLED") and eligible else None

        posted_at = pick_start - timedelta(hours=rng.uniform(6, 96))
        milestones = [{"type": "POSTED", "at": iso_utc(posted_at)}]
        telemetry = None
        if carrier:
            assigned_at = posted_at + timedelta(hours=rng.uniform(0.2, 5))
            milestones.append({"type": "ASSIGNED", "at": iso_utc(assigned_at)})
            if status in ("IN_TRANSIT", "DELIVERED", "SETTLED"):
                arr_p = pick_start + timedelta(minutes=rng.randint(-20, 90))
                dep_p = arr_p + timedelta(minutes=rng.randint(25, 110))
                milestones += [{"type": "ARRIVED_PICKUP", "at": iso_utc(arr_p)},
                               {"type": "DEPARTED_PICKUP", "at": iso_utc(dep_p)}]
                if status in ("DELIVERED", "SETTLED"):
                    arr_d = dep_p + timedelta(hours=transit_h * rng.uniform(0.95, 1.2))
                    deliv = arr_d + timedelta(minutes=rng.randint(20, 200))
                    milestones += [{"type": "ARRIVED_DROPOFF", "at": iso_utc(arr_d)},
                                   {"type": "DELIVERED", "at": iso_utc(deliv)}]
                    ping_at, ping_pos, eld = deliv, d, "ON_DUTY"
                else:
                    progress = min(0.95, max(0.05, (anchor - dep_p).total_seconds() / 3600 / transit_h))
                    ping_pos = (round(o[0] + (d[0] - o[0]) * progress, 6), round(o[1] + (d[1] - o[1]) * progress, 6))
                    ping_at, eld = anchor - timedelta(minutes=rng.randint(1, 25)), "DRIVING"
            else:
                home = carrier["home_base"]
                ping_pos = jitter(rng, home["lat"], home["lon"], 40)
                ping_at, eld = anchor - timedelta(minutes=rng.randint(2, 180)), rng.choice(["OFF_DUTY", "ON_DUTY"])
            telemetry = {
                "carrier_id": carrier["carrier_id"],
                "driver_id_hash": carrier["driver_id_hash"],
                "vehicle_id": carrier["vehicle"]["vehicle_id"],
                "last_ping": {"lat": ping_pos[0], "lon": ping_pos[1], "speed_kmh": round(rng.uniform(0, 105), 1)
                              if eld == "DRIVING" else 0.0, "heading_deg": rng.randint(0, 359), "at": iso_utc(ping_at)},
                "eld_status": eld,
                "hos_drive_minutes_remaining": rng.randint(30, 660),
                "telematics_provider": rng.choice(["ELD-ALPHA", "ELD-BRAVO", "OEM-NATIVE"]),
            }

        shipment_id = f"SHP-{anchor.strftime('%y')}{i + 1:06d}"
        nonce = hashlib.sha256(f"{seed}|nonce|{i}".encode()).hexdigest()[:16]
        token = pod_token(secret, shipment_id, carrier["carrier_id"], nonce) if carrier else None
        shipments.append({
            "shipment_id": shipment_id,
            "status": status,
            "load": {"load_class": load_class, "nmfc_class": rng.choice(NMFC_CLASSES), "commodity": commodity,
                     "weight_kg": weight, "volume_m3": volume, "pallet_count": pallets, "hazmat": hazmat,
                     "temperature_controlled": temp, "temp_range_c": [1, 4] if temp and "Frozen" not in commodity
                     else ([-23, -18] if temp else None), "declared_value_usd": rng.randint(5_000, 140_000)},
            "equipment_required": {"vehicle_type": req_type, "max_freight_volume_m3": spec["volume_m3"][0],
                                   "max_freight_weight_kg": spec["payload_kg"][0], "hazmat_endorsement": hazmat},
            "pickup": {"facility_id": f"FAC-{hashlib.sha1(f'{origin_hub[0]}{o}'.encode()).hexdigest()[:6].upper()}",
                       "city": origin_hub[0], "lat": o[0], "lon": o[1], "geofence_radius_m": rng.choice([300, 500, 800]),
                       "window_start": iso_utc(pick_start), "window_end": iso_utc(pick_end)},
            "dropoff": {"facility_id": f"FAC-{hashlib.sha1(f'{dest_hub[0]}{d}'.encode()).hexdigest()[:6].upper()}",
                        "city": dest_hub[0], "lat": d[0], "lon": d[1], "geofence_radius_m": rng.choice([300, 500, 800]),
                        "window_start": iso_utc(drop_start), "window_end": iso_utc(drop_end)},
            "loaded_distance_km": loaded_km,
            "vehicle_capacity": ({"vehicle_type": carrier["vehicle"]["vehicle_type"],
                                  "max_payload_kg": carrier["vehicle"]["max_payload_kg"],
                                  "max_volume_m3": carrier["vehicle"]["max_volume_m3"],
                                  "utilisation_weight_pct": round(100 * weight / carrier["vehicle"]["max_payload_kg"], 1),
                                  "utilisation_volume_pct": round(100 * volume / carrier["vehicle"]["max_volume_m3"], 1)}
                                 if carrier else None),
            "carrier_telemetry": telemetry,
            "milestones": milestones,
            "payout": {"currency": "USD", "rate_per_km": str(rate), "demand_multiplier": str(demand_mult),
                       "linehaul_amount": str(linehaul), "fuel_surcharge_pct": str(fuel_pct),
                       "detention_free_minutes": 120, "detention_rate_per_hour": "45.00",
                       "late_penalty_pct_per_hour": "5.00", "late_penalty_cap_pct": "25.00",
                       "accessorials_authorized": authorized_acc,
                       "accessorial_rates": {"LIFTGATE": "75.00", "INSIDE_DELIVERY": "95.00", "LUMPER": "150.00",
                                             "RESIDENTIAL": "65.00", "APPOINTMENT": "35.00"}},
            "proof_of_delivery": {"photo_required": True, "min_photos": 1, "signature_required": True,
                                  "challenge_nonce": nonce if carrier else None,
                                  "validation_token_sha256": hashlib.sha256(token.encode()).hexdigest() if token else None,
                                  "issued_token_demo_only": token},
        })
    return {"shipments": shipments, "carriers": carriers}


def validate(payload: dict[str, Any]) -> None:
    ids: set[str] = set()
    cids = {c["carrier_id"] for c in payload["carriers"]}
    for s in payload["shipments"]:
        if s["shipment_id"] in ids:
            raise AssertionError("duplicate shipment id")
        ids.add(s["shipment_id"])
        if s["pickup"]["window_end"] > s["dropoff"]["window_end"]:
            raise AssertionError(f"{s['shipment_id']}: pickup window ends after dropoff window")
        if s["status"] in ("ASSIGNED", "IN_TRANSIT", "DELIVERED", "SETTLED"):
            t = s["carrier_telemetry"]
            if t is None or t["carrier_id"] not in cids:
                raise AssertionError(f"{s['shipment_id']}: assigned shipment without valid carrier")
            cap = s["vehicle_capacity"]
            if s["load"]["weight_kg"] > cap["max_payload_kg"] or s["load"]["volume_m3"] > cap["max_volume_m3"]:
                raise AssertionError(f"{s['shipment_id']}: load exceeds vehicle capacity")
        times = [m["at"] for m in s["milestones"]]
        if times != sorted(times):
            raise AssertionError(f"{s['shipment_id']}: milestones out of order")


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".freight-", suffix=".json", dir=directory)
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


def build_payload(count: int, seed: int, anchor: datetime, secret: str = DEMO_POD_SECRET) -> dict[str, Any]:
    body = generate(count, seed, anchor, secret)
    validate(body)
    return {"metadata": {"dataset": "freight_logistics_ledger", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["shipments"]), "carrier_count": len(body["carriers"]),
                         "seed": seed, "anchor_utc": iso_utc(anchor), "distance_unit": "km",
                         "circuity_factor": CIRCUITY, "avg_speed_kmh": AVG_SPEED_KMH,
                         "pod_token_scheme": "HMAC-SHA256(secret, shipment_id|carrier_id|nonce)[:40]; only the "
                                             "SHA-256 is authoritative, issued_token_demo_only exists for testing"},
            **body}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the freight logistics ledger.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=DATASET_FILENAME)
    parser.add_argument("--anchor", default=None, help="ISO-8601 UTC anchor (default: now)")
    parser.add_argument("--pod-secret", default=os.environ.get("FREIGHT_POD_SECRET", DEMO_POD_SECRET))
    args = parser.parse_args(argv)
    anchor = (datetime.fromisoformat(args.anchor.replace("Z", "+00:00")) if args.anchor
              else datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    payload = build_payload(args.count, args.seed, anchor, args.pod_secret)
    write_atomic(args.output, payload)
    by_status: dict[str, int] = {}
    for s in payload["shipments"]:
        by_status[s["status"]] = by_status.get(s["status"], 0) + 1
    print(f"Wrote {len(payload['shipments'])} shipments and {len(payload['carriers'])} carriers to {args.output}")
    print("  status mix:", dict(sorted(by_status.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
