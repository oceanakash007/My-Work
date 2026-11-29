#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``smart_bins.json`` for the Smart Waste Bin Fill Prediction &
Routing service.

Sections
--------
* ``city``: a fictional mid-size city (centre, IANA time zone, districts),
  depots and disposal facilities (landfill, materials recovery facility
  (MRF), compost site) with tipping fees and unload times.
* ``vehicles``: 14 collection trucks dedicated to one stream (general,
  recycling, organics or glass), each with depot, compacted body volume,
  compaction ratio, legal payload, shift start and length, cost per km and
  per hour, and fuel use.
* ``bins``: 500 sensor-equipped bins (240 L kerbside to 3,000 L
  underground) with stream, location, district, priority, optional access
  window (for example school-zone restrictions), service minutes, waste
  density, the legacy fixed weekly collection days, and 14 days of 2-hourly
  ultrasonic fill readings with collection drops, sensor battery voltage and
  internal temperature.

Fill behaviour is seeded per bin (daily rate, weekday pattern by district
type, intraday profile). Sensor faults (STUCK, SPIKE, STALE) are injected
and labelled in ``synthetic_sensor_fault``, and the true daily fill rate is
stored as ``synthetic_true_daily_rate_pct`` for validation.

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

DATASET_FILENAME = "smart_bins.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 21_2026
SCHEMA_VERSION = "1.0.0"
HISTORY_DAYS = 14
STEP_H = 2
CENTER = (30.2672, -97.7431)
UTC_OFFSET_H = -5  # America/Chicago in October (CDT)

# district: (type, lat offset km, lon offset km, radius km)
DISTRICTS = {
    "DOWNTOWN": ("COMMERCIAL", 0.0, 0.0, 1.6), "UNIVERSITY": ("MIXED", 2.6, 0.4, 1.4),
    "EASTSIDE": ("RESIDENTIAL", 0.8, 3.8, 2.2), "RIVERSIDE_PARK": ("PARK", -1.8, 0.9, 1.5),
    "NORTH_HILLS": ("RESIDENTIAL", 6.5, -1.5, 2.8), "SOUTH_MARKET": ("MIXED", -4.5, -0.8, 2.0),
    "WEST_LAKE": ("RESIDENTIAL", 1.5, -5.5, 2.5),
}
DOW_PATTERN = {  # Monday..Sunday multipliers by district type
    "COMMERCIAL": [1.2, 1.15, 1.15, 1.2, 1.3, 0.6, 0.4],
    "MIXED": [1.0, 1.0, 1.0, 1.05, 1.2, 1.0, 0.75],
    "RESIDENTIAL": [0.9, 0.9, 0.9, 0.9, 0.95, 1.2, 1.25],
    "PARK": [0.6, 0.6, 0.65, 0.7, 0.9, 1.8, 1.75],
}
HOURLY = [0.2, 0.15, 0.2, 0.6, 1.2, 1.6, 1.7, 1.6, 1.5, 1.4, 1.1, 0.6]  # 2-hour blocks, local time
STREAMS = {  # density kg/m3 (loose), daily fill % range, share
    "GENERAL": (120, (8, 40), 0.45), "RECYCLING": (45, (6, 28), 0.30), "ORGANICS": (320, (5, 22), 0.15),
    "GLASS": (300, (2, 9), 0.10),
}
SIZES = [(240, 0.5, 0.35), (660, 1.0, 0.20), (1100, 1.5, 0.30), (3000, 4.0, 0.15)]  # litres, service min, weight


def km_offset(lat: float, lon: float, dn_km: float, de_km: float) -> tuple[float, float]:
    return lat + dn_km / 111.32, lon + de_km / (111.32 * math.cos(math.radians(lat)))


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    end = anchor.replace(minute=0, second=0, microsecond=0)
    end = end.replace(hour=end.hour - end.hour % STEP_H)
    start = end - timedelta(days=HISTORY_DAYS)
    steps = HISTORY_DAYS * 24 // STEP_H
    depots = [{"depot_id": "DEP-NORTH", "name": "North Fleet Yard", "lat": round(km_offset(*CENTER, 5.2, 1.0)[0], 6),
               "lon": round(km_offset(*CENTER, 5.2, 1.0)[1], 6)},
              {"depot_id": "DEP-SOUTH", "name": "South Fleet Yard", "lat": round(km_offset(*CENTER, -5.8, 2.2)[0], 6),
               "lon": round(km_offset(*CENTER, -5.8, 2.2)[1], 6)}]
    facilities = []
    for fid, kind, streams, dn, de, fee, unload in [
        ("FAC-LANDFILL", "LANDFILL", ["GENERAL"], -9.5, 6.0, 48.0, 15),
        ("FAC-MRF", "MRF", ["RECYCLING", "GLASS"], 3.0, 6.5, 25.0, 20),
        ("FAC-COMPOST", "COMPOST", ["ORGANICS"], -7.0, -6.0, 35.0, 15),
    ]:
        la, lo = km_offset(*CENTER, dn, de)
        facilities.append({"facility_id": fid, "kind": kind, "accepts": streams, "lat": round(la, 6), "lon": round(lo, 6),
                           "tipping_fee_per_tonne": str(dec(fee)), "unload_minutes": unload})
    vehicles = []
    fleet = [("GENERAL", 5), ("RECYCLING", 4), ("ORGANICS", 3), ("GLASS", 2)]
    n = 1
    for stream, k in fleet:
        for j in range(k):
            vehicles.append({
                "vehicle_id": f"TRK-{n:02d}", "stream": stream, "depot_id": depots[j % 2]["depot_id"],
                "body": "REAR_LOADER" if stream != "GLASS" else "CRANE_HOOKLIFT",
                "capacity_m3": 19.0 if stream != "GLASS" else 12.0,
                "compaction_ratio": {"GENERAL": 3.5, "RECYCLING": 2.5, "ORGANICS": 2.0, "GLASS": 1.0}[stream],
                "payload_kg": 10000 if stream != "GLASS" else 9000,
                "shift_start_local": "06:00", "shift_hours": 8.0,
                "cost_per_km": str(dec(rng.uniform(1.6, 2.2))), "cost_per_hour": str(dec(rng.uniform(85, 110))),
                "fuel_l_per_km": round(rng.uniform(0.55, 0.85), 2), "fuel": "DIESEL" if rng.random() < 0.7 else "CNG",
            })
            n += 1
    bins = []
    district_names = list(DISTRICTS)
    for i in range(count):
        stream = rng.choices(list(STREAMS), weights=[s[2] for s in STREAMS.values()], k=1)[0]
        density, rate_range, _ = STREAMS[stream]
        district = rng.choice(district_names)
        dtype, dn, de, radius = DISTRICTS[district]
        r = math.sqrt(rng.random()) * radius
        th = rng.uniform(0, 2 * math.pi)
        lat, lon = km_offset(*CENTER, dn + r * math.cos(th), de + r * math.sin(th))
        size, svc, _ = rng.choices(SIZES, weights=[s[2] for s in SIZES], k=1)[0]
        daily = rng.uniform(*rate_range) * (1.3 if dtype == "COMMERCIAL" and stream in ("GENERAL", "RECYCLING") else 1.0)
        if size >= 3000:
            daily *= 0.55
        dow = DOW_PATTERN[dtype]
        static_days = sorted(rng.sample(range(7), k=3 if daily > 25 else (2 if daily > 12 else 1)))
        fault = rng.choices(["OK", "STUCK", "SPIKE", "STALE"], weights=[86, 5, 5, 4], k=1)[0]
        fill = rng.uniform(0, 40)
        readings = []
        last_collection = None
        for s in range(steps + 1):
            t = start + timedelta(hours=STEP_H * s)
            local = t + timedelta(hours=UTC_OFFSET_H)
            if s > 0:
                inc = daily * dow[local.weekday()] * HOURLY[local.hour // 2] / sum(HOURLY) * rng.gauss(1, 0.25)
                fill = min(100.0, fill + max(0.0, inc))
                # Fixed-schedule collection in the 09:00 local reading slot.
                if local.weekday() in static_days and local.hour == 9:
                    fill = rng.uniform(0, 3)
                    last_collection = t
            readings.append([t, fill])
        stuck_from = steps - rng.randint(30, 60) if fault == "STUCK" else None
        spike_at = steps - rng.randint(1, 3) if fault == "SPIKE" else None
        out_readings = []
        for s, (t, f) in enumerate(readings):
            value = f + rng.gauss(0, 1.2)
            if stuck_from is not None and s >= stuck_from:
                value = readings[stuck_from][1]
            if spike_at is not None and s == spike_at:
                value = min(100.0, value + rng.uniform(45, 70))
            out_readings.append({"ts": iso_utc(t), "fill_pct": round(max(0.0, min(100.0, value)), 1)})
        if fault == "STALE":
            out_readings = out_readings[: -rng.randint(10, 24)]
        window = None
        if district in ("DOWNTOWN", "UNIVERSITY") and rng.random() < 0.25:
            window = {"not_before_local": "06:00", "not_after_local": "10:00", "reason": "Pedestrian zone deliveries only"}
        elif rng.random() < 0.06:
            window = {"not_before_local": "09:00", "not_after_local": "14:00", "reason": "School zone: avoid drop-off times"}
        bins.append({
            "bin_id": f"BIN-{i + 1:04d}",
            "stream": stream,
            "capacity_l": size,
            "lat": round(lat, 6), "lon": round(lon, 6),
            "district": district,
            "district_type": dtype,
            "priority": "HIGH" if (dtype in ("COMMERCIAL", "PARK") and rng.random() < 0.3) or stream == "ORGANICS" and rng.random() < 0.2 else "NORMAL",
            "access_window": window,
            "service_minutes": svc,
            "density_kg_m3": density,
            "static_collection_weekdays": static_days,
            "sensor": {"sensor_id": f"US-{rng.randint(100000, 999999)}", "battery_v": round(rng.uniform(3.3, 3.65) if rng.random() > 0.05 else rng.uniform(2.9, 3.15), 2),
                       "temp_max_24h_c": round(rng.uniform(18, 34) if stream != "ORGANICS" else rng.uniform(22, 48), 1)},
            "last_collection_utc": iso_utc(last_collection) if last_collection else None,
            "readings": out_readings,
            "synthetic_sensor_fault": fault,
            "synthetic_true_daily_rate_pct": round(daily, 2),
        })
    city = {"city_id": "RVB", "name": "Riverbend City (fictional)", "center_lat": CENTER[0], "center_lon": CENTER[1],
            "timezone": "America/Chicago", "districts": district_names, "road_circuity": 1.3, "avg_speed_kmh": 24.0,
            "depots": depots, "facilities": facilities}
    return {"city": city, "vehicles": vehicles, "bins": bins}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    for b in body["bins"]:
        if b["bin_id"] in ids:
            raise AssertionError("duplicate bin")
        ids.add(b["bin_id"])
        if len(b["readings"]) < 24:
            raise AssertionError(f"{b['bin_id']}: too few readings")
    streams = {v["stream"] for v in body["vehicles"]}
    if streams != set(STREAMS):
        raise AssertionError("every stream needs at least one vehicle")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    last = max(r["ts"] for b in body["bins"] for r in b["readings"])
    return {"metadata": {"dataset": "smart_bins", "schema_version": SCHEMA_VERSION, "record_count": len(body["bins"]),
                         "seed": seed, "anchor_utc": iso_utc(anchor), "history_days": HISTORY_DAYS,
                         "reading_interval_hours": STEP_H, "readings_through_utc": last}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    streams: dict[str, int] = {}
    faults: dict[str, int] = {}
    for b in payload["bins"]:
        streams[b["stream"]] = streams.get(b["stream"], 0) + 1
        faults[b["synthetic_sensor_fault"]] = faults.get(b["synthetic_sensor_fault"], 0) + 1
    return [f"streams: {dict(sorted(streams.items()))}", f"sensor faults: {dict(sorted(faults.items()))}"]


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
