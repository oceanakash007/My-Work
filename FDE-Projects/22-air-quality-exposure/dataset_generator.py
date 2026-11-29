#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``air_quality_network.json`` for the Urban Air Quality (EPA AQI)
Exposure Alerts service.

Sections
--------
* ``metro``: a fictional Front Range metro area (centre, IANA time zone).
* ``neighborhoods``: 40 neighbourhoods with centroid, population, share of
  children (under 18) and older adults (65 and over), and adult asthma
  prevalence.
* ``sites``: 30 registered sensitive sites (schools, hospitals, senior
  centres, sports fields) with their outdoor activity windows.
* ``sensors``: 500 monitors: 485 low-cost optical PM sensors (two laser
  channels A and B reporting PM2.5 at the cf_1 setting, relative humidity,
  temperature; outdoor or indoor siting) and 15 regulatory reference
  monitors (FEM PM2.5, ozone and NO2), each with 72 hourly readings.

The true PM2.5 field combines a diurnal urban background with a wildfire
smoke plume that drifts in from the east over the last 18 hours. Low-cost
readings are produced by inverting the EPA US-wide correction (Barkjohn et
al., 2021) and adding channel noise. Ozone peaks in the afternoon and NO2
peaks at rush hour. Faults are injected (CHANNEL_FAIL, OFFLINE, INDOOR) and
the true current PM2.5 is stored as ground truth.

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

DATASET_FILENAME = "air_quality_network.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 22_2026
SCHEMA_VERSION = "1.0.0"
HOURS = 72
CENTER = (39.7392, -104.9903)
UTC_OFFSET_H = -6  # America/Denver (MDT) in October
N_REFERENCE = 15
PLUME_CENTER_KM = (2.0, 14.0)  # north, east offset of the smoke plume core from the centre


def km_offset(dn: float, de: float) -> tuple[float, float]:
    return (CENTER[0] + dn / 111.32, CENTER[1] + de / (111.32 * math.cos(math.radians(CENTER[0]))))


def true_pm(dn: float, de: float, hours_before_end: int, local_hour: int, rng: random.Random) -> float:
    background = 7.5 + 3.0 * math.cos(2 * math.pi * (local_hour - 8) / 24) + 1.5 * math.cos(2 * math.pi * (local_hour - 20) / 12)
    plume = 0.0
    if hours_before_end <= 18:
        build = (18 - hours_before_end) / 18  # 0 -> 1 over the last 18 hours
        drift = 6.0 * build  # the plume core drifts west toward the city
        d = math.hypot(dn - PLUME_CENTER_KM[0], de - (PLUME_CENTER_KM[1] - drift))
        plume = 140 * build ** 1.3 * math.exp(-(d / 7.5) ** 2)
    return max(1.0, background + plume + rng.gauss(0, 0.8))


def invert_correction(pm: float, rh: float) -> float:
    """Raw cf_1 value that the EPA 2021 correction maps back to pm."""
    return max(0.0, (pm - 5.75 + 0.0862 * rh) / 0.524)


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    end = anchor.replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=HOURS - 1)
    neighborhoods = []
    for i in range(40):
        dn, de = rng.uniform(-14, 14), rng.uniform(-14, 16)
        lat, lon = km_offset(dn, de)
        neighborhoods.append({"neighborhood_id": f"NBH-{i + 1:02d}", "name": f"District {i + 1}",
                              "lat": round(lat, 5), "lon": round(lon, 5), "population": rng.randint(6000, 42000),
                              "pct_under_18": round(rng.uniform(14, 28), 1), "pct_65_plus": round(rng.uniform(9, 24), 1),
                              "adult_asthma_pct": round(rng.uniform(7.5, 12.5), 1)})
    sites = []
    kinds = [("SCHOOL", "07:30", "15:30", "SENSITIVE"), ("HOSPITAL", "00:00", "23:59", "SENSITIVE"),
             ("SENIOR_CENTER", "09:00", "17:00", "SENSITIVE"), ("SPORTS_FIELD", "16:00", "21:00", "GENERAL")]
    for i in range(30):
        kind, a, b, sens = kinds[i % 4]
        dn, de = rng.uniform(-13, 13), rng.uniform(-13, 15)
        lat, lon = km_offset(dn, de)
        sites.append({"site_id": f"SITE-{i + 1:03d}", "name": f"{kind.replace('_', ' ').title()} {i + 1}", "kind": kind,
                      "lat": round(lat, 5), "lon": round(lon, 5), "sensitivity": sens,
                      "outdoor_activity_local": {"start": a, "end": b}, "contact_channel": rng.choice(["EMAIL", "SMS", "WEBHOOK"])})
    sensors = []
    for i in range(count):
        reference = i < N_REFERENCE
        dn, de = rng.uniform(-15, 15), rng.uniform(-15, 17)
        lat, lon = km_offset(dn, de)
        fault = "OK"
        if not reference:
            fault = rng.choices(["OK", "CHANNEL_FAIL", "OFFLINE", "INDOOR"], weights=[86, 5, 5, 4], k=1)[0]
        offline_from = HOURS - rng.randint(6, 30) if fault == "OFFLINE" else None
        bad_channel = rng.choice(["A", "B"]) if fault == "CHANNEL_FAIL" else None
        fail_mode = rng.choice(["ZERO", "HIGH"]) if fault == "CHANNEL_FAIL" else None
        gain = rng.uniform(0.9, 1.1)
        readings = []
        truth_now = None
        for h in range(HOURS):
            t = start + timedelta(hours=h)
            local_hour = (t.hour + UTC_OFFSET_H) % 24
            hb = HOURS - 1 - h
            pm = true_pm(dn, de, hb, local_hour, rng)
            if h == HOURS - 1:
                truth_now = pm
            if offline_from is not None and h >= offline_from:
                continue
            rh = max(8.0, min(95.0, 35 + 20 * math.cos(2 * math.pi * (local_hour - 5) / 24) + rng.gauss(0, 5)))
            temp = 12 + 9 * math.sin(2 * math.pi * (local_hour - 9) / 24) + rng.gauss(0, 1)
            if reference:
                o3 = max(2.0, 32 + 30 * max(0.0, math.sin(math.pi * (local_hour - 8) / 10)) * (1 if 8 <= local_hour <= 18 else 0)
                         - 6 * math.exp(-((local_hour - 7) / 2) ** 2) + rng.gauss(0, 3))
                if hb <= 10:
                    o3 += 12 * math.exp(-((local_hour - 15) / 3) ** 2)  # smoke-enhanced afternoon ozone
                no2 = max(1.0, 9 + 18 * math.exp(-((local_hour - 7.5) / 1.5) ** 2) + 14 * math.exp(-((local_hour - 18) / 2) ** 2)
                          + rng.gauss(0, 2))
                readings.append({"ts": iso_utc(t), "pm25_fem": round(pm * rng.gauss(1, 0.04), 1), "o3_ppb": round(o3, 1),
                                 "no2_ppb": round(no2, 1), "rh_pct": round(rh, 0), "temp_c": round(temp, 1)})
            else:
                indoor_pm = pm * 0.45 + 2 if fault == "INDOOR" else pm
                raw = invert_correction(indoor_pm, rh) * gain
                a = raw * rng.gauss(1, 0.05)
                b = raw * rng.gauss(1, 0.05)
                if bad_channel and h >= HOURS - 40:
                    bad_value = 0.0 if fail_mode == "ZERO" else raw * rng.uniform(2.5, 4.0) + 30
                    if bad_channel == "A":
                        a = bad_value
                    else:
                        b = bad_value
                readings.append({"ts": iso_utc(t), "pm25_cf1_a": round(max(0.0, a), 1), "pm25_cf1_b": round(max(0.0, b), 1),
                                 "rh_pct": round(rh, 0), "temp_c": round(temp + (6 if fault == "INDOOR" else 0), 1)})
        sensors.append({
            "sensor_id": f"FEM-{i + 1:02d}" if reference else f"LC-{i + 1:04d}",
            "kind": "REFERENCE_FEM" if reference else "LOW_COST_PM",
            "model": "Reference station (BAM PM2.5, UV ozone, chemiluminescence NO2)" if reference
            else "Dual-laser optical particle sensor",
            "lat": round(lat, 5), "lon": round(lon, 5),
            "siting": "INDOOR" if fault == "INDOOR" else "OUTDOOR",
            "owner": "STATE_AGENCY" if reference else rng.choice(["COMMUNITY", "SCHOOL_DISTRICT", "CITY", "RESIDENT"]),
            "readings": readings,
            "synthetic_fault": fault,
            "synthetic_true_pm25_now": round(truth_now, 1) if truth_now is not None else None,
        })
    metro = {"metro_id": "FRV", "name": "Front Range Valley Metro (fictional)", "center_lat": CENTER[0],
             "center_lon": CENTER[1], "timezone": "America/Denver"}
    return {"metro": metro, "neighborhoods": neighborhoods, "sites": sites, "sensors": sensors}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    for s in body["sensors"]:
        if s["sensor_id"] in ids:
            raise AssertionError("duplicate sensor")
        ids.add(s["sensor_id"])
        if s["kind"] == "REFERENCE_FEM" and len(s["readings"]) != HOURS:
            raise AssertionError(f"{s['sensor_id']}: reference monitors must be complete")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    end = anchor.replace(minute=0, second=0, microsecond=0)
    return {"metadata": {"dataset": "air_quality_network", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["sensors"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "hours": HOURS, "data_through_utc": iso_utc(end),
                         "notes": "Fictional metro. PM2.5 in micrograms per cubic metre; gases in ppb."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    faults: dict[str, int] = {}
    for s in payload["sensors"]:
        faults[s["synthetic_fault"]] = faults.get(s["synthetic_fault"], 0) + 1
    peak = max((s["synthetic_true_pm25_now"] or 0) for s in payload["sensors"])
    return [f"sensor faults: {dict(sorted(faults.items()))}", f"peak true PM2.5 now: {peak} ug/m3"]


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
