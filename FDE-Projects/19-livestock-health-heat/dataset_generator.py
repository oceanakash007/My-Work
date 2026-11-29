#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``dairy_herd_sensors.json`` for the Livestock Health & Heat
Detection service.

Sections
--------
* ``farm``: a fictional 500-cow freestall dairy in Wisconsin (IANA time zone,
  pens, voluntary waiting period, milk price, calf values, straw-handling
  policy) and hourly barn temperature and humidity for the last 10 days
  (used for the temperature-humidity index, THI).
* ``sires``: an AI sire catalogue of fictional Holstein, Jersey and beef
  (Angus) bulls with net merit (NM$), daughter pregnancy rate (DPR), sire
  calving ease, sexed-semen availability, straw cost, straws in the tank and
  the sire's own sire (for kinship checks).
* ``cows``: 500 cows with a 15-digit ISO 11784 animal ID (country code 840),
  breed, pen, parity, calving date, sire and maternal grandsire, genomic NM$
  percentile, reproductive status, heat and insemination history, and 10
  days of sensor data: activity per 2-hour block, daily rumination minutes,
  daily lying hours, daily milk yield and electrical conductivity, and daily
  maximum reticulorumen bolus temperature.

Seeded conditions (``synthetic_condition``, ground truth) are NONE, ESTRUS,
MASTITIS, KETOSIS, LAMENESS, METRITIS, HEAT_STRESS, SILENT_HEAT (open cow not
seen in heat) and RETURN_HEAT (bred cow back in heat about 21 days later).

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

DATASET_FILENAME = "dairy_herd_sensors.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 19_2026
SCHEMA_VERSION = "1.0.0"
DAYS = 10
BLOCKS_PER_DAY = 12
VWP_DAYS = 50

# Activity diurnal pattern per 2-hour block (block 0 = 00:00-02:00 through block 11 = 22:00-24:00), relative units.
DIURNAL = [0.55, 0.45, 0.6, 1.25, 1.1, 1.0, 1.15, 1.05, 1.3, 1.2, 0.9, 0.7]
SIRE_NAMES = ["Atlas", "Brigadier", "Cobalt", "Dynamo", "Everest", "Falcon", "Granite", "Horizon", "Ironside", "Jubilee",
              "Kestrel", "Lancer", "Monarch", "Nimbus", "Outlaw", "Pioneer", "Quasar", "Ranger", "Sterling", "Titan",
              "Valor", "Warden"]
CONDITIONS = ["NONE", "ESTRUS", "MASTITIS", "KETOSIS", "LAMENESS", "METRITIS", "HEAT_STRESS", "SILENT_HEAT", "RETURN_HEAT"]
COND_WEIGHTS = [54, 12, 6, 4, 6, 3, 5, 6, 4]


def eid(rng: random.Random, used: set[str]) -> str:
    while True:
        value = "840" + "".join(str(rng.randint(0, 9)) for _ in range(12))
        if value not in used:
            used.add(value)
            return value


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    now = anchor.replace(minute=0, second=0, microsecond=0)
    # Sensor blocks end at the last full 2-hour UTC boundary.
    end = now.replace(hour=now.hour - now.hour % 2)
    start = end - timedelta(hours=2 * BLOCKS_PER_DAY * DAYS)
    today = end.date()
    # Barn climate (hourly), late-season Wisconsin with a warm spell in the last 3 days.
    climate = []
    for h in range(DAYS * 24):
        t = start + timedelta(hours=h)
        local_hour = (t.hour - 5) % 24
        warm = 7.0 if h >= (DAYS - 3) * 24 else 0.0
        temp = 17 + warm + 7 * math.sin(2 * math.pi * (local_hour - 9) / 24) + rng.gauss(0, 1.0)
        rh = max(30.0, min(98.0, 72 - 2.2 * (temp - 17) + rng.gauss(0, 5)))
        climate.append({"timestamp": iso_utc(t), "temp_c": round(temp, 1), "rh_pct": round(rh, 0)})
    sires = []
    for i, name in enumerate(SIRE_NAMES):
        breed = "HOLSTEIN" if i < 15 else ("JERSEY" if i < 18 else "ANGUS")
        beef = breed == "ANGUS"
        sires.append({
            "sire_id": f"SIRE-{100 + i}",
            "naab_code": f"{rng.choice([7, 11, 14, 29, 200])}{'AN' if beef else ('JE' if breed == 'JERSEY' else 'HO')}{rng.randint(1000, 9999)}",
            "name": f"Synthetic {name}",
            "breed": breed,
            "beef": beef,
            "net_merit_usd": 0 if beef else rng.randint(450, 1150),
            "daughter_pregnancy_rate": 0.0 if beef else round(rng.uniform(-1.5, 3.0), 1),
            "sire_calving_ease_pct": round(rng.uniform(1.0, 2.6) if not beef else rng.uniform(2.0, 5.5), 1),
            "sexed_available": (not beef) and rng.random() < 0.75,
            "straw_cost_conventional": str(dec(rng.uniform(18, 45) if not beef else rng.uniform(12, 25))),
            "straw_cost_sexed": str(dec(rng.uniform(40, 85))),
            "straws_conventional": rng.randint(0, 60),
            "straws_sexed": rng.randint(0, 40),
            "sire_of_sire_id": f"SIRE-{100 + rng.randint(0, 21)}" if rng.random() < 0.5 else f"EXT-{rng.randint(1, 30)}",
        })
    dairy_sires = [s["sire_id"] for s in sires if not s["beef"]]
    pens = ["PEN-FRESH", "PEN-HIGH-1", "PEN-HIGH-2", "PEN-MID", "PEN-LOW", "PEN-HEIFER"]
    used: set[str] = set()
    cows = []
    for i in range(count):
        cond = rng.choices(CONDITIONS, weights=COND_WEIGHTS, k=1)[0]
        heifer = rng.random() < 0.12 and cond in ("NONE", "ESTRUS", "SILENT_HEAT")
        breed = "HOLSTEIN" if rng.random() < 0.85 else "JERSEY"
        parity = 0 if heifer else rng.choices([1, 2, 3, 4, 5], weights=[35, 27, 18, 12, 8], k=1)[0]
        if cond in ("KETOSIS", "METRITIS"):
            dim = rng.randint(4, 18) if cond == "KETOSIS" else rng.randint(3, 11)
        elif cond in ("ESTRUS", "SILENT_HEAT"):
            dim = rng.randint(55, 160) if cond == "ESTRUS" else rng.randint(85, 170)
        elif cond == "RETURN_HEAT":
            dim = rng.randint(80, 200)
        else:
            dim = rng.randint(5, 320)
        calving = None if heifer else (today - timedelta(days=dim)).isoformat()
        birth = today - timedelta(days=rng.randint(400, 480) if heifer else 700 + parity * 395 + rng.randint(0, 120))
        # Reproductive status.
        status = "OPEN"
        ai_history: list[dict[str, Any]] = []
        heats: list[str] = []
        if heifer:
            dim = None
        if cond == "RETURN_HEAT":
            status = "BRED"
            ai_day = today - timedelta(days=rng.randint(19, 23))
            ai_history.append({"date": ai_day.isoformat(), "sire_id": rng.choice(dairy_sires), "semen_type": "CONVENTIONAL",
                               "technician": "Tech-A"})
        elif cond == "NONE" and dim is not None and dim > 90 and rng.random() < 0.6:
            days_since_ai = rng.randint(30, max(31, dim - 55))
            status = "PREGNANT" if days_since_ai > 38 else "BRED"
            ai_history.append({"date": (today - timedelta(days=days_since_ai)).isoformat(),
                               "sire_id": rng.choice(dairy_sires), "semen_type": rng.choice(["CONVENTIONAL", "SEXED"]),
                               "technician": rng.choice(["Tech-A", "Tech-B"])})
        if dim is not None and dim > 260 and status == "PREGNANT" and rng.random() < 0.3:
            status = "DRY"
        if cond == "NONE" and rng.random() < 0.03:
            status = "DO_NOT_BREED"
        if dim is not None and dim > 70 and cond not in ("SILENT_HEAT", "ESTRUS") and status == "OPEN" and rng.random() < 0.6:
            heats.append((today - timedelta(days=rng.randint(10, 30))).isoformat())
        if cond == "ESTRUS" and rng.random() < 0.5 and dim is not None and dim > 75:
            heats.append((today - timedelta(days=rng.randint(19, 23))).isoformat())
        pen = "PEN-HEIFER" if heifer else ("PEN-FRESH" if dim is not None and dim <= 21 else rng.choice(pens[1:5]))
        # Baselines.
        act_base = rng.uniform(80, 130) * (1.15 if heifer else 1.0)
        rum_base = rng.uniform(470, 560)
        lying_base = rng.uniform(10.5, 12.5)
        if heifer or status == "DRY":
            milk_base = 0.0
        else:
            peak = rng.uniform(42, 52) if breed == "HOLSTEIN" else rng.uniform(30, 38)
            peak *= 0.8 if parity == 1 else 1.0
            milk_base = peak * (0.7 + 0.3 * math.exp(-((dim - 60) / 90) ** 2)) * (1 - 0.0012 * max(0, dim - 60))
            if dim < 30:
                milk_base *= 0.75 + dim / 120
        cond_base = rng.uniform(4.6, 5.6)
        temp_base = rng.uniform(38.9, 39.2)
        onset_block = None
        if cond in ("ESTRUS", "RETURN_HEAT"):
            onset_block = DAYS * BLOCKS_PER_DAY - rng.randint(3, 10)  # 6 to 20 hours ago
        estrus_len = rng.randint(5, 8)  # 10 to 16 hours of elevated activity
        activity = []
        for b in range(DAYS * BLOCKS_PER_DAY):
            day_idx = b // BLOCKS_PER_DAY
            v = act_base * DIURNAL[b % BLOCKS_PER_DAY] * rng.gauss(1, 0.12)
            if onset_block is not None and onset_block <= b < onset_block + estrus_len:
                v *= rng.uniform(2.2, 3.8)
            if cond == "LAMENESS" and day_idx >= DAYS - 5:
                v *= rng.uniform(0.55, 0.72)
            if cond in ("METRITIS", "KETOSIS") and day_idx >= DAYS - 2:
                v *= rng.uniform(0.7, 0.85)
            activity.append(max(0, int(round(v))))
        rumination, lying, milk, conductivity, temps = [], [], [], [], []
        for d in range(DAYS):
            last = d >= DAYS - 2
            r = rng.gauss(rum_base, 18)
            ly = rng.gauss(lying_base, 0.5)
            mk = milk_base * rng.gauss(1, 0.03)
            ec = cond_base * rng.gauss(1, 0.025)
            tp = temp_base + rng.gauss(0, 0.12)
            if cond in ("ESTRUS", "RETURN_HEAT") and d == DAYS - 1:
                r *= 0.85
                ly -= 1.5
            if cond == "MASTITIS" and last:
                ec *= rng.uniform(1.2, 1.4)
                mk *= rng.uniform(0.75, 0.9)
                tp += rng.uniform(0.0, 0.6)
            if cond == "KETOSIS" and last:
                r *= rng.uniform(0.55, 0.72)
                mk *= rng.uniform(0.78, 0.9)
            if cond == "METRITIS" and last:
                tp = rng.uniform(39.7, 40.5)
                r *= rng.uniform(0.6, 0.8)
                mk *= rng.uniform(0.8, 0.92)
            if cond == "LAMENESS" and d >= DAYS - 5:
                ly += rng.uniform(2.0, 3.2)
                mk *= rng.uniform(0.9, 0.97)
            if cond == "HEAT_STRESS" and d >= DAYS - 3:
                tp = rng.uniform(39.4, 39.9)
                r *= rng.uniform(0.82, 0.92)
                ly -= rng.uniform(1.0, 2.0)
            elif d >= DAYS - 3:
                tp += rng.uniform(0.0, 0.15)  # everyone runs slightly warmer in the warm spell
            rumination.append(int(round(max(150, r))))
            lying.append(round(max(4.0, min(18.0, ly)), 1))
            milk.append(round(max(0.0, mk), 1))
            conductivity.append(round(ec, 2) if milk_base > 0 else None)
            temps.append(round(tp, 2))
        cows.append({
            "cow_id": f"COW-{2001 + i}",
            "animal_id": eid(rng, used),
            "breed": breed,
            "pen": pen,
            "birth_date": birth.isoformat(),
            "parity": parity,
            "last_calving_date": calving,
            "sire_id": rng.choice(dairy_sires) if rng.random() < 0.7 else f"EXT-{rng.randint(1, 30)}",
            "maternal_grandsire_id": rng.choice(dairy_sires) if rng.random() < 0.5 else f"EXT-{rng.randint(1, 30)}",
            "genomic_nm_percentile": rng.randint(1, 99),
            "repro_status": status,
            "heat_history": sorted(heats),
            "ai_history": ai_history,
            "sensor_start_utc": iso_utc(start),
            "activity_2h": activity,
            "rumination_min_daily": rumination,
            "lying_hours_daily": lying,
            "milk_kg_daily": milk,
            "conductivity_ms_cm_daily": conductivity,
            "rumen_temp_max_c_daily": temps,
            "synthetic_condition": cond,
            "synthetic_heat_onset_utc": iso_utc(start + timedelta(hours=2 * onset_block)) if onset_block is not None else None,
        })
    farm = {"farm_id": "DAIRY-WI-01", "name": "Driftless Valley Dairy (fictional)", "timezone": "America/Chicago",
            "voluntary_waiting_period_days": VWP_DAYS, "pens": pens, "milk_price_per_kg": "0.42",
            "heifer_calf_value": "550.00", "bull_calf_value": "120.00", "beef_cross_calf_value": "650.00",
            "replacement_heifers_needed_12m": 165, "climate_hourly": climate}
    return {"farm": farm, "sires": sires, "cows": cows}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    for c in body["cows"]:
        if c["cow_id"] in ids:
            raise AssertionError("duplicate cow")
        ids.add(c["cow_id"])
        if len(c["activity_2h"]) != DAYS * BLOCKS_PER_DAY or len(c["milk_kg_daily"]) != DAYS:
            raise AssertionError(f"{c['cow_id']}: series length")
        if len(c["animal_id"]) != 15 or not c["animal_id"].startswith("840"):
            raise AssertionError(f"{c['cow_id']}: animal id")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "dairy_herd_sensors", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["cows"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "sensor_days": DAYS, "activity_block_hours": 2,
                         "sensor_end_utc": iso_utc(datetime.fromisoformat(body["cows"][0]["sensor_start_utc"].replace("Z", "+00:00"))
                                                   + timedelta(days=DAYS)),
                         "notes": "Fictional farm, animals and sires."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    for c in payload["cows"]:
        counts[c["synthetic_condition"]] = counts.get(c["synthetic_condition"], 0) + 1
    return [f"conditions: {dict(sorted(counts.items()))}"]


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
