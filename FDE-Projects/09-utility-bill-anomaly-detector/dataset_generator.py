#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``household_utility_meters.json``: 500 smart meters (electricity, water
and gas) for the Household Utility Bill Anomaly & Leak Detector.

Each meter record contains:

* identity: meter ID, household ID, utility type and unit (kWh, litres, therms);
* location: city, climate zone and decimal coordinates;
* household profile: occupants, floor area, dwelling type, heating type;
* tariff: FLAT, TIERED (inclining block) or TIME_OF_USE rates, fixed daily
  charge and tax;
* a weather-normalised consumption model (base load plus heating and cooling
  degree-day coefficients, with residual standard deviation);
* billing cycle start, cycle length and the household's budget target;
* 45 days of daily readings (usage, mean temperature, peak and shoulder share);
* 48 hours of hourly readings for continuous-flow leak detection;
* a ``synthetic_ground_truth`` label (NORMAL, USAGE_SPIKE, LEAK, HVAC_FAULT,
  VACANCY) so detector precision and recall can be measured.

Deterministic for a given ``--seed`` and ``--anchor``. Standard library only.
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

DATASET_FILENAME = "household_utility_meters.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 9_2026
SCHEMA_VERSION = "1.0.0"
DAILY_HISTORY_DAYS = 45
HOURLY_HISTORY = 48

CITIES = [
    # city, climate zone, lat, lon, annual mean temp C, seasonal amplitude C
    ("Phoenix, AZ", "HOT_DRY", 33.4484, -112.0740, 24.0, 10.0),
    ("Houston, TX", "HOT_HUMID", 29.7604, -95.3698, 21.0, 8.0),
    ("Atlanta, GA", "MIXED_HUMID", 33.7490, -84.3880, 17.0, 9.5),
    ("Denver, CO", "COLD", 39.7392, -104.9903, 10.5, 11.5),
    ("Chicago, IL", "COLD", 41.8781, -87.6298, 10.0, 13.0),
    ("Seattle, WA", "MARINE", 47.6062, -122.3321, 11.5, 7.0),
    ("Boston, MA", "COLD", 42.3601, -71.0589, 10.5, 12.0),
    ("San Diego, CA", "MARINE", 32.7157, -117.1611, 18.0, 4.0),
]

UTILITIES = {
    "ELECTRICITY": {"unit": "kWh", "weight": 50},
    "WATER": {"unit": "L", "weight": 30},
    "GAS": {"unit": "therm", "weight": 20},
}
DWELLINGS = ["APARTMENT", "TOWNHOUSE", "DETACHED_HOUSE", "CONDO"]
HEATING = ["GAS_FURNACE", "HEAT_PUMP", "ELECTRIC_RESISTANCE", "BOILER"]
GROUND_TRUTH = ["NORMAL"] * 70 + ["USAGE_SPIKE"] * 10 + ["LEAK"] * 9 + ["HVAC_FAULT"] * 6 + ["VACANCY"] * 5
HEAT_BALANCE_C = 18.0
COOL_BALANCE_C = 22.0


def tariff_for(rng: random.Random, utility: str) -> dict[str, Any]:
    if utility == "ELECTRICITY":
        plan = rng.choice(["FLAT", "TIERED", "TIME_OF_USE", "TIME_OF_USE"])
        base = rng.uniform(0.12, 0.24)
        return {
            "plan_type": plan, "currency": "USD", "fixed_daily_charge": str(dec(rng.uniform(0.33, 0.95))),
            "flat_rate": str(dec(base, "0.0001")),
            "tiers": [{"up_to": 500, "rate": str(dec(base * 0.92, "0.0001"))},
                      {"up_to": 1000, "rate": str(dec(base * 1.18, "0.0001"))},
                      {"up_to": None, "rate": str(dec(base * 1.45, "0.0001"))}],
            "time_of_use": {"peak_rate": str(dec(base * 1.75, "0.0001")),
                            "shoulder_rate": str(dec(base * 1.10, "0.0001")),
                            "offpeak_rate": str(dec(base * 0.62, "0.0001")),
                            "peak_hours": [16, 17, 18, 19, 20], "shoulder_hours": [7, 8, 9, 13, 14, 15, 21]},
            "tax_pct": str(dec(rng.uniform(3.0, 9.5))),
        }
    if utility == "WATER":
        base = rng.uniform(0.0025, 0.0062)  # USD per litre
        return {
            "plan_type": rng.choice(["FLAT", "TIERED", "TIERED"]), "currency": "USD",
            "fixed_daily_charge": str(dec(rng.uniform(0.45, 1.20))), "flat_rate": str(dec(base, "0.000001")),
            "tiers": [{"up_to": 11000, "rate": str(dec(base * 0.85, "0.000001"))},
                      {"up_to": 22000, "rate": str(dec(base * 1.25, "0.000001"))},
                      {"up_to": None, "rate": str(dec(base * 1.9, "0.000001"))}],
            "time_of_use": None, "tax_pct": str(dec(rng.uniform(0.0, 4.0))),
        }
    base = rng.uniform(0.95, 1.85)  # USD per therm
    return {
        "plan_type": rng.choice(["FLAT", "TIERED"]), "currency": "USD",
        "fixed_daily_charge": str(dec(rng.uniform(0.40, 1.10))), "flat_rate": str(dec(base, "0.0001")),
        "tiers": [{"up_to": 40, "rate": str(dec(base * 0.9, "0.0001"))},
                  {"up_to": None, "rate": str(dec(base * 1.2, "0.0001"))}],
        "time_of_use": None, "tax_pct": str(dec(rng.uniform(2.0, 8.0))),
    }


def model_for(rng: random.Random, utility: str, occupants: int, area: float, heating: str) -> dict[str, float]:
    if utility == "ELECTRICITY":
        heat = 0.0 if heating in ("GAS_FURNACE", "BOILER") else rng.uniform(0.8, 2.6) * area / 120
        return {"base_load_per_day": round(rng.uniform(5.5, 9.0) + occupants * rng.uniform(1.4, 2.6), 3),
                "heating_coef_per_hdd": round(heat, 4), "cooling_coef_per_cdd": round(rng.uniform(1.1, 3.4) * area / 120, 4),
                "residual_std": round(rng.uniform(1.6, 3.4), 3)}
    if utility == "WATER":
        return {"base_load_per_day": round(occupants * rng.uniform(220, 340) + rng.uniform(20, 90), 3),
                "heating_coef_per_hdd": 0.0, "cooling_coef_per_cdd": round(rng.uniform(4, 22), 4),
                "residual_std": round(occupants * rng.uniform(28, 55), 3)}
    return {"base_load_per_day": round(rng.uniform(0.25, 0.7) + occupants * 0.08, 4),
            "heating_coef_per_hdd": round(rng.uniform(0.06, 0.16) * area / 120, 4), "cooling_coef_per_cdd": 0.0,
            "residual_std": round(rng.uniform(0.12, 0.3), 4)}


def daily_temperature(rng: random.Random, mean: float, amp: float, day: date, lat: float) -> float:
    doy = day.timetuple().tm_yday
    phase = 200 if lat >= 0 else 20  # warmest around mid-July in the northern hemisphere
    return round(mean + amp * math.cos(2 * math.pi * (doy - phase) / 365.25) + rng.gauss(0, 2.2), 1)


def generate(count: int, seed: int, anchor: datetime) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    utilities = list(UTILITIES)
    weights = [UTILITIES[u]["weight"] for u in utilities]
    records: list[dict[str, Any]] = []
    counters = {u: 0 for u in utilities}
    last_day = anchor.date() - timedelta(days=1)
    for i in range(count):
        utility = rng.choices(utilities, weights=weights, k=1)[0]
        counters[utility] += 1
        city, zone, lat, lon, tmean, tamp = rng.choice(CITIES)
        mlat, mlon = offset_point(rng, lat, lon, 25)
        occupants = rng.choices([1, 2, 3, 4, 5, 6], weights=[18, 30, 20, 18, 9, 5], k=1)[0]
        dwelling = rng.choice(DWELLINGS)
        area = round(rng.uniform(45, 95) if dwelling in ("APARTMENT", "CONDO") else rng.uniform(95, 320), 1)
        heating = rng.choice(HEATING)
        model = model_for(rng, utility, occupants, area, heating)
        truth = rng.choice(GROUND_TRUTH)
        if truth == "HVAC_FAULT" and utility == "WATER":
            truth = "LEAK"
        cycle_start = last_day - timedelta(days=rng.randint(0, 29))

        spike_start = rng.randint(3, 6)  # spike/fault affects the last N days
        daily = []
        for back in range(DAILY_HISTORY_DAYS - 1, -1, -1):
            day = last_day - timedelta(days=back)
            temp = daily_temperature(rng, tmean, tamp, day, lat)
            hdd = max(0.0, HEAT_BALANCE_C - temp)
            cdd = max(0.0, temp - COOL_BALANCE_C)
            expected = model["base_load_per_day"] + model["heating_coef_per_hdd"] * hdd + model["cooling_coef_per_cdd"] * cdd
            weekend = 1.08 if day.weekday() >= 5 else 1.0
            usage = expected * weekend + rng.gauss(0, model["residual_std"])
            if back < spike_start:
                if truth == "USAGE_SPIKE":
                    usage += model["residual_std"] * rng.uniform(4.5, 7.5)
                elif truth == "HVAC_FAULT":
                    usage *= rng.uniform(1.6, 2.1)
                elif truth == "LEAK":
                    usage += (model["base_load_per_day"] * rng.uniform(0.25, 0.55)) if utility == "WATER" \
                        else model["residual_std"] * 3.2
            if truth == "VACANCY" and back < 9:
                usage = expected * rng.uniform(0.15, 0.3)
            usage = max(0.0, usage)
            peak = rng.uniform(0.18, 0.36) if utility == "ELECTRICITY" else 0.0
            shoulder = rng.uniform(0.22, 0.34) if utility == "ELECTRICITY" else 0.0
            daily.append({"date": day.isoformat(), "usage": round(usage, 3), "mean_temp_c": temp,
                          "peak_share": round(peak, 3), "shoulder_share": round(shoulder, 3)})

        hourly = []
        per_hour_base = model["base_load_per_day"] / 24
        leak_rate = per_hour_base * rng.uniform(0.35, 0.8) if truth == "LEAK" else 0.0
        for h in range(HOURLY_HISTORY):
            hour = (anchor - timedelta(hours=HOURLY_HISTORY - h)).hour
            night = 1 <= hour <= 5
            profile = 0.12 if night else (1.9 if hour in (7, 8, 18, 19, 20) else 1.0)
            if utility == "ELECTRICITY":
                profile = max(profile, 0.45)  # fridge, standby loads
            value = per_hour_base * profile * rng.uniform(0.75, 1.25) + leak_rate
            if truth == "VACANCY":
                value *= 0.2
            hourly.append(round(max(0.0, value), 4))

        budget_days = 30
        approx_daily = model["base_load_per_day"] * 1.1
        tariff = tariff_for(rng, utility)
        flat = float(tariff["flat_rate"])
        budget = dec((approx_daily * flat + float(tariff["fixed_daily_charge"])) * budget_days * rng.uniform(0.9, 1.35))

        records.append({
            "meter_id": f"MTR-{utility[0]}-{counters[utility]:06d}",
            "household_id": f"HH-{hashlib.sha256(f'{seed}|{i}'.encode()).hexdigest()[:10].upper()}",
            "utility_type": utility,
            "unit": UTILITIES[utility]["unit"],
            "location": {"city": city, "climate_zone": zone, "lat": mlat, "lon": mlon},
            "household": {"occupants": occupants, "floor_area_m2": area, "dwelling_type": dwelling,
                          "heating_type": heating},
            "tariff": tariff,
            "consumption_model": {**model, "heat_balance_c": HEAT_BALANCE_C, "cool_balance_c": COOL_BALANCE_C},
            "billing_cycle": {"cycle_start": cycle_start.isoformat(), "cycle_length_days": budget_days,
                              "budget_target": str(budget)},
            "daily_readings": daily,
            "hourly_series_end": iso_utc(anchor.replace(minute=0, second=0)),
            "hourly_readings_last_48h": hourly,
            "synthetic_ground_truth": truth,
            "installed_at": iso_utc(anchor - timedelta(days=rng.randint(120, 2400))),
        })
    return records


def validate(records: list[dict[str, Any]]) -> None:
    ids = set()
    for r in records:
        if r["meter_id"] in ids:
            raise AssertionError(f"duplicate meter {r['meter_id']}")
        ids.add(r["meter_id"])
        if len(r["daily_readings"]) != DAILY_HISTORY_DAYS or len(r["hourly_readings_last_48h"]) != HOURLY_HISTORY:
            raise AssertionError(f"{r['meter_id']}: wrong series length")
        dates = [d["date"] for d in r["daily_readings"]]
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            raise AssertionError(f"{r['meter_id']}: daily readings must be strictly ascending")
        if any(d["usage"] < 0 for d in r["daily_readings"]):
            raise AssertionError(f"{r['meter_id']}: negative usage")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    records = generate(count, seed, anchor)
    validate(records)
    return {"metadata": {"dataset": "household_utility_meters", "schema_version": SCHEMA_VERSION,
                         "record_count": len(records), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "daily_history_days": DAILY_HISTORY_DAYS, "hourly_history_hours": HOURLY_HISTORY,
                         "notes": "Synthetic data; tariffs are illustrative."},
            "meters": records}


def summarize(payload: dict[str, Any]) -> list[str]:
    by_type: dict[str, int] = {}
    by_truth: dict[str, int] = {}
    for m in payload["meters"]:
        by_type[m["utility_type"]] = by_type.get(m["utility_type"], 0) + 1
        by_truth[m["synthetic_ground_truth"]] = by_truth.get(m["synthetic_ground_truth"], 0) + 1
    return [f"by utility: {dict(sorted(by_type.items()))}", f"ground truth: {dict(sorted(by_truth.items()))}"]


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
