#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``energy_community.json`` for the Community P2P Solar Energy
Trading service.

Sections
--------
* ``community``: a fictional solar community near Fremantle, Western
  Australia (latitude, longitude, IANA time zone), its distribution
  transformer reverse-power-flow limit, LV feeders with export limits, the
  retail time-of-use import tariff, the feed-in tariff, local network charges
  (same feeder, or across feeders through the transformer) and the platform
  fee.
* ``weather``: hourly cloud fraction and air temperature for the last 7 days
  (observed) and for the trading day (forecast).
* ``participants``: 500 households and small businesses: role (PROSUMER or
  CONSUMER), feeder, meter ID (NMI-style), PV size (kWp), optional battery
  (capacity, power, round-trip efficiency, state of charge, reserve), trading
  preferences (minimum sell price, maximum buy price as a fraction of the
  retail rate) and 7 days of hourly metered PV generation and load.

PV history is produced with the same physics the service uses (NOAA solar
position, Haurwitz clear-sky irradiance, Kasten-Czeplak cloud attenuation,
cell-temperature derate) multiplied by a hidden per-site performance factor
(orientation and shading), which the service has to learn from history.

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
from datetime import datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "energy_community.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 20_2026
SCHEMA_VERSION = "1.0.0"
HISTORY_DAYS = 7
LAT, LON, TZ_OFFSET_H, TZ_NAME = -32.05, 115.75, 8, "Australia/Perth"
FEEDERS = [("FDR-1", 230.0), ("FDR-2", 200.0), ("FDR-3", 260.0), ("FDR-4", 190.0), ("FDR-5", 240.0)]
RES_LOAD = [0.30, 0.25, 0.22, 0.22, 0.25, 0.40, 0.75, 0.95, 0.70, 0.50, 0.45, 0.45, 0.48, 0.45, 0.45, 0.55, 0.80,
            1.10, 1.35, 1.40, 1.25, 0.95, 0.65, 0.42]
BIZ_LOAD = [0.20, 0.20, 0.20, 0.20, 0.20, 0.25, 0.45, 0.85, 1.15, 1.30, 1.35, 1.35, 1.30, 1.35, 1.30, 1.20, 1.00,
            0.70, 0.40, 0.30, 0.25, 0.22, 0.20, 0.20]


# --------------------------------------------------------------------------- #
# Solar physics (identical formulation to app.py)                             #
# --------------------------------------------------------------------------- #
def cos_zenith(when_utc: datetime, lat: float, lon: float) -> float:
    doy = when_utc.timetuple().tm_yday
    hour = when_utc.hour + when_utc.minute / 60
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                       - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = hour * 60 + eqtime + 4 * lon
    ha = math.radians(tst / 4 - 180)
    phi = math.radians(lat)
    return math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(ha)


def pv_kwh_per_kwp(hour_start_utc: datetime, cloud: float, temp_c: float) -> float:
    """Energy per kWp for the hour starting at hour_start_utc (evaluated at mid-hour)."""
    cz = cos_zenith(hour_start_utc + timedelta(minutes=30), LAT, LON)
    if cz <= 0.01:
        return 0.0
    ghi_clear = 1098 * cz * math.exp(-0.059 / cz)
    ghi = ghi_clear * (1 - 0.75 * max(0.0, min(1.0, cloud)) ** 3.4)
    t_cell = temp_c + (45 - 20) / 800 * ghi
    return max(0.0, ghi / 1000 * 0.80 * (1 - 0.004 * (t_cell - 25)))


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    local_now = anchor + timedelta(hours=TZ_OFFSET_H)
    trading_date = local_now.date() + timedelta(days=1)
    hist_start_local = datetime.combine(local_now.date() - timedelta(days=HISTORY_DAYS), time(0))
    hist_start_utc = (hist_start_local - timedelta(hours=TZ_OFFSET_H)).replace(tzinfo=timezone.utc)
    trade_start_utc = (datetime.combine(trading_date, time(0)) - timedelta(hours=TZ_OFFSET_H)).replace(tzinfo=timezone.utc)

    def weather_series(start: datetime, hours: int) -> list[dict[str, Any]]:
        out = []
        day_cloud = 0.0
        for h in range(hours):
            t = start + timedelta(hours=h)
            local_h = (t.hour + TZ_OFFSET_H) % 24
            if local_h == 0 or h == 0:
                day_cloud = rng.choice([0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 0.85])
            cloud = max(0.0, min(1.0, day_cloud + rng.gauss(0, 0.08)))
            temp = 16 + 7 * math.sin(2 * math.pi * (local_h - 9) / 24) - 3 * cloud + rng.gauss(0, 0.8)
            out.append({"hour_start_utc": iso_utc(t), "cloud_fraction": round(cloud, 2), "temp_c": round(temp, 1)})
        return out

    observed = weather_series(hist_start_utc, HISTORY_DAYS * 24)
    forecast = weather_series(trade_start_utc, 24)
    participants = []
    for i in range(count):
        business = rng.random() < 0.08
        prosumer = rng.random() < (0.75 if business else 0.6)
        kwp = round(rng.uniform(15, 60) if business and prosumer else (rng.uniform(3.0, 10.0) if prosumer else 0.0), 2)
        perf = rng.uniform(0.72, 1.05)
        battery = None
        if prosumer and rng.random() < (0.15 if business else 0.3):
            cap = round(rng.choice([5.0, 9.8, 10.0, 13.5]) * (3 if business else 1), 1)
            battery = {"capacity_kwh": cap, "power_kw": round(min(cap / 2, 5.0 * (3 if business else 1)), 1),
                       "round_trip_efficiency": round(rng.uniform(0.88, 0.92), 3),
                       "soc_kwh": round(cap * rng.uniform(0.2, 0.6), 2), "reserve_fraction": 0.1}
        daily = rng.uniform(40, 160) if business else rng.uniform(8, 26)
        shape = BIZ_LOAD if business else RES_LOAD
        scale = daily / sum(shape)
        pv_hist, load_hist = [], []
        for h in range(HISTORY_DAYS * 24):
            t = hist_start_utc + timedelta(hours=h)
            w = observed[h]
            local = t + timedelta(hours=TZ_OFFSET_H)
            weekend = local.weekday() >= 5
            pv = kwp * perf * pv_kwh_per_kwp(t, w["cloud_fraction"], w["temp_c"]) * rng.gauss(1, 0.04)
            base = shape[local.hour] * scale * (0.35 if business and weekend else (1.12 if weekend else 1.0))
            load = max(0.05, base * rng.gauss(1, 0.15))
            pv_hist.append(round(max(0.0, pv), 3))
            load_hist.append(round(load, 3))
        participants.append({
            "participant_id": f"PRT-{i + 1:04d}",
            "meter_id": f"8001{rng.randint(100000, 999999)}",
            "segment": "BUSINESS" if business else "RESIDENTIAL",
            "role": "PROSUMER" if prosumer else "CONSUMER",
            "feeder_id": rng.choice(FEEDERS)[0],
            "pv_kwp": kwp,
            "battery": battery,
            "min_sell_price": str(dec(rng.uniform(0.06, 0.14), "0.0001")) if prosumer else None,
            "max_buy_fraction_of_retail": round(rng.uniform(0.70, 0.97), 3),
            "trading_enabled": rng.random() > 0.04,
            "history_start_utc": iso_utc(hist_start_utc),
            "pv_kwh_hourly": pv_hist,
            "load_kwh_hourly": load_hist,
            "synthetic_performance_factor": round(perf, 3),
        })
    community = {
        "community_id": "HSC-01",
        "name": "Harbourside Solar Community (fictional)",
        "latitude": LAT, "longitude": LON, "timezone": TZ_NAME, "currency": "AUD",
        "transformer_kva": 1000, "transformer_reverse_flow_limit_kw": 800.0,
        "feeders": [{"feeder_id": f, "export_limit_kw": lim} for f, lim in FEEDERS],
        "retail_tariff": [{"from_hour": 0, "to_hour": 7, "price": "0.1850", "band": "OFF_PEAK"},
                          {"from_hour": 7, "to_hour": 16, "price": "0.2750", "band": "SHOULDER"},
                          {"from_hour": 16, "to_hour": 21, "price": "0.4200", "band": "PEAK"},
                          {"from_hour": 21, "to_hour": 24, "price": "0.2750", "band": "SHOULDER"}],
        "feed_in_tariff": "0.0500",
        "network_charge_same_feeder": "0.0200",
        "network_charge_cross_feeder": "0.0400",
        "platform_fee_pct": 1.0,
        "battery_peak_hours": [16, 17, 18, 19, 20],
    }
    return {"community": community, "weather": {"observed": observed, "forecast": forecast},
            "trading_date": trading_date.isoformat(), "participants": participants}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    feeders = {f["feeder_id"] for f in body["community"]["feeders"]}
    for p in body["participants"]:
        if p["participant_id"] in ids:
            raise AssertionError("duplicate participant")
        ids.add(p["participant_id"])
        if p["feeder_id"] not in feeders or len(p["pv_kwh_hourly"]) != HISTORY_DAYS * 24:
            raise AssertionError(f"{p['participant_id']}: bad feeder or history")
        if p["role"] == "CONSUMER" and p["pv_kwp"] > 0:
            raise AssertionError(f"{p['participant_id']}: consumer with PV")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "energy_community", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["participants"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "trading_date": body["trading_date"], "history_days": HISTORY_DAYS,
                         "interval_minutes": 60, "units": "kWh per hour; prices AUD per kWh"},
            **{k: v for k, v in body.items() if k != "trading_date"}}


def summarize(payload: dict[str, Any]) -> list[str]:
    ps = payload["participants"]
    pros = [p for p in ps if p["role"] == "PROSUMER"]
    return [f"prosumers: {len(pros)} ({sum(1 for p in pros if p['battery'])} with batteries), "
            f"consumers: {len(ps) - len(pros)}",
            f"installed PV: {sum(p['pv_kwp'] for p in ps):.0f} kWp, trading date {payload['metadata']['trading_date']}"]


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
