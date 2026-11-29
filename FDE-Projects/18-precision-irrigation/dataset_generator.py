#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``irrigation_zones.json`` for the Precision Irrigation (FAO-56)
service.

Sections
--------
* ``farms``: 6 farms in different climates and hemispheres (Fresno CA,
  Yuma AZ, Kearney NE, Lubbock TX, Murcia ES, Mildura AU) with latitude,
  elevation, IANA time zone, pump capacity, energy per cubic metre, time-of-use
  tariff, off-peak window and irrigation-water salinity (ECw). Pump capacity
  is the farm's total delivery capacity shared by its zones.
* ``weather``: per farm, 14 days of observed daily weather (Tmax, Tmin,
  RHmax, RHmin, 2 m wind speed, solar radiation, rain) and a 7-day forecast
  with rain probability.
* ``zones``: 500 irrigation zones with crop (FAO-56 Kc and stage lengths,
  rooting depth, depletion fraction p, height and salinity threshold), season
  start date, soil texture (field capacity and wilting point), irrigation
  system (efficiency, application rate, maximum run time), area, the
  water-balance starting depletion, irrigation events in the history window,
  a soil-moisture sensor with its last readings, and the remaining seasonal
  water allocation.

The generator runs the same FAO-56 daily soil-water balance as the service
to produce ``synthetic_true_depletion_mm`` (ground truth at the start of
today). Sensor faults are injected (STALE, STUCK, DRIFT, MISSING) so that
sensor quality control can be tested.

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
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "irrigation_zones.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 18_2026
SCHEMA_VERSION = "1.0.0"
HISTORY_DAYS = 14
FORECAST_DAYS = 7

# farm id, name, lat, elevation m, tz, pump m3/h, kWh per m3, ECw dS/m, off-peak (start, end) local hours,
# tariff (off-peak, mid, peak) per kWh, currency, climate (Tmax mean Jan, Tmax mean Jul, diurnal range, RH mean,
# wind mean, rain chance per day, cloudiness)
FARMS = [
    ("FARM-FRS", "San Joaquin Orchards", 36.75, 94, "America/Los_Angeles", 7000, 0.32, 0.3, (21, 6), (0.14, 0.22, 0.41),
     "USD", (12.5, 35.5, 17.0, 50, 1.8, 0.04, 0.10)),
    ("FARM-YUM", "Colorado River Farms", 32.69, 43, "America/Phoenix", 9000, 0.28, 1.2, (21, 6), (0.09, 0.13, 0.27),
     "USD", (20.0, 41.5, 15.5, 35, 2.0, 0.03, 0.08)),
    ("FARM-KEA", "Platte Valley Growers", 40.70, 650, "America/Chicago", 65000, 0.45, 0.6, (22, 7), (0.07, 0.10, 0.16),
     "USD", (2.0, 31.0, 14.0, 60, 3.4, 0.18, 0.35)),
    ("FARM-LBK", "High Plains Cotton Co.", 33.58, 990, "America/Chicago", 6500, 0.52, 1.4, (22, 7), (0.06, 0.09, 0.15),
     "USD", (12.0, 33.5, 15.0, 50, 4.2, 0.12, 0.25)),
    ("FARM-MUR", "Huerta de Murcia Coop", 37.98, 43, "Europe/Madrid", 6000, 0.38, 1.8, (0, 8), (0.09, 0.15, 0.24),
     "EUR", (16.5, 33.5, 11.5, 55, 2.1, 0.07, 0.18)),
    ("FARM-MIL", "Sunraysia Vineyards", -34.19, 50, "Australia/Melbourne", 7000, 0.30, 0.25, (22, 7), (0.18, 0.30, 0.45),
     "AUD", (32.5, 15.5, 14.5, 45, 3.0, 0.08, 0.20)),
]
# crop: Kc ini, mid, end; stage lengths ini, dev, mid, late; root depth m; p; height m; ECe threshold dS/m; perennial
CROPS = {
    "ALMONDS": (0.40, 0.90, 0.65, 30, 50, 130, 30, 1.2, 0.40, 4.0, 1.5, True),
    "ALFALFA": (0.40, 0.95, 0.90, 10, 20, 20, 10, 1.2, 0.55, 0.7, 2.0, True),
    "MAIZE": (0.30, 1.20, 0.60, 30, 40, 50, 30, 1.2, 0.55, 2.0, 1.7, False),
    "COTTON": (0.35, 1.18, 0.60, 30, 50, 60, 55, 1.3, 0.65, 1.35, 7.7, False),
    "TOMATO": (0.60, 1.15, 0.80, 30, 40, 45, 30, 1.0, 0.40, 0.6, 2.5, False),
    "LETTUCE": (0.70, 1.00, 0.95, 20, 30, 15, 10, 0.4, 0.30, 0.3, 1.3, False),
    "WINE_GRAPES": (0.30, 0.70, 0.45, 30, 60, 40, 80, 1.2, 0.45, 1.8, 1.5, True),
    "CITRUS": (0.70, 0.65, 0.70, 60, 90, 120, 95, 1.2, 0.50, 3.0, 1.7, True),
    "WHEAT": (0.40, 1.15, 0.40, 15, 25, 50, 30, 1.2, 0.55, 1.0, 6.0, False),
    "POTATO": (0.50, 1.15, 0.75, 25, 30, 45, 30, 0.5, 0.35, 0.6, 1.7, False),
}
FARM_CROPS = {
    "FARM-FRS": ["ALMONDS", "ALMONDS", "TOMATO", "WINE_GRAPES", "CITRUS", "ALFALFA"],
    "FARM-YUM": ["LETTUCE", "LETTUCE", "ALFALFA", "CITRUS", "WHEAT"],
    "FARM-KEA": ["MAIZE", "MAIZE", "ALFALFA", "POTATO", "WHEAT"],
    "FARM-LBK": ["COTTON", "COTTON", "MAIZE", "WHEAT"],
    "FARM-MUR": ["LETTUCE", "CITRUS", "TOMATO", "ALMONDS", "WINE_GRAPES"],
    "FARM-MIL": ["WINE_GRAPES", "WINE_GRAPES", "ALMONDS", "CITRUS"],
}
# texture: theta FC, theta WP, saturation (m3/m3)
SOILS = {"SAND": (0.12, 0.045, 0.38), "LOAMY_SAND": (0.15, 0.065, 0.40), "SANDY_LOAM": (0.23, 0.11, 0.41),
         "LOAM": (0.25, 0.12, 0.43), "SILT_LOAM": (0.29, 0.15, 0.46), "SILTY_CLAY_LOAM": (0.34, 0.21, 0.48),
         "CLAY": (0.36, 0.22, 0.50)}
# system: efficiency, application rate mm/h range, max run hours per event
SYSTEMS = {"DRIP": (0.90, (1.0, 2.0), 14), "MICRO_SPRINKLER": (0.85, (1.5, 3.0), 10),
           "CENTER_PIVOT": (0.82, (1.0, 1.8), 12), "SOLID_SET_SPRINKLER": (0.75, (3.0, 5.0), 8),
           "FURROW": (0.65, (3.0, 6.0), 8)}
CROP_SYSTEMS = {"ALMONDS": ["DRIP", "MICRO_SPRINKLER"], "ALFALFA": ["CENTER_PIVOT", "FURROW", "SOLID_SET_SPRINKLER"],
                "MAIZE": ["CENTER_PIVOT", "FURROW", "DRIP"], "COTTON": ["CENTER_PIVOT", "DRIP", "FURROW"],
                "TOMATO": ["DRIP"], "LETTUCE": ["SOLID_SET_SPRINKLER", "DRIP"], "WINE_GRAPES": ["DRIP"],
                "CITRUS": ["MICRO_SPRINKLER", "DRIP"], "WHEAT": ["CENTER_PIVOT", "FURROW"], "POTATO": ["CENTER_PIVOT"]}
SENSOR_FAULTS = ["OK", "STALE", "STUCK", "DRIFT", "MISSING"]
SENSOR_WEIGHTS = [74, 7, 6, 6, 7]


# --------------------------------------------------------------------------- #
# FAO-56 (identical formulation to app.py)                                    #
# --------------------------------------------------------------------------- #
def sat_vp(t: float) -> float:
    return 0.6108 * math.exp(17.27 * t / (t + 237.3))


def extraterrestrial_radiation(lat_deg: float, doy: int) -> float:
    phi = math.radians(lat_deg)
    dr = 1 + 0.033 * math.cos(2 * math.pi * doy / 365)
    delta = 0.409 * math.sin(2 * math.pi * doy / 365 - 1.39)
    ws = math.acos(max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta))))
    return 24 * 60 / math.pi * 0.0820 * dr * (ws * math.sin(phi) * math.sin(delta) +
                                               math.cos(phi) * math.cos(delta) * math.sin(ws))


def et0_pm(tmax: float, tmin: float, rhmax: float, rhmin: float, u2: float, rs: float, lat: float, elev: float,
           doy: int) -> float:
    tmean = (tmax + tmin) / 2
    pressure = 101.3 * ((293 - 0.0065 * elev) / 293) ** 5.26
    gamma = 0.000665 * pressure
    es = (sat_vp(tmax) + sat_vp(tmin)) / 2
    ea = (sat_vp(tmin) * rhmax / 100 + sat_vp(tmax) * rhmin / 100) / 2
    delta = 4098 * sat_vp(tmean) / (tmean + 237.3) ** 2
    ra = extraterrestrial_radiation(lat, doy)
    rso = (0.75 + 2e-5 * elev) * ra
    rns = 0.77 * rs
    ratio = min(1.0, rs / rso) if rso > 0 else 0.5
    rnl = 4.903e-9 * (((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2) * (0.34 - 0.14 * math.sqrt(max(ea, 0))) * \
        (1.35 * ratio - 0.35)
    rn = rns - rnl
    num = 0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * (es - ea)
    return max(0.0, num / (delta + gamma * (1 + 0.34 * u2)))


def kc_value(crop: tuple, day: int, u2: float, rhmin: float) -> float:
    kc_ini, kc_mid, kc_end, l_ini, l_dev, l_mid, l_late = crop[:7]
    height = crop[9]

    def adjust(kc: float) -> float:
        if kc < 0.45:
            return kc
        return kc + (0.04 * (u2 - 2) - 0.004 * (rhmin - 45)) * (height / 3) ** 0.3

    kc_mid_a, kc_end_a = adjust(kc_mid), adjust(kc_end)
    if day < l_ini:
        return kc_ini
    if day < l_ini + l_dev:
        return kc_ini + (day - l_ini) / l_dev * (kc_mid_a - kc_ini)
    if day < l_ini + l_dev + l_mid:
        return kc_mid_a
    if day < l_ini + l_dev + l_mid + l_late:
        return kc_mid_a + (day - l_ini - l_dev - l_mid) / l_late * (kc_end_a - kc_mid_a)
    return kc_end_a


def effective_rain(rain: float) -> float:
    return 0.0 if rain < 2.0 else 0.85 * rain


def balance_step(dr: float, et0: float, kc: float, rain: float, irr_net: float, taw: float, p_tab: float) -> float:
    p = max(0.1, min(0.8, p_tab + 0.04 * (5 - kc * et0)))
    raw = p * taw
    ks = 1.0 if dr <= raw else max(0.0, (taw - dr) / ((1 - p) * taw))
    etc = ks * kc * et0
    return max(0.0, min(taw, dr - effective_rain(rain) - irr_net + etc))


# --------------------------------------------------------------------------- #
# Weather                                                                     #
# --------------------------------------------------------------------------- #
def seasonal(lat: float, doy: int, jan: float, jul: float) -> float:
    """Sinusoidal climatology peaking in late July (north) or late January (south)."""
    peak = 200 if lat >= 0 else 17
    w = (1 + math.cos(2 * math.pi * (doy - peak) / 365)) / 2
    return (jul if lat >= 0 else jan) * w + (jan if lat >= 0 else jul) * (1 - w)


def make_weather(rng: random.Random, farm: tuple, start: date, days: int, forecast: bool) -> list[dict[str, Any]]:
    _, _, lat, elev, *_rest = farm
    jan, jul, diurnal, rh, wind, rain_p, cloud = farm[11]
    rows = []
    for k in range(days):
        d = start + timedelta(days=k)
        doy = d.timetuple().tm_yday
        tmax_mean = seasonal(lat, doy, jan, jul)
        tmax = rng.gauss(tmax_mean, 2.2)
        tmin = tmax - rng.gauss(diurnal, 2.0)
        rainy = rng.random() < rain_p
        rain = round(rng.expovariate(1 / 9.0), 1) if rainy else 0.0
        rhmin = max(8.0, min(95.0, rng.gauss(rh - 22 + (20 if rainy else 0), 7)))
        rhmax = max(rhmin + 10, min(100.0, rng.gauss(rh + 25 + (10 if rainy else 0), 6)))
        u2 = max(0.3, rng.gauss(wind, wind * 0.35))
        ra = extraterrestrial_radiation(lat, doy)
        clear = (0.75 + 2e-5 * elev) * ra
        rs = clear * max(0.25, min(1.0, rng.gauss(1 - cloud, 0.08) - (0.35 if rainy else 0)))
        row = {"date": d.isoformat(), "tmax_c": round(tmax, 1), "tmin_c": round(tmin, 1), "rh_max_pct": round(rhmax, 0),
               "rh_min_pct": round(rhmin, 0), "wind_2m_ms": round(u2, 1), "solar_mj_m2": round(rs, 2),
               "rain_mm": rain}
        if forecast:
            prob = round(min(0.95, max(0.05, (0.75 if rainy else rain_p) + rng.uniform(-0.15, 0.15))), 2)
            row["rain_probability"] = prob
        rows.append(row)
    return rows


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    hist_start = today - timedelta(days=HISTORY_DAYS)
    farms, weather = [], {}
    for f in FARMS:
        fid, name, lat, elev, tz, pump, kwh, ecw, offpeak, tariff, cur, _ = f
        farms.append({"farm_id": fid, "name": name, "latitude": lat, "elevation_m": elev, "timezone": tz,
                      "pump_capacity_m3h": pump, "energy_kwh_per_m3": kwh, "water_ec_ds_m": ecw,
                      "off_peak_start_hour": offpeak[0], "off_peak_end_hour": offpeak[1],
                      "tariff_per_kwh": {"off_peak": str(dec(tariff[0], "0.0001")), "mid": str(dec(tariff[1], "0.0001")),
                                         "peak": str(dec(tariff[2], "0.0001"))},
                      "peak_hours": [16, 17, 18, 19, 20], "currency": cur})
        weather[fid] = {"observed": make_weather(rng, f, hist_start, HISTORY_DAYS, False),
                        "forecast": make_weather(rng, f, today, FORECAST_DAYS, True)}
    zones = []
    for i in range(count):
        f = rng.choice(FARMS)
        fid = f[0]
        crop_name = rng.choice(FARM_CROPS[fid])
        crop = CROPS[crop_name]
        season_len = sum(crop[3:7])
        days_in = rng.randint(HISTORY_DAYS + 2, max(HISTORY_DAYS + 3, season_len - FORECAST_DAYS))
        season_start = today - timedelta(days=days_in)
        soil = rng.choice(list(SOILS))
        fc, wp, sat = SOILS[soil]
        system = rng.choice(CROP_SYSTEMS[crop_name])
        eff, app_range, max_run = SYSTEMS[system]
        zr = round(crop[7] * rng.uniform(0.85, 1.1), 2)
        taw = 1000 * (fc - wp) * zr
        area = round(rng.uniform(2, 25), 1)
        # True water balance over the history window.
        true_dr = taw * rng.uniform(0.1, 0.5)
        start_dr = true_dr
        events = []
        obs = weather[fid]["observed"]
        last_irr = -10
        for k, w in enumerate(obs):
            d = date.fromisoformat(w["date"])
            doy = d.timetuple().tm_yday
            e0 = et0_pm(w["tmax_c"], w["tmin_c"], w["rh_max_pct"], w["rh_min_pct"], w["wind_2m_ms"], w["solar_mj_m2"],
                        f[2], f[3], doy)
            kc = kc_value(crop, (d - season_start).days, w["wind_2m_ms"], w["rh_min_pct"])
            irr_net = 0.0
            p_adj = max(0.1, min(0.8, crop[8] + 0.04 * (5 - kc * e0)))
            if true_dr > p_adj * taw * rng.uniform(0.6, 0.95) and k - last_irr >= 2 and rng.random() < 0.8:
                gross = round(true_dr / eff * rng.uniform(0.7, 1.05), 1)
                irr_net = gross * eff
                events.append({"date": d.isoformat(), "gross_mm": gross})
                last_irr = k
            true_dr = balance_step(true_dr, e0, kc, w["rain_mm"], irr_net, taw, crop[8])
        # Sensor: root-zone volumetric water content implied by the true depletion.
        fault = rng.choices(SENSOR_FAULTS, weights=SENSOR_WEIGHTS, k=1)[0]
        true_vwc = fc - true_dr / (1000 * zr)
        sensor: dict[str, Any] | None
        if fault == "MISSING":
            sensor = None
        else:
            readings = []
            for _ in range(6):
                v = true_vwc + rng.gauss(0, 0.004)
                readings.append(round(v, 4))
            ts = anchor - timedelta(minutes=rng.randint(10, 240))
            if fault == "STALE":
                ts = anchor - timedelta(hours=rng.randint(30, 120))
            if fault == "STUCK":
                stuck = round(fc - rng.uniform(0.0, 0.6) * (fc - wp), 4)
                readings = [stuck] * 6
            if fault == "DRIFT":
                offset = rng.choice([-1, 1]) * rng.uniform(0.04, 0.08)
                readings = [round(r + offset, 4) for r in readings]
            sensor = {"sensor_id": f"SM-{rng.randint(10000, 99999)}", "depth_cm": int(zr * 50),
                      "reading_vwc": readings[-1], "timestamp": iso_utc(ts), "recent_readings": readings}
        est_error = rng.uniform(-0.12, 0.12) * taw
        zones.append({
            "zone_id": f"ZONE-{i + 1:04d}",
            "farm_id": fid,
            "name": f"{crop_name.replace('_', ' ').title()} block {rng.randint(1, 40)}",
            "crop": crop_name,
            "season_start_date": season_start.isoformat(),
            "kc_ini": crop[0], "kc_mid": crop[1], "kc_end": crop[2],
            "stage_lengths_days": list(crop[3:7]),
            "root_depth_m": zr,
            "depletion_fraction_p": crop[8],
            "crop_height_m": crop[9],
            "salinity_threshold_ece_ds_m": crop[10],
            "soil_texture": soil,
            "theta_fc": fc, "theta_wp": wp, "theta_sat": sat,
            "irrigation_system": system,
            "application_efficiency": eff,
            "application_rate_mm_h": round(rng.uniform(*app_range), 1),
            "max_run_hours": max_run,
            "area_ha": area,
            "balance_start": {"date": hist_start.isoformat(), "depletion_mm": round(max(0.0, min(taw, start_dr + est_error)), 1)},
            "irrigation_events": events,
            "soil_moisture_sensor": sensor,
            "allocation_remaining_mm": round(rng.uniform(40, 400) if rng.random() > 0.04 else rng.uniform(0, 8), 1),
            "synthetic_sensor_fault": fault,
            "synthetic_true_depletion_mm": round(true_dr, 1),
        })
    return {"farms": farms, "weather": weather, "zones": zones}


def validate(body: dict[str, Any]) -> None:
    farms = {f["farm_id"] for f in body["farms"]}
    for z in body["zones"]:
        if z["farm_id"] not in farms:
            raise AssertionError(f"{z['zone_id']}: unknown farm")
        if not z["theta_wp"] < z["theta_fc"] < z["theta_sat"]:
            raise AssertionError(f"{z['zone_id']}: soil water limits out of order")
    for fid, w in body["weather"].items():
        if len(w["observed"]) != HISTORY_DAYS or len(w["forecast"]) != FORECAST_DAYS:
            raise AssertionError(f"{fid}: weather length")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "irrigation_zones", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["zones"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "as_of_date": anchor.date().isoformat(), "history_days": HISTORY_DAYS,
                         "forecast_days": FORECAST_DAYS,
                         "method": "FAO Irrigation and Drainage Paper 56 (Allen et al., 1998)"}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    faults: dict[str, int] = {}
    crops: dict[str, int] = {}
    for z in payload["zones"]:
        faults[z["synthetic_sensor_fault"]] = faults.get(z["synthetic_sensor_fault"], 0) + 1
        crops[z["crop"]] = crops.get(z["crop"], 0) + 1
    return [f"crops: {dict(sorted(crops.items()))}", f"sensor faults: {dict(sorted(faults.items()))}"]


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
