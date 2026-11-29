#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``wind_turbines.json`` for the Wind Farm Performance & Curtailment
service: one synthetic 72-turbine onshore wind farm, seven days of ten-minute
SCADA, a met mast reference, the grid connection, the market series and the
environmental constraints that drive curtailment.

Sections
--------
* ``site``: coordinates, elevation, timezone, shear exponent, wake decay
  constant, reference air density and installed capacity.
* ``turbine_model``: rotor diameter, hub height, cut-in / rated / cut-out
  speeds, the warranted power curve and thrust coefficient in 0.5 m/s bins,
  noise-reduced operation modes and the drive-train thermal models.
* ``turbines``: the 72 machine positions on a rectangular grid (easting /
  northing in metres), flow speed-up factor, collector feeder, bat habitat
  zone, cumulative curtailment duty, stop-start counter and maintenance
  history.
* ``warranty``: the availability guarantee, its measurement basis and the
  liquidated-damages rates (all illustrative).
* ``met_mast``: 1008 ten-minute records of wind speed, direction, air
  temperature, pressure, relative humidity and turbulence intensity.
* ``grid_connection``: point of connection, export limit and ramp limits.
* ``market``: day-ahead and balancing price series over the forward 24 hours
  (including negative intervals) and the TSO dispatch instructions.
* ``constraints``: noise receptors with their sectors and reduced-noise mode,
  shadow-flicker receptors with their astronomical windows, and the
  bat-protection curtailment rule.
* ``curtailment_history``: the grid export events that applied during the
  SCADA window (used for loss attribution).
* ``wind_forecast``: 144 ten-minute forward intervals used by the planner.
* ``alarm_catalogue`` / ``availability_categories``: lookup tables, the latter
  mapping the short SCADA state codes onto IEC 61400-26-1 categories.
* ``turbine_days``: **the 500 records** -- one turbine-day each, holding the
  144 ten-minute SCADA channels for that machine on that UTC day.

Seeded scenarios (``synthetic_scenario``): HEALTHY, PITCH_MISALIGNMENT,
YAW_MISALIGNMENT, ICING, BLADE_DEGRADATION, SENSOR_DRIFT, GEARBOX_TEMP_RISE,
CURTAILED_GRID, CURTAILED_NOISE, CURTAILED_BAT, UNDERPERFORMING_WAKE
(ground truth for tests; the service never reads it).

Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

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

DATASET_FILENAME = "wind_turbines.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 40_2026
SCHEMA_VERSION = "1.0.0"

HISTORY_DAYS = 7
INTERVAL_MINUTES = 10
INTERVALS_PER_DAY = 24 * 60 // INTERVAL_MINUTES          # 144
FORECAST_INTERVALS = 144                                  # 24 forward hours
INTERVAL_HOURS = INTERVAL_MINUTES / 60.0

# --- Site ------------------------------------------------------------------ #
SITE_ID = "WF-ALTAMESA"
SITE_NAME = "Altamesa Wind Farm"
SITE_LAT, SITE_LON = 41.6214, -1.8473
SITE_ELEVATION_M = 420.0
SITE_TZ_NAME = "Europe/Madrid"
SITE_TZ = ZoneInfo(SITE_TZ_NAME)
REFERENCE_DENSITY = 1.225
SHEAR_ALPHA = 0.20
WAKE_K = 0.075                 # Park / Jensen wake decay constant, onshore
ROUGHNESS_M = 0.10

# --- Turbine model --------------------------------------------------------- #
MODEL_NAME = "Meridia M136-3.45"
RATED_KW = 3450.0
ROTOR_D = 136.0
HUB_H = 112.0
MAST_H = 100.0
CUT_IN_MS = 3.0
RATED_MS = 11.5
CUT_OUT_MS = 25.0
RESTART_MS = 22.0
RATED_ROTOR_RPM = 12.5
MIN_ROTOR_RPM = 4.8
GEARBOX_RATIO = 113.0
TECHNICAL_MIN_FRACTION = 0.10
GEARBOX_BASE_RISE_K = 17.0
GEARBOX_LOAD_RISE_K = 27.0
GEARBOX_ALARM_C = 75.0
GENERATOR_BASE_RISE_K = 22.0
GENERATOR_LOAD_RISE_K = 70.0

# Warranted power curve anchors (m/s -> kW) at 1.225 kg/m3, and the matching
# thrust coefficient. Intermediate 0.5 m/s bins are linearly interpolated.
POWER_ANCHORS = [(3.0, 40.0), (3.5, 95.0), (4.0, 175.0), (4.5, 290.0), (5.0, 440.0), (5.5, 630.0),
                 (6.0, 860.0), (6.5, 1140.0), (7.0, 1460.0), (7.5, 1830.0), (8.0, 2140.0), (8.5, 2500.0),
                 (9.0, 2830.0), (9.5, 3090.0), (10.0, 3280.0), (10.5, 3400.0), (11.0, 3445.0), (11.5, 3450.0),
                 (25.0, 3450.0)]
CT_ANCHORS = [(3.0, 0.85), (4.0, 0.86), (5.0, 0.85), (6.0, 0.84), (7.0, 0.83), (8.0, 0.80), (9.0, 0.74),
              (10.0, 0.63), (11.0, 0.50), (12.0, 0.38), (13.0, 0.30), (14.0, 0.24), (15.0, 0.20),
              (16.0, 0.17), (18.0, 0.13), (20.0, 0.10), (22.0, 0.08), (25.0, 0.06)]

NOISE_MODES = [("NRO-0", 3450.0, 106.5), ("NRO-1", 2900.0, 104.5),
               ("NRO-2", 2300.0, 102.5), ("NRO-3", 1700.0, 100.0)]

# --- Layout ---------------------------------------------------------------- #
GRID_ROWS = 8                  # row letters A..H, increasing northing
GRID_COLS = 9                  # column numbers 01..09, increasing easting
X_SPACING_M = 952.0            # 7 rotor diameters
Y_SPACING_M = 1224.0           # 9 rotor diameters
WAKE_DIRECTION_STEP_DEG = 2    # direction grid the wake geometry is cached on

# --- Availability states (IEC 61400-26-1 information categories) ----------- #
AVAILABILITY_CATEGORIES = [
    ("FP", "Full Performance", True, False),
    ("PP", "Partial Performance", True, False),
    ("TS", "Technical Standby", True, False),
    ("OES", "Out of Environmental Specification", True, False),
    ("OEL", "Out of Electrical Specification", True, False),
    ("RS", "Requested Shutdown", True, False),
    ("SM", "Scheduled Maintenance", False, True),
    ("FO", "Forced Outage", False, True),
    ("SU", "Suspended", False, True),
    ("IU", "Information Unavailable", True, False),
]

ALARM_CATALOGUE = [
    ("A1001", "Pitch system position deviation", "PITCH", "WARNING"),
    ("A1002", "Rotor ice detection active", "ICE", "ALARM"),
    ("A1003", "Yaw position error sustained", "YAW", "WARNING"),
    ("A1101", "Gearbox oil temperature high - warning", "GEARBOX", "WARNING"),
    ("A1102", "Gearbox oil temperature high - trip", "GEARBOX", "ALARM"),
    ("A1201", "Generator winding temperature high", "GENERATOR", "WARNING"),
    ("A2001", "Active power setpoint received from farm controller", "GRID", "INFO"),
    ("A2002", "Grid operator curtailment instruction active", "GRID", "INFO"),
    ("A3001", "Noise reduced operation mode active", "ENVIRONMENT", "INFO"),
    ("A3002", "Bat protection shutdown active", "ENVIRONMENT", "INFO"),
    ("A3003", "Shadow flicker shutdown active", "ENVIRONMENT", "INFO"),
    ("A4001", "Converter fault - turbine tripped", "CONVERTER", "ALARM"),
    ("A4002", "Nacelle anemometer signal implausible", "SENSOR", "WARNING"),
    ("A5001", "Scheduled maintenance - crew on site", "MAINTENANCE", "INFO"),
    ("A6001", "Wind speed above cut-out", "ENVIRONMENT", "INFO"),
]

# --- Day weather profiles (oldest first) ----------------------------------- #
# direction_deg, wind_mean, wind_amp, temp_mean, temp_amp, rh_mean, label
DAY_PROFILES = [
    (120.0, 6.4, 1.8, -2.5, 2.5, 96.0, "COLD_FRONT"),
    (270.0, 10.2, 2.3, 9.0, 3.0, 72.0, "WESTERLY_GALE"),
    (135.0, 4.4, 1.5, 17.0, 4.0, 58.0, "WARM_CALM"),
    (200.0, 8.4, 2.2, 11.0, 4.0, 68.0, "SOUTHERLY"),
    (240.0, 7.6, 1.6, 10.0, 4.0, 74.0, "SOUTH_WESTERLY"),
    (300.0, 7.8, 2.2, 8.0, 4.0, 70.0, "NORTH_WESTERLY"),
    (90.0, 6.2, 1.8, 10.0, 4.0, 64.0, "EASTERLY"),
]

NIGHT_START_LOCAL = 21
NIGHT_END_LOCAL = 7
BAT_TEMP_ABOVE_C = 13.0
BAT_WIND_BELOW_MS = 6.0
BAT_ACTIVE_MONTHS = [3, 4, 5, 6, 7, 8, 9, 10, 11]
NOISE_SECTOR = (228.0, 252.0)
NOISE_WIND_BAND = (6.0, 11.0)
NOISE_MODE_ID = "NRO-3"

SCENARIOS = ["HEALTHY", "PITCH_MISALIGNMENT", "YAW_MISALIGNMENT", "ICING", "BLADE_DEGRADATION",
             "SENSOR_DRIFT", "GEARBOX_TEMP_RISE", "CURTAILED_GRID", "CURTAILED_NOISE", "CURTAILED_BAT",
             "UNDERPERFORMING_WAKE"]
# Quotas at DEFAULT_COUNT; scaled linearly for other counts. HEALTHY takes the rest.
QUOTAS = {"ICING": 26, "UNDERPERFORMING_WAKE": 46, "BLADE_DEGRADATION": 30, "PITCH_MISALIGNMENT": 34,
          "YAW_MISALIGNMENT": 34, "SENSOR_DRIFT": 28, "GEARBOX_TEMP_RISE": 28}
WAKE_SEED_MIN_EXPOSURE = 0.10     # UNDERPERFORMING_WAKE only on genuinely waked machines
DEGRADATION_MAX_EXPOSURE = 0.04   # BLADE_DEGRADATION only on near-free-stream machines


# =========================================================================== #
# Physics helpers                                                             #
# =========================================================================== #
def interpolate(anchors: list[tuple[float, float]], x: float) -> float:
    if x <= anchors[0][0]:
        return anchors[0][1]
    if x >= anchors[-1][0]:
        return anchors[-1][1]
    for i in range(1, len(anchors)):
        x0, y0 = anchors[i - 1]
        x1, y1 = anchors[i]
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return anchors[-1][1]


def build_power_curve() -> list[dict[str, Any]]:
    """Warranted power curve in 0.5 m/s bins from 0.0 to 25.5 m/s at 1.225 kg/m3."""
    rows = []
    step = 0
    while step <= 51:
        v = step * 0.5
        if v < CUT_IN_MS or v > CUT_OUT_MS:
            power = 0.0
        else:
            power = min(RATED_KW, interpolate(POWER_ANCHORS, v))
        ct = interpolate(CT_ANCHORS, v) if CUT_IN_MS <= v <= CUT_OUT_MS else 0.0
        rows.append({"wind_speed_ms": round(v, 1), "power_kw": round(power, 1),
                     "thrust_coefficient": round(ct, 3)})
        step += 1
    return rows


def curve_power(curve: list[dict[str, Any]], v: float) -> float:
    """Linear interpolation inside the 0.5 m/s binned warranted curve."""
    if v < CUT_IN_MS or v > CUT_OUT_MS:
        return 0.0
    idx = int(v / 0.5)
    if idx >= len(curve) - 1:
        return curve[-1]["power_kw"]
    lo, hi = curve[idx], curve[idx + 1]
    span = hi["wind_speed_ms"] - lo["wind_speed_ms"]
    if span <= 0:
        return lo["power_kw"]
    return lo["power_kw"] + (hi["power_kw"] - lo["power_kw"]) * (v - lo["wind_speed_ms"]) / span


def uncapped_power(curve: list[dict[str, Any]], v: float) -> float:
    """Aerodynamic power before the rated-power cap, so Cp losses above rated are modelled correctly."""
    if v < CUT_IN_MS or v > CUT_OUT_MS:
        return 0.0
    if v <= RATED_MS:
        return curve_power(curve, v)
    return RATED_KW * (v / RATED_MS) ** 3


def curve_ct(curve: list[dict[str, Any]], v: float) -> float:
    if v < CUT_IN_MS or v > CUT_OUT_MS:
        return 0.0
    idx = int(v / 0.5)
    if idx >= len(curve) - 1:
        return curve[-1]["thrust_coefficient"]
    lo, hi = curve[idx], curve[idx + 1]
    span = hi["wind_speed_ms"] - lo["wind_speed_ms"]
    if span <= 0:
        return lo["thrust_coefficient"]
    return lo["thrust_coefficient"] + (hi["thrust_coefficient"] - lo["thrust_coefficient"]) * \
        (v - lo["wind_speed_ms"]) / span


def air_density(temp_c: float, pressure_hpa: float, humidity_pct: float) -> float:
    """IEC 61400-12-1 Annex F moist-air density from measured T, B and relative humidity."""
    temp_k = temp_c + 273.15
    pressure_pa = pressure_hpa * 100.0
    phi = max(0.0, min(1.0, humidity_pct / 100.0))
    vapour_pa = 0.0000205 * math.exp(0.0631846 * temp_k)
    return (1.0 / temp_k) * (pressure_pa / 287.05 - phi * vapour_pa * (1.0 / 287.05 - 1.0 / 461.5))


def normalise_speed(v: float, rho: float) -> float:
    """IEC 61400-12-1 air-density normalisation for a pitch-regulated turbine."""
    return v * (rho / REFERENCE_DENSITY) ** (1.0 / 3.0)


def circle_overlap_fraction(separation: float, wake_radius: float, rotor_radius: float) -> float:
    """Fraction of the rotor disc covered by a wake disc whose centres are `separation` apart."""
    if separation >= wake_radius + rotor_radius:
        return 0.0
    if separation <= abs(wake_radius - rotor_radius):
        return 1.0 if wake_radius >= rotor_radius else (wake_radius ** 2) / (rotor_radius ** 2)
    d = separation
    a1 = math.acos((d * d + rotor_radius ** 2 - wake_radius ** 2) / (2 * d * rotor_radius))
    a2 = math.acos((d * d + wake_radius ** 2 - rotor_radius ** 2) / (2 * d * wake_radius))
    area = rotor_radius ** 2 * (a1 - math.sin(2 * a1) / 2) + wake_radius ** 2 * (a2 - math.sin(2 * a2) / 2)
    return min(1.0, area / (math.pi * rotor_radius ** 2))


def wake_geometry(positions: list[tuple[str, float, float]], theta_deg: float) -> dict[str, float]:
    """Katic (sum-of-squares) aggregation of the speed-independent Park geometry factors."""
    th = math.radians(theta_deg)
    dx, dy = -math.sin(th), -math.cos(th)
    radius = ROTOR_D / 2.0
    out: dict[str, float] = {}
    for i, (tid, xi, yi) in enumerate(positions):
        total = 0.0
        for j, (_, xj, yj) in enumerate(positions):
            if i == j:
                continue
            vx, vy = xi - xj, yi - yj
            downwind = vx * dx + vy * dy
            if downwind <= 1.0:
                continue
            px, py = vx - downwind * dx, vy - downwind * dy
            cross = math.hypot(px, py)
            wake_radius = radius + WAKE_K * downwind
            overlap = circle_overlap_fraction(cross, wake_radius, radius)
            if overlap <= 0.0:
                continue
            factor = overlap / ((1.0 + 2.0 * WAKE_K * downwind / ROTOR_D) ** 2)
            total += factor * factor
        out[tid] = math.sqrt(total)
    return out


def wrap360(angle: float) -> float:
    return angle % 360.0


def wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def local_hour(moment: datetime) -> float:
    loc = moment.astimezone(SITE_TZ)
    return loc.hour + loc.minute / 60.0


def is_night(moment: datetime) -> bool:
    hour = local_hour(moment)
    return hour >= NIGHT_START_LOCAL or hour < NIGHT_END_LOCAL


# =========================================================================== #
# Generation                                                                  #
# =========================================================================== #
def build_layout(n_turbines: int) -> list[dict[str, Any]]:
    rows = []
    for index in range(n_turbines):
        row = index // GRID_COLS
        col = index % GRID_COLS
        rows.append({"turbine_id": f"WTG-{chr(65 + row)}{col + 1:02d}", "row": chr(65 + row), "column": col + 1,
                     "easting_m": round(col * X_SPACING_M, 1), "northing_m": round(row * Y_SPACING_M, 1)})
    return rows


def build_met_mast(rng: random.Random, day_starts: list[datetime]) -> dict[str, list[float]]:
    speed, direction, temp, pressure, humidity, turbulence = [], [], [], [], [], []
    base_pressure = 1013.25 * (1.0 - 2.25577e-5 * SITE_ELEVATION_M) ** 5.25588
    for di, start in enumerate(day_starts):
        dir_mean, wind_mean, wind_amp, temp_mean, temp_amp, rh_mean, _ = DAY_PROFILES[di % len(DAY_PROFILES)]
        drift = rng.uniform(-5.0, 5.0)
        walk = 0.0
        for k in range(INTERVALS_PER_DAY):
            moment = start + timedelta(minutes=INTERVAL_MINUTES * k)
            hour = local_hour(moment)
            cycle = math.sin(2 * math.pi * (hour - 9.0) / 24.0)
            walk = 0.82 * walk + rng.gauss(0.0, 0.42)
            v = max(0.4, wind_mean + wind_amp * cycle + walk)
            t = temp_mean + temp_amp * cycle + rng.gauss(0.0, 0.35)
            rh = max(28.0, min(99.0, rh_mean - 11.0 * cycle + rng.gauss(0.0, 1.6)))
            theta = wrap360(dir_mean + 4.0 * math.sin(k / 20.0) + rng.uniform(-1.4, 1.4))
            ti = max(0.04, min(0.30, 0.11 + 0.9 / max(v, 1.0) * 0.35 + rng.gauss(0.0, 0.012)))
            speed.append(round(v, 2))
            direction.append(round(theta, 1))
            temp.append(round(t, 2))
            pressure.append(round(base_pressure + drift + 2.2 * math.sin(k / 36.0), 2))
            humidity.append(round(rh, 1))
            turbulence.append(round(ti, 3))
    return {"wind_speed_ms": speed, "wind_direction_deg": direction, "air_temperature_c": temp,
            "air_pressure_hpa": pressure, "relative_humidity_pct": humidity, "turbulence_intensity": turbulence}


def build_forecast(rng: random.Random, start: datetime) -> list[dict[str, Any]]:
    """Diurnal forward profile: calm warm nights (bat rule bites), windy afternoons (export cap bites)."""
    rows = []
    base_pressure = 1013.25 * (1.0 - 2.25577e-5 * SITE_ELEVATION_M) ** 5.25588
    for k in range(FORECAST_INTERVALS):
        moment = start + timedelta(minutes=INTERVAL_MINUTES * k)
        hour = local_hour(moment)
        if hour < 6.0:
            v, t = 4.6 + 0.5 * math.sin(hour), 14.6
        elif hour < 10.0:
            frac = (hour - 6.0) / 4.0
            v, t = 5.2 + 6.0 * frac, 14.8 + 4.0 * frac
        elif hour < 18.0:
            v, t = 12.4 + 1.3 * math.sin((hour - 10.0) / 2.6), 18.9
        elif hour < 21.0:
            frac = (hour - 18.0) / 3.0
            v, t = 11.0 - 4.0 * frac, 18.5 - 3.6 * frac
        else:
            v, t = 7.0 + 0.3 * math.sin(hour), 14.4
        v = max(0.5, v + rng.gauss(0.0, 0.22))
        rows.append({"index": k, "ts_utc": iso_utc(moment), "wind_speed_ms": round(v, 2),
                     "wind_direction_deg": round(wrap360(238.0 + 3.0 * math.sin(k / 24.0)), 1),
                     "air_temperature_c": round(t + rng.gauss(0.0, 0.2), 2),
                     "air_pressure_hpa": round(base_pressure + 1.5 * math.sin(k / 40.0), 2),
                     "relative_humidity_pct": round(max(30.0, min(97.0, 74.0 - 1.6 * (t - 14.0))), 1),
                     "is_night": is_night(moment)})
    return rows


def build_price_series(rng: random.Random, start: datetime) -> list[dict[str, Any]]:
    rows = []
    for k in range(FORECAST_INTERVALS):
        moment = start + timedelta(minutes=INTERVAL_MINUTES * k)
        hour = local_hour(moment)
        if 11.0 <= hour < 15.0:                      # midday solar glut -> negative prices
            day_ahead = -34.0 + 22.0 * ((hour - 11.0) / 4.0) + rng.gauss(0.0, 2.0)
        elif 19.0 <= hour < 22.0:
            day_ahead = 128.0 + rng.gauss(0.0, 6.0)
        elif hour < 6.0:
            day_ahead = 58.0 + rng.gauss(0.0, 4.0)
        else:
            day_ahead = 86.0 + rng.gauss(0.0, 7.0)
        balancing = day_ahead + rng.gauss(0.0, 14.0)
        rows.append({"index": k, "ts_utc": iso_utc(moment), "day_ahead_eur_mwh": str(dec(day_ahead)),
                     "balancing_eur_mwh": str(dec(balancing))})
    return rows


def maintenance_history(rng: random.Random, tid: str, anchor: datetime) -> list[dict[str, Any]]:
    rows = []
    for _ in range(rng.randint(1, 3)):
        start = anchor - timedelta(days=rng.randint(20, 700), hours=rng.randint(0, 8))
        hours = rng.choice([4, 6, 8, 10, 16])
        kind = rng.choice(["SCHEDULED_SERVICE", "BLADE_INSPECTION", "GEARBOX_OIL_CHANGE",
                           "PITCH_ACTUATOR_REPLACEMENT", "YAW_BRAKE_SERVICE", "CONVERTER_REPAIR"])
        rows.append({"work_order_id": f"WO-{rng.randint(100000, 999999)}", "turbine_id": tid, "type": kind,
                     "start_utc": iso_utc(start), "end_utc": iso_utc(start + timedelta(hours=hours)),
                     "down_hours": hours,
                     "description": kind.replace("_", " ").capitalize() + " carried out by the service provider."})
    rows.sort(key=lambda r: r["start_utc"])
    return rows


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    max_records = GRID_ROWS * GRID_COLS * HISTORY_DAYS
    if count > max_records:
        raise ValueError(f"at most {max_records} turbine-days ({GRID_ROWS * GRID_COLS} turbines x {HISTORY_DAYS} days)")
    full_turbines = count // HISTORY_DAYS
    remainder = count % HISTORY_DAYS
    n_turbines = min(GRID_ROWS * GRID_COLS, full_turbines + (1 if remainder else 0))

    anchor_day = anchor.replace(hour=0, minute=0, second=0, microsecond=0)
    day_starts = [anchor_day - timedelta(days=HISTORY_DAYS - i) for i in range(HISTORY_DAYS)]
    forecast_start = anchor.replace(minute=(anchor.minute // INTERVAL_MINUTES) * INTERVAL_MINUTES,
                                    second=0, microsecond=0)
    forecast_end = forecast_start + timedelta(minutes=INTERVAL_MINUTES * FORECAST_INTERVALS)

    curve = build_power_curve()
    layout = build_layout(n_turbines)
    positions = [(t["turbine_id"], t["easting_m"], t["northing_m"]) for t in layout]
    mast = build_met_mast(rng, day_starts)

    # Cached Park geometry on a 2-degree direction grid (speed-independent part).
    geometry: dict[int, dict[str, float]] = {}
    for bucket in range(0, 360, WAKE_DIRECTION_STEP_DEG):
        geometry[bucket] = wake_geometry(positions, float(bucket))

    def geom(theta: float) -> dict[str, float]:
        return geometry[int(round(wrap360(theta) / WAKE_DIRECTION_STEP_DEG)) * WAKE_DIRECTION_STEP_DEG % 360]

    # --- turbines ---------------------------------------------------------- #
    feeder_of = {}
    turbines = []
    for item in layout:
        row = item["row"]
        feeder = "FEED-A" if row in "ABC" else ("FEED-B" if row in "DEF" else "FEED-C")
        feeder_of[item["turbine_id"]] = feeder
        turbines.append({
            **item,
            "latitude": round(SITE_LAT + item["northing_m"] / 111_320.0, 6),
            "longitude": round(SITE_LON + item["easting_m"] / (111_320.0 * math.cos(math.radians(SITE_LAT))), 6),
            "ground_elevation_m": round(SITE_ELEVATION_M + rng.uniform(-18.0, 18.0), 1),
            "hub_height_m": HUB_H,
            "feeder_id": feeder,
            "flow_speedup_factor": round(rng.uniform(0.975, 1.028), 4),
            "bat_habitat_zone": row in "GH",
            "commissioning_date": (anchor_day - timedelta(days=rng.randint(900, 1600))).date().isoformat(),
            "cumulative_curtailment_hours": round(rng.uniform(40.0, 320.0), 1),
            "cumulative_stop_starts": rng.randint(180, 1400),
            "maintenance_history": maintenance_history(rng, item["turbine_id"], anchor),
        })
    by_id = {t["turbine_id"]: t for t in turbines}
    noise_turbines = [t["turbine_id"] for t in turbines if t["column"] >= 7]
    bat_turbines = [t["turbine_id"] for t in turbines if t["bat_habitat_zone"]]
    flicker_turbines = [t["turbine_id"] for t in turbines if t["column"] <= 3]

    # --- historical grid curtailment events -------------------------------- #
    grid_events = []
    if HISTORY_DAYS >= 7:
        feeder_b = [t["turbine_id"] for t in turbines if t["feeder_id"] == "FEED-B"]
        feeder_c = [t["turbine_id"] for t in turbines if t["feeder_id"] == "FEED-C"]
        if feeder_b:
            grid_events.append({"event_id": "CUR-H-0001", "type": "GRID_EXPORT_CAP",
                                "start_utc": iso_utc(day_starts[3] + timedelta(hours=11)),
                                "end_utc": iso_utc(day_starts[3] + timedelta(hours=16)),
                                "turbine_ids": feeder_b, "setpoint_kw_per_turbine": 1200.0,
                                "instruction_ref": "TSO-RED-2026-10-114",
                                "reason": "Collector feeder B transformer derating during 132 kV maintenance",
                                "compensation_eur_mwh": "38.00"})
        if feeder_c:
            grid_events.append({"event_id": "CUR-H-0002", "type": "GRID_EXPORT_CAP",
                                "start_utc": iso_utc(day_starts[6] + timedelta(hours=9)),
                                "end_utc": iso_utc(day_starts[6] + timedelta(hours=14, minutes=30)),
                                "turbine_ids": feeder_c, "setpoint_kw_per_turbine": 900.0,
                                "instruction_ref": "TSO-RED-2026-10-131",
                                "reason": "Regional congestion management instruction",
                                "compensation_eur_mwh": "38.00"})
    event_scope: dict[tuple[str, int], dict[str, Any]] = {}
    for event in grid_events:
        start = datetime.fromisoformat(event["start_utc"].replace("Z", "+00:00"))
        day_index = (start.date() - day_starts[0].date()).days
        for tid in event["turbine_ids"]:
            event_scope[(tid, day_index)] = event

    # --- wake exposure per turbine-day (drives seeding bands) -------------- #
    def interval_context(day_index: int, k: int, tid: str) -> dict[str, float]:
        gi = day_index * INTERVALS_PER_DAY + k
        v_mast = mast["wind_speed_ms"][gi]
        theta = mast["wind_direction_deg"][gi]
        temp = mast["air_temperature_c"][gi]
        press = mast["air_pressure_hpa"][gi]
        rh = mast["relative_humidity_pct"][gi]
        rho = air_density(temp, press, rh)
        v_hub = v_mast * (HUB_H / MAST_H) ** SHEAR_ALPHA * by_id[tid]["flow_speedup_factor"]
        v_free_n = normalise_speed(v_hub, rho)
        ct = curve_ct(curve, v_free_n)
        deficit = min(0.95, (1.0 - math.sqrt(max(0.0, 1.0 - ct))) * geom(theta)[tid])
        v_wake_n = normalise_speed(v_hub * (1.0 - deficit), rho)
        return {"v_mast": v_mast, "theta": theta, "temp": temp, "press": press, "rh": rh, "rho": rho,
                "v_hub": v_hub, "v_free_n": v_free_n, "deficit": deficit, "v_wake": v_hub * (1.0 - deficit),
                "v_wake_n": v_wake_n, "p_free": curve_power(curve, v_free_n), "p_wake": curve_power(curve, v_wake_n)}

    exposure: dict[tuple[str, int], float] = {}
    contexts: dict[tuple[str, int], list[dict[str, float]]] = {}
    pairs: list[tuple[str, int]] = []
    for ti, turbine in enumerate(turbines):
        tid = turbine["turbine_id"]
        days = range(HISTORY_DAYS) if ti < full_turbines else range(HISTORY_DAYS - remainder, HISTORY_DAYS)
        for di in days:
            ctxs = [interval_context(di, k, tid) for k in range(INTERVALS_PER_DAY)]
            free = sum(c["p_free"] for c in ctxs)
            waked = sum(c["p_wake"] for c in ctxs)
            exposure[(tid, di)] = (free - waked) / free if free > 0 else 0.0
            contexts[(tid, di)] = ctxs
            pairs.append((tid, di))
    if remainder:
        last = turbines[n_turbines - 1]
        last["commissioning_date"] = day_starts[HISTORY_DAYS - remainder].date().isoformat()
        last["cumulative_stop_starts"] = rng.randint(4, 30)
        last["cumulative_curtailment_hours"] = round(rng.uniform(0.0, 6.0), 1)
        last["maintenance_history"] = []

    # --- scenario seeding --------------------------------------------------- #
    scenario: dict[tuple[str, int], str] = {}
    for key, event in event_scope.items():
        if key in exposure:
            scenario[key] = "CURTAILED_GRID"
    noise_day = 4 if HISTORY_DAYS > 4 else HISTORY_DAYS - 1
    bat_day = 2 if HISTORY_DAYS > 2 else 0
    for tid in noise_turbines:
        key = (tid, noise_day)
        if key in exposure and key not in scenario:
            scenario[key] = "CURTAILED_NOISE"
    for tid in bat_turbines:
        key = (tid, bat_day)
        if key in exposure and key not in scenario:
            scenario[key] = "CURTAILED_BAT"

    scale = count / float(DEFAULT_COUNT)

    def take(pool: list[tuple[str, int]], quota: int) -> list[tuple[str, int]]:
        free_pool = [p for p in pool if p not in scenario]
        free_pool.sort()
        n = min(quota, len(free_pool))
        return rng.sample(free_pool, n) if n else []

    icing_day = 0
    for key in take([p for p in pairs if p[1] == icing_day], max(1, round(QUOTAS["ICING"] * scale))):
        scenario[key] = "ICING"
    for key in take([p for p in pairs if exposure[p] >= WAKE_SEED_MIN_EXPOSURE],
                    max(1, round(QUOTAS["UNDERPERFORMING_WAKE"] * scale))):
        scenario[key] = "UNDERPERFORMING_WAKE"
    for key in take([p for p in pairs if exposure[p] <= DEGRADATION_MAX_EXPOSURE],
                    max(1, round(QUOTAS["BLADE_DEGRADATION"] * scale))):
        scenario[key] = "BLADE_DEGRADATION"
    for name in ("PITCH_MISALIGNMENT", "YAW_MISALIGNMENT", "SENSOR_DRIFT", "GEARBOX_TEMP_RISE"):
        for key in take(pairs, max(1, round(QUOTAS[name] * scale))):
            scenario[key] = name
    for key in pairs:
        scenario.setdefault(key, "HEALTHY")

    # --- SCADA synthesis ---------------------------------------------------- #
    records = []
    outage_eligible = {"HEALTHY", "GEARBOX_TEMP_RISE", "SENSOR_DRIFT", "UNDERPERFORMING_WAKE"}
    for ti, turbine in enumerate(turbines):
        tid = turbine["turbine_id"]
        days = range(HISTORY_DAYS) if ti < full_turbines else range(HISTORY_DAYS - remainder, HISTORY_DAYS)
        for di in days:
            label = scenario[(tid, di)]
            ctxs = contexts[(tid, di)]
            day_start = day_starts[di]
            pitch_offset = rng.uniform(1.3, 3.2) if label == "PITCH_MISALIGNMENT" else 0.0
            yaw_offset = rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 18.0) if label == "YAW_MISALIGNMENT" else 0.0
            ice_factor = rng.uniform(0.45, 0.80) if label == "ICING" else 1.0
            degradation = rng.uniform(0.880, 0.945) if label == "BLADE_DEGRADATION" else 1.0
            deep_wake = rng.uniform(0.890, 0.935) if label == "UNDERPERFORMING_WAKE" else 1.0
            anemometer_bias = rng.choice([-1.0, 1.0]) * rng.uniform(0.60, 1.40) if label == "SENSOR_DRIFT" else 0.0
            gearbox_offset = rng.uniform(9.0, 17.0) if label == "GEARBOX_TEMP_RISE" else 0.0
            event = event_scope.get((tid, di))

            outage: tuple[int, int, str] | None = None
            if label in outage_eligible:
                draw = rng.random()
                if draw < 0.08:
                    start_k = rng.randint(0, INTERVALS_PER_DAY - 20)
                    outage = (start_k, start_k + rng.randint(8, 40), "FO")
                elif draw < 0.13:
                    start_k = rng.randint(36, 90)
                    outage = (start_k, start_k + rng.randint(24, 54), "SM")
            ice_stop: tuple[int, int] | None = None
            if label == "ICING" and rng.random() < 0.55:
                start_k = rng.randint(0, INTERVALS_PER_DAY - 24)
                ice_stop = (start_k, start_k + rng.randint(12, 30))

            channels: dict[str, list[Any]] = {name: [] for name in (
                "nacelle_wind_speed_ms", "wind_direction_deg", "air_temperature_c", "air_pressure_hpa",
                "active_power_kw", "rotor_speed_rpm", "generator_speed_rpm", "pitch_angle_deg",
                "nacelle_position_deg", "gearbox_oil_temp_c", "generator_winding_temp_c", "state",
                "alarm_code", "power_setpoint_kw")}

            for k, ctx in enumerate(ctxs):
                moment = day_start + timedelta(minutes=INTERVAL_MINUTES * k)
                night = is_night(moment)
                v_rotor_n = ctx["v_wake_n"]
                reference = ctx["p_wake"]
                aerodynamic = uncapped_power(curve, v_rotor_n)
                state, alarm, setpoint = "FP", None, None
                factor = 1.0
                yaw_error = rng.gauss(0.0, 2.2)
                yaw_error = max(-6.0, min(6.0, yaw_error))
                pitch = 0.0

                if v_rotor_n > CUT_OUT_MS:
                    state, factor, alarm = "OES", 0.0, "A6001"
                elif v_rotor_n < CUT_IN_MS:
                    state, factor = "TS", 0.0
                else:
                    if label == "PITCH_MISALIGNMENT":
                        pitch = pitch_offset
                        factor = max(0.35, 1.0 - 0.015 * pitch_offset ** 2)
                        if rng.random() < 0.15:
                            alarm = "A1001"
                    elif label == "YAW_MISALIGNMENT":
                        yaw_error = yaw_offset + rng.gauss(0.0, 1.5)
                        factor = max(0.0, math.cos(math.radians(yaw_error))) ** 3
                        if rng.random() < 0.20:
                            alarm = "A1003"
                    elif label == "BLADE_DEGRADATION":
                        factor = max(0.70, degradation - 0.02 * max(0.0, (v_rotor_n - 8.0) / 6.0))
                    elif label == "UNDERPERFORMING_WAKE":
                        factor = deep_wake
                    elif label == "ICING" and ctx["temp"] <= 1.0:
                        state = "PP"
                        factor = ice_factor
                        pitch = rng.uniform(0.0, 3.5)
                        if rng.random() < 0.6:
                            alarm = "A1002"
                    elif label == "SENSOR_DRIFT" and rng.random() < 0.10:
                        alarm = "A4002"
                    if v_rotor_n > RATED_MS:
                        pitch = max(pitch, 1.8 * (v_rotor_n - RATED_MS) ** 0.85)
                power = min(RATED_KW, aerodynamic * factor)

                if event is not None and state not in ("OES", "TS"):
                    start = datetime.fromisoformat(event["start_utc"].replace("Z", "+00:00"))
                    end = datetime.fromisoformat(event["end_utc"].replace("Z", "+00:00"))
                    if start <= moment < end:
                        setpoint = event["setpoint_kw_per_turbine"]
                        if power > setpoint:
                            power = setpoint
                        state, alarm = "OEL", "A2002"
                if (label == "CURTAILED_NOISE" and state not in ("OES", "TS") and night
                        and NOISE_SECTOR[0] <= ctx["theta"] <= NOISE_SECTOR[1]
                        and NOISE_WIND_BAND[0] <= ctx["v_hub"] <= NOISE_WIND_BAND[1]):
                    cap = dict((m[0], m[1]) for m in NOISE_MODES)[NOISE_MODE_ID]
                    setpoint = cap
                    if power > cap:
                        power = cap
                    state, alarm = "RS", "A3001"
                if (label == "CURTAILED_BAT" and state not in ("OES",) and night
                        and moment.month in BAT_ACTIVE_MONTHS and ctx["temp"] >= BAT_TEMP_ABOVE_C
                        and ctx["v_hub"] < BAT_WIND_BELOW_MS):
                    setpoint, power = 0.0, 0.0
                    state, alarm, pitch = "RS", "A3002", 88.0

                if ice_stop and ice_stop[0] <= k < ice_stop[1]:
                    state, power, alarm, pitch, setpoint = "FO", 0.0, "A1002", 88.0, None
                if outage and outage[0] <= k < outage[1]:
                    state = outage[2]
                    power, pitch, setpoint = 0.0, 88.0, None
                    alarm = "A4001" if state == "FO" else "A5001"

                if power > 0.0:
                    power = max(0.0, power * (1.0 + rng.gauss(0.0, 0.018)))
                    power = min(power, RATED_KW * 1.02 if setpoint is None else setpoint)
                load = power / RATED_KW
                if power <= 0.0:
                    rotor_rpm = 0.0
                    pitch = max(pitch, 88.0) if state in ("FO", "SM", "SU") or setpoint == 0.0 else pitch
                else:
                    rotor_rpm = min(RATED_ROTOR_RPM, max(MIN_ROTOR_RPM, RATED_ROTOR_RPM * load ** 0.33))
                    if setpoint is not None and reference > setpoint > 0:
                        pitch = max(pitch, 2.0 + 11.0 * (1.0 - setpoint / max(reference, 1.0)))
                oil = ctx["temp"] + GEARBOX_BASE_RISE_K * (1.0 if power > 0 else 0.45) + \
                    GEARBOX_LOAD_RISE_K * load + gearbox_offset + rng.gauss(0.0, 0.8)
                winding = ctx["temp"] + GENERATOR_BASE_RISE_K * (1.0 if power > 0 else 0.3) + \
                    GENERATOR_LOAD_RISE_K * load + rng.gauss(0.0, 1.2)
                if alarm is None and oil > GEARBOX_ALARM_C:
                    alarm = "A1101"

                channels["nacelle_wind_speed_ms"].append(round(max(0.0, ctx["v_wake"] + anemometer_bias
                                                                   + rng.gauss(0.0, 0.22)), 2))
                channels["wind_direction_deg"].append(round(wrap360(ctx["theta"] + rng.gauss(0.0, 1.1)), 1))
                channels["air_temperature_c"].append(round(ctx["temp"] + rng.gauss(0.0, 0.15), 2))
                channels["air_pressure_hpa"].append(round(ctx["press"], 2))
                channels["active_power_kw"].append(round(power, 1))
                channels["rotor_speed_rpm"].append(round(rotor_rpm, 2))
                channels["generator_speed_rpm"].append(round(rotor_rpm * GEARBOX_RATIO, 1))
                channels["pitch_angle_deg"].append(round(min(90.0, max(-1.0, pitch)), 2))
                channels["nacelle_position_deg"].append(round(wrap360(ctx["theta"] - yaw_error), 1))
                channels["gearbox_oil_temp_c"].append(round(oil, 2))
                channels["generator_winding_temp_c"].append(round(winding, 2))
                channels["state"].append(state)
                channels["alarm_code"].append(alarm)
                channels["power_setpoint_kw"].append(None if setpoint is None else round(setpoint, 1))

            records.append({
                "record_id": f"TD-{len(records) + 1:05d}",
                "turbine_id": tid,
                "operating_date": day_start.date().isoformat(),
                "day_index": di,
                "mast_offset_index": di * INTERVALS_PER_DAY,
                "interval_minutes": INTERVAL_MINUTES,
                "intervals": INTERVALS_PER_DAY,
                "scada": channels,
                "synthetic_scenario": label,
            })
            if len(records) >= count:
                break
        if len(records) >= count:
            break

    # --- forward-looking market and constraint sections -------------------- #
    forecast = build_forecast(rng, forecast_start)
    prices = build_price_series(rng, forecast_start)
    negative = [p for p in prices if Decimal(p["day_ahead_eur_mwh"]) < 0]
    dispatch = [{
        "instruction_id": "TSO-RED-2026-10-204", "issued_by": "Transmission system operator (illustrative)",
        "type": "EXPORT_CAP",
        "start_utc": iso_utc(forecast_start + timedelta(hours=12)),
        "end_utc": iso_utc(forecast_start + timedelta(hours=17)),
        "cap_kw": 160000.0, "compensation_eur_mwh": "45.00",
        "reason": "Regional transmission congestion; farm-level active power cap."}]

    flicker_windows = []
    for offset_days in (0, 1):
        base = (forecast_start + timedelta(days=offset_days)).astimezone(SITE_TZ).replace(
            hour=7, minute=40, second=0, microsecond=0)
        evening = base.replace(hour=18, minute=10)
        for window_start, minutes in ((base, 40), (evening, 35)):
            start_utc = window_start.astimezone(timezone.utc)
            if forecast_start <= start_utc < forecast_end:
                flicker_windows.append({"start_utc": iso_utc(start_utc),
                                        "end_utc": iso_utc(start_utc + timedelta(minutes=minutes))})

    constraints = {
        "noise_receptors": [{
            "receptor_id": "NR-01", "name": "Casa del Molino (dwelling, illustrative)",
            "bearing_deg_from_farm": 60.0, "distance_m": 1150.0,
            "night_limit_db_a": 40.0, "day_limit_db_a": 45.0,
            "wind_sector_from_deg": NOISE_SECTOR[0], "wind_sector_to_deg": NOISE_SECTOR[1],
            "wind_speed_from_ms": NOISE_WIND_BAND[0], "wind_speed_to_ms": NOISE_WIND_BAND[1],
            "night_start_local": f"{NIGHT_START_LOCAL:02d}:00", "night_end_local": f"{NIGHT_END_LOCAL:02d}:00",
            "required_noise_mode": NOISE_MODE_ID, "affected_turbine_ids": noise_turbines},
            {
            "receptor_id": "NR-02", "name": "Mas de la Sierra (dwelling, illustrative)",
            "bearing_deg_from_farm": 300.0, "distance_m": 1480.0,
            "night_limit_db_a": 40.0, "day_limit_db_a": 45.0,
            "wind_sector_from_deg": 108.0, "wind_sector_to_deg": 132.0,
            "wind_speed_from_ms": 6.0, "wind_speed_to_ms": 11.0,
            "night_start_local": f"{NIGHT_START_LOCAL:02d}:00", "night_end_local": f"{NIGHT_END_LOCAL:02d}:00",
            "required_noise_mode": "NRO-2",
            "affected_turbine_ids": [t["turbine_id"] for t in turbines if t["column"] <= 2]}],
        "shadow_flicker_receptors": [{
            "receptor_id": "SF-01", "name": "Venta Nueva (dwelling, illustrative)",
            "bearing_deg_from_farm": 255.0, "distance_m": 840.0,
            "annual_limit_minutes": 1800, "daily_limit_minutes": 30,
            "affected_turbine_ids": flicker_turbines, "windows": flicker_windows}],
        "bat_protection": {
            "rule_id": "BAT-2026-01", "authority": "Regional environmental authority (illustrative)",
            "active_months": BAT_ACTIVE_MONTHS,
            "night_start_local": f"{NIGHT_START_LOCAL:02d}:00", "night_end_local": f"{NIGHT_END_LOCAL:02d}:00",
            "temperature_above_c": BAT_TEMP_ABOVE_C, "wind_speed_below_ms": BAT_WIND_BELOW_MS,
            "affected_turbine_ids": bat_turbines,
            "note": "Feathered shutdown above the temperature threshold and below the wind threshold at night."},
    }

    return {
        "site": {"site_id": SITE_ID, "name": SITE_NAME, "country": "ES (fictional location)",
                 "latitude": SITE_LAT, "longitude": SITE_LON, "elevation_m": SITE_ELEVATION_M,
                 "timezone": SITE_TZ_NAME, "reference_air_density_kgm3": REFERENCE_DENSITY,
                 "annual_mean_air_density_kgm3": 1.163, "wind_shear_exponent": SHEAR_ALPHA,
                 "surface_roughness_length_m": ROUGHNESS_M, "wake_decay_constant": WAKE_K,
                 "turbine_count": n_turbines, "installed_capacity_kw": round(n_turbines * RATED_KW, 1),
                 "grid_x_spacing_m": X_SPACING_M, "grid_y_spacing_m": Y_SPACING_M},
        "turbine_model": {
            "model": MODEL_NAME, "manufacturer": "Meridia Windpower (fictional)",
            "rated_power_kw": RATED_KW, "rotor_diameter_m": ROTOR_D, "hub_height_m": HUB_H,
            "swept_area_m2": round(math.pi * (ROTOR_D / 2) ** 2, 1),
            "cut_in_wind_speed_ms": CUT_IN_MS, "rated_wind_speed_ms": RATED_MS,
            "cut_out_wind_speed_ms": CUT_OUT_MS, "restart_wind_speed_ms": RESTART_MS,
            "rated_rotor_speed_rpm": RATED_ROTOR_RPM, "min_rotor_speed_rpm": MIN_ROTOR_RPM,
            "gearbox_ratio": GEARBOX_RATIO, "technical_min_fraction": TECHNICAL_MIN_FRACTION,
            "power_curve_reference_density_kgm3": REFERENCE_DENSITY,
            "power_curve_standard": "IEC 61400-12-1 (warranted curve, 0.5 m/s bins)",
            "power_curve": curve,
            "noise_modes": [{"mode_id": m[0], "max_power_kw": m[1], "sound_power_level_db_a": m[2]}
                            for m in NOISE_MODES],
            "gearbox_thermal_model": {"base_rise_k": GEARBOX_BASE_RISE_K, "load_rise_k": GEARBOX_LOAD_RISE_K,
                                      "alarm_threshold_c": GEARBOX_ALARM_C},
            "generator_thermal_model": {"base_rise_k": GENERATOR_BASE_RISE_K,
                                        "load_rise_k": GENERATOR_LOAD_RISE_K}},
        "turbines": turbines,
        "warranty": {
            "contract_id": "WTG-OM-2024-ALTAMESA", "service_provider": "Meridia Service Iberia (fictional)",
            "availability_guarantee_pct": 97.0,
            "basis": "ENERGY_BASED_IEC_61400_26_2",
            "measurement_period": "CONTRACT_YEAR",
            "liquidated_damages_eur_per_mwh": "65.00",
            "bonus_threshold_pct": 98.5, "bonus_eur_per_mwh": "20.00",
            "excluded_loss_categories": ["GRID_CURTAILMENT", "ENVIRONMENTAL_CURTAILMENT", "ICING", "WAKE"],
            "power_curve_warranty": {"standard": "IEC 61400-12-1", "guaranteed_fraction_of_warranted_aep": 0.95,
                                     "measurement_sector_deg": [200.0, 320.0]},
            "note": "ILLUSTRATIVE commercial terms for a synthetic dataset; not a real contract."},
        "met_mast": {
            "mast_id": "MM-01", "height_m": MAST_H, "easting_m": -620.0, "northing_m": 3100.0,
            "latitude": round(SITE_LAT + 3100.0 / 111_320.0, 6),
            "longitude": round(SITE_LON - 620.0 / (111_320.0 * math.cos(math.radians(SITE_LAT))), 6),
            "interval_minutes": INTERVAL_MINUTES, "start_utc": iso_utc(day_starts[0]),
            "intervals": HISTORY_DAYS * INTERVALS_PER_DAY,
            "calibration": "IEC 61400-12-1 class 1 cup anemometer, MEASNET calibrated (illustrative)",
            "series": mast},
        "grid_connection": {
            "point_of_connection_id": "POC-ALTAMESA-132", "network_operator": "Red Altamesa (fictional)",
            "voltage_kv": 132.0, "export_limit_kw": 220000.0, "import_limit_kw": 6000.0,
            "ramp_rate_limit_kw_per_min": 24000.0,
            "power_factor_range": [-0.95, 0.95],
            "settlement_interval_minutes": 15,
            "note": "Export limit below installed capacity; the farm is deliberately over-planted."},
        "market": {
            "currency": "EUR", "price_basis": "DAY_AHEAD_ILLUSTRATIVE",
            "interval_minutes": INTERVAL_MINUTES,
            "start_utc": iso_utc(forecast_start), "intervals": FORECAST_INTERVALS,
            "negative_price_interval_count": len(negative),
            "price_series": prices,
            "dispatch_instructions": dispatch,
            "note": "ILLUSTRATIVE prices and compensation rates; not market data."},
        "constraints": constraints,
        "curtailment_history": grid_events,
        "wind_forecast": {"issued_utc": iso_utc(forecast_start), "interval_minutes": INTERVAL_MINUTES,
                          "horizon_intervals": FORECAST_INTERVALS, "reference_height_m": MAST_H,
                          "intervals": forecast},
        "availability_categories": [{"code": c[0], "name": c[1], "counts_as_available": c[2],
                                     "supplier_scope_downtime": c[3],
                                     "standard": "IEC 61400-26-1"} for c in AVAILABILITY_CATEGORIES],
        "alarm_catalogue": [{"code": a[0], "description": a[1], "subsystem": a[2], "severity": a[3]}
                            for a in ALARM_CATALOGUE],
        "turbine_days": records,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, series lengths, physical ranges."""
    turbine_ids = set()
    for turbine in body["turbines"]:
        if turbine["turbine_id"] in turbine_ids:
            raise AssertionError(f"duplicate turbine {turbine['turbine_id']}")
        turbine_ids.add(turbine["turbine_id"])
        if not 0.9 <= turbine["flow_speedup_factor"] <= 1.1:
            raise AssertionError(f"{turbine['turbine_id']}: implausible speed-up factor")
    mast = body["met_mast"]["series"]
    expected = body["met_mast"]["intervals"]
    for name, values in mast.items():
        if len(values) != expected:
            raise AssertionError(f"met mast channel {name} has {len(values)} of {expected} intervals")
    states = {c["code"] for c in body["availability_categories"]}
    alarms = {a["code"] for a in body["alarm_catalogue"]}
    seen = set()
    for record in body["turbine_days"]:
        if record["record_id"] in seen:
            raise AssertionError(f"duplicate record {record['record_id']}")
        seen.add(record["record_id"])
        if record["turbine_id"] not in turbine_ids:
            raise AssertionError(f"{record['record_id']}: unknown turbine {record['turbine_id']}")
        if record["mast_offset_index"] + record["intervals"] > expected:
            raise AssertionError(f"{record['record_id']}: mast offset out of range")
        for name, values in record["scada"].items():
            if len(values) != record["intervals"]:
                raise AssertionError(f"{record['record_id']}/{name}: {len(values)} of {record['intervals']}")
        for value in record["scada"]["active_power_kw"]:
            if value < 0 or value > RATED_KW * 1.05:
                raise AssertionError(f"{record['record_id']}: active power {value} out of range")
        for code in record["scada"]["state"]:
            if code not in states:
                raise AssertionError(f"{record['record_id']}: unknown state {code}")
        for code in record["scada"]["alarm_code"]:
            if code is not None and code not in alarms:
                raise AssertionError(f"{record['record_id']}: unknown alarm {code}")
        if record["synthetic_scenario"] not in SCENARIOS:
            raise AssertionError(f"{record['record_id']}: unknown scenario")
    for event in body["curtailment_history"]:
        for tid in event["turbine_ids"]:
            if tid not in turbine_ids:
                raise AssertionError(f"{event['event_id']}: unknown turbine {tid}")
    for receptor in body["constraints"]["noise_receptors"]:
        for tid in receptor["affected_turbine_ids"]:
            if tid not in turbine_ids:
                raise AssertionError(f"{receptor['receptor_id']}: unknown turbine {tid}")
    if len(body["wind_forecast"]["intervals"]) != body["wind_forecast"]["horizon_intervals"]:
        raise AssertionError("wind forecast length mismatch")
    if len(body["market"]["price_series"]) != body["market"]["intervals"]:
        raise AssertionError("price series length mismatch")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "wind_turbines", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["turbine_days"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "history_days": HISTORY_DAYS, "interval_minutes": INTERVAL_MINUTES,
                         "record_grain": "turbine-day (144 ten-minute SCADA intervals)",
                         "units": "wind speed m/s, power kW, energy MWh, temperature degC, pressure hPa, "
                                  "angles degrees, money EUR",
                         "notes": "Synthetic wind farm; fictional site, turbine model, prices and warranty terms. "
                                  "All commercial figures are illustrative."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    energy = 0.0
    for record in payload["turbine_days"]:
        counts[record["synthetic_scenario"]] = counts.get(record["synthetic_scenario"], 0) + 1
        energy += sum(record["scada"]["active_power_kw"]) * INTERVAL_HOURS / 1000.0
    hours = len(payload["turbine_days"]) * 24.0
    capacity_factor = energy / (hours * RATED_KW / 1000.0) if hours else 0.0
    return [f"scenarios: {dict(sorted(counts.items()))}",
            f"turbines={payload['site']['turbine_count']} turbine-days={len(payload['turbine_days'])} "
            f"energy={energy:,.0f} MWh capacity_factor={capacity_factor:.3f}",
            f"negative-price intervals={payload['market']['negative_price_interval_count']} "
            f"grid events={len(payload['curtailment_history'])}"]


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
