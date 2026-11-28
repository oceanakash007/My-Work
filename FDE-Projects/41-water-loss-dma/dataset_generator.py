#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``water_network.json`` for the Water Loss & District Metered Area
Balance service.

Sections
--------
* ``utility``: operator identity, as-of date, service-pressure standard, the
  night-use allowance basis and the system-wide analysis defaults.
* ``districts``: the 24 district metered areas. Connection counts by category,
  mains length, pipe cohorts (material, decade, length, condition), the
  length-weighted FAVAD ``N1`` exponent, private-pipe length ``Lp`` for the
  UARL formula, ground conditions, the minimum service pressure, legitimate
  night use, the data-handling error rate, the enforcement estimate of
  unauthorised consumption, the rate of rise of unreported leakage and the
  controlling PRV. Carries ``synthetic_scenario`` ground truth.
* ``dma_days``: **the 500 records**. One district-day each, covering the 21
  days before the anchor. Each holds its inlet and outlet flow meters (a
  96-point 15-minute series in litres/second for the most recent 14 days,
  daily volumes for all of them), 96-point average-zone-point and
  critical-point pressure series, billed and unbilled authorised consumption
  for the day, weather, telemetry completeness and the scenario label.
  Four districts have a logger installed one day later than the rest, so the
  grid is 24 x 21 - 4 = 500 district-days.
* ``meter_register``: the customer meter register rolled up by district,
  customer category, meter class and age cohort, with the annual billed
  volume and the under-registration percentage of each cohort.
* ``prvs``: pressure-reducing valves with type, current set point and the
  controllable range.
* ``known_leaks``: reported leaks with their awareness / location / repair
  run-time components, estimated flow, repair cost and repair history.
* ``crews``: the field roster with skills, shift windows, hourly cost and
  leave dates.
* ``interventions``: the intervention catalogue (cost model, duration,
  required skill, night-only flag and typical find rate).
* ``economics``: retail tariffs by category, the marginal (variable) cost of
  water and repair costs by leak type.
* ``water_balance_last_year``: the utility's own IWA/AWWA M36 annual water
  balance for the previous year, in megalitres.

Seeded scenarios (``synthetic_scenario``): CLEAN, BURST_OVERNIGHT,
GRADUAL_LEAK, METER_UNDER_REGISTRATION, DATA_GAP, THEFT_UNBILLED,
PRESSURE_TRANSIENT, SEASONAL_DEMAND, REPAIRED_LEAK, SENSOR_DRIFT
(ground truth for tests).

Deterministic for a given seed and anchor. Standard library only. All
utilities, districts, people and meters are fictional.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "water_network.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 41_2026
SCHEMA_VERSION = "1.0.0"

HISTORY_DAYS = 21                 # daily balance records per district
SERIES_DAYS = 14                  # most recent days carrying the 15-minute series
INTERVALS_PER_DAY = 96            # 15-minute logging
INTERVAL_HOURS = 0.25
LPS_TO_M3_PER_INTERVAL = 0.9      # 1 L/s for 900 s = 900 L = 0.9 m3
LPS_TO_M3_PER_DAY = 86.4          # 1 L/s sustained for a day
SHORT_LOG_DISTRICTS = (5, 11, 17, 23)   # loggers commissioned one day later

# name, region, seeded scenario
DISTRICT_SPECS = [
    ("Ashford Gate", "NORTH", "CLEAN"),
    ("Barnwell Hill", "NORTH", "BURST_OVERNIGHT"),
    ("Cedar Vale", "NORTH", "GRADUAL_LEAK"),
    ("Downing Marsh", "NORTH", "CLEAN"),
    ("Elmsworth", "EAST", "METER_UNDER_REGISTRATION"),
    ("Fernbrook", "EAST", "DATA_GAP"),
    ("Granby Field", "EAST", "CLEAN"),
    ("Harlow Reach", "EAST", "THEFT_UNBILLED"),
    ("Inglewood", "SOUTH", "PRESSURE_TRANSIENT"),
    ("Juniper Cross", "SOUTH", "SEASONAL_DEMAND"),
    ("Kestrel Park", "SOUTH", "CLEAN"),
    ("Linden Quay", "SOUTH", "REPAIRED_LEAK"),
    ("Marsden Rise", "WEST", "SENSOR_DRIFT"),
    ("Northolt Bank", "WEST", "BURST_OVERNIGHT"),
    ("Oakmere", "WEST", "CLEAN"),
    ("Pennington", "WEST", "GRADUAL_LEAK"),
    ("Quarry Bridge", "CENTRAL", "METER_UNDER_REGISTRATION"),
    ("Redhill Common", "CENTRAL", "DATA_GAP"),
    ("Saltwood", "CENTRAL", "THEFT_UNBILLED"),
    ("Thornbury", "CENTRAL", "CLEAN"),
    ("Underhill", "COASTAL", "PRESSURE_TRANSIENT"),
    ("Vauxhall Reach", "COASTAL", "SEASONAL_DEMAND"),
    ("Wexford Dene", "COASTAL", "BURST_OVERNIGHT"),
    ("Yarrow Bay", "COASTAL", "GRADUAL_LEAK"),
]

# material -> (FAVAD N1 exponent, burst rate factor, decades in service)
# N1 = 0.5 for bursts through fixed-area openings in rigid (metallic) mains and
# up to 1.5 for background leakage through flexible plastic mains.
MATERIALS = {
    "CAST_IRON": (0.50, 1.55),
    "DUCTILE_IRON": (0.50, 0.85),
    "STEEL": (0.52, 1.10),
    "ASBESTOS_CEMENT": (0.70, 1.35),
    "PVC": (1.20, 0.75),
    "HDPE": (1.50, 0.55),
}
SOILS = ["CLAY", "SAND", "CHALK", "PEAT", "MADE_GROUND"]
CORROSIVITY = ["LOW", "MEDIUM", "HIGH"]
TRAFFIC = ["LIGHT", "MEDIUM", "HEAVY"]

# meter class -> (base under-registration at age 0, extra per year of age)
METER_CLASSES = {
    "CLASS_A": (0.055, 0.0040),
    "CLASS_B": (0.026, 0.0028),
    "CLASS_C": (0.012, 0.0018),
    "R160": (0.006, 0.0012),
    "R400": (0.004, 0.0009),
}
OLD_CLASSES = ["CLASS_A", "CLASS_B"]
NEW_CLASSES = ["CLASS_C", "R160", "R400"]

LEAK_TYPES = {
    # type -> (typical flow L/s low, high, repair cost low, high, surface visible probability)
    "MAIN_BREAK": (3.5, 11.0, 4200, 9800, 0.80),
    "SERVICE_CONNECTION": (0.4, 2.2, 950, 2400, 0.45),
    "HYDRANT": (0.6, 3.0, 700, 1900, 0.70),
    "VALVE_CHAMBER": (0.3, 1.6, 600, 1500, 0.30),
    "METER_CHAMBER": (0.15, 0.9, 420, 1100, 0.25),
}

CREW_SPECS = [
    ("CREW-01", "Night Flow Team North", "NORTH", "NIGHT", ["STEP_TESTING", "NIGHT_FLOW", "CORRELATION"], 86.0),
    ("CREW-02", "Night Flow Team South", "SOUTH", "NIGHT", ["STEP_TESTING", "NIGHT_FLOW", "ACOUSTIC"], 84.0),
    ("CREW-03", "Leak Detection East", "EAST", "NIGHT", ["NIGHT_FLOW", "CORRELATION", "ACOUSTIC"], 79.0),
    ("CREW-04", "Leak Detection West", "WEST", "DAY", ["CORRELATION", "ACOUSTIC", "PRV_SETTING"], 77.0),
    ("CREW-05", "Mains Repair Gang A", "CENTRAL", "DAY", ["REPAIR", "PRV_SETTING"], 96.0),
    ("CREW-06", "Mains Repair Gang B", "COASTAL", "DAY", ["REPAIR"], 94.0),
    ("CREW-07", "Pressure Management Unit", "CENTRAL", "DAY", ["PRV_SETTING", "CORRELATION"], 88.0),
    ("CREW-08", "Remote Sensing Analysts", "CENTRAL", "DAY", ["SATELLITE_ANALYSIS", "ACOUSTIC"], 72.0),
]

# code -> (skill, crew hours, night only, fixed cost, cost per km of mains,
#          cost per km2 of area, fraction of the unreported pool located)
INTERVENTION_SPECS = [
    ("STEP_TEST", "STEP_TESTING", 5.0, True, 900.0, 120.0, 0.0, 0.70),
    ("NIGHT_FLOW_SWEEP", "NIGHT_FLOW", 3.0, True, 450.0, 40.0, 0.0, 0.45),
    ("CORRELATOR_SURVEY", "CORRELATION", 6.0, False, 700.0, 180.0, 0.0, 0.65),
    ("ACOUSTIC_SURVEY", "ACOUSTIC", 8.0, False, 500.0, 150.0, 0.0, 0.58),
    ("SATELLITE_SURVEY", "SATELLITE_ANALYSIS", 2.0, False, 2400.0, 0.0, 180.0, 0.40),
    ("PRESSURE_MANAGEMENT", "PRV_SETTING", 3.0, False, 1150.0, 0.0, 0.0, 0.0),
    ("DIRECT_REPAIR", "REPAIR", 4.5, False, 0.0, 0.0, 0.0, 1.0),
]

TARIFFS = {"HOUSEHOLD": 2.14, "COMMERCIAL": 2.78, "INDUSTRIAL": 2.36}
MARGINAL_COST_PER_M3 = 0.46       # variable production cost: power, chemicals, abstraction charge


def _shape(base: float, peaks: list[tuple[float, float, float]]) -> list[float]:
    """A 96-point diurnal profile, normalised to a mean of 1.0."""
    values = []
    for i in range(INTERVALS_PER_DAY):
        hour = i * INTERVAL_HOURS
        total = base
        for amplitude, centre, width in peaks:
            gap = abs(hour - centre)
            gap = min(gap, 24.0 - gap)
            total += amplitude * math.exp(-(gap * gap) / (2 * width * width))
        values.append(total)
    mean = sum(values) / len(values)
    return [v / mean for v in values]


HOUSEHOLD_SHAPE = _shape(0.070, [(1.75, 7.8, 1.5), (0.60, 12.5, 1.8), (1.35, 19.3, 2.1)])
COMMERCIAL_SHAPE = _shape(0.160, [(1.40, 10.5, 3.2), (0.60, 15.0, 2.5)])
INDUSTRIAL_SHAPE = _shape(0.550, [(0.90, 12.0, 4.5)])
MUNICIPAL_SHAPE = _shape(0.120, [(1.30, 9.5, 2.6), (0.80, 14.5, 2.6)])
EXPORT_SHAPE = _shape(0.320, [(1.10, 8.5, 2.4), (0.95, 19.0, 2.6)])
DOW_FACTOR = [1.00, 0.99, 0.99, 1.00, 1.03, 1.06, 1.03]   # Monday .. Sunday


def _uarl_litres_day(mains_km: float, connections: int, private_km: float, pressure_m: float) -> float:
    """Unavoidable Annual Real Losses, Lambert et al. (1999) / IWA Water Loss Task Force.

    ``UARL = (18 * Lm + 0.8 * Nc + 25 * Lp) * P`` litres/day, with Lm and Lp in
    kilometres and P the average operating pressure in metres of head.
    """
    return (18.0 * mains_km + 0.8 * connections + 25.0 * private_km) * pressure_m


def _temperature_series(rng: random.Random) -> list[float]:
    """A wiggly 21-day mean-temperature series with a genuine mid-window dip."""
    pattern = [16.5, 17.8, 19.4, 20.1, 18.2, 16.9, 17.4, 19.8, 22.3, 24.1, 23.0,
               20.4, 18.1, 19.6, 22.8, 25.4, 26.9, 25.1, 22.0, 24.6, 27.3]
    return [round(v + rng.uniform(-0.6, 0.6), 1) for v in pattern[:HISTORY_DAYS]]


def _build_district(rng: random.Random, index: int, name: str, region: str, scenario: str,
                    as_of: date) -> dict[str, Any]:
    did = f"DMA-{index + 1:02d}"
    households = rng.randint(620, 3200)
    commercial = max(6, int(households * rng.uniform(0.02, 0.09)))
    industrial = rng.randint(0, 12)
    connections = households + commercial + industrial
    mains_km = round(connections / rng.uniform(55.0, 95.0) + rng.uniform(1.5, 6.0), 2)
    area_km2 = round(mains_km / rng.uniform(2.2, 4.8), 2)
    property_line_m = rng.choice([6.0, 7.5, 9.0, 11.0, 13.0])
    private_km = round(connections * property_line_m / 1000.0, 3)

    remaining = mains_km
    cohorts = []
    names = rng.sample(list(MATERIALS), rng.randint(3, 4))
    for pos, material in enumerate(names):
        share = remaining if pos == len(names) - 1 else round(remaining * rng.uniform(0.2, 0.55), 2)
        share = max(0.3, min(share, remaining))
        remaining = round(remaining - share, 2)
        decade = rng.choice([1930, 1950, 1960, 1970, 1980, 1990, 2000, 2010])
        if material in ("PVC", "HDPE"):
            decade = max(decade, 1980)
        if material == "ASBESTOS_CEMENT":
            decade = min(decade, 1970)
        age = as_of.year - (decade + 5)
        cohorts.append({"material": material, "installed_decade": decade, "length_km": round(share, 2),
                        "mean_age_years": age, "condition_grade": min(5, max(1, int(age / 22) + rng.randint(0, 1)))})
    total_cohort = sum(c["length_km"] for c in cohorts)
    mains_km = round(total_cohort, 2)

    n1 = round(sum(MATERIALS[c["material"]][0] * c["length_km"] for c in cohorts) / total_cohort, 3)
    burst_factor = sum(MATERIALS[c["material"]][1] * c["length_km"] for c in cohorts) / total_cohort
    condition = sum(c["condition_grade"] * c["length_km"] for c in cohorts) / total_cohort

    soil = rng.choice(SOILS)
    corrosivity = rng.choice(CORROSIVITY)
    ground_factor = {"LOW": 0.85, "MEDIUM": 1.0, "HIGH": 1.25}[corrosivity] * \
        (1.18 if soil in ("CLAY", "MADE_GROUND") else 1.0)

    headloss_peak = round(rng.uniform(3.5, 11.0), 2)
    cp_offset = round(rng.uniform(7.0, 20.0), 2)
    cp_headloss = round(rng.uniform(2.5, 8.5), 2)
    min_service = 15.0
    # The zone is designed so that the critical point keeps a margin above the
    # service-pressure standard at peak hour; the margin sets how much head a
    # pressure-management scheme can give back.
    margin = rng.uniform(2.5, 21.0)
    azp_static = round(min_service + cp_offset + headloss_peak + cp_headloss + margin, 1)
    cp_min_steady = round(azp_static - headloss_peak - cp_offset - cp_headloss, 2)

    household_m3 = round(households * rng.uniform(0.33, 0.47), 2)
    commercial_m3 = round(commercial * rng.uniform(2.1, 5.4), 2)
    industrial_m3 = round(industrial * rng.uniform(18.0, 62.0), 2)
    municipal_m3 = round((household_m3 + commercial_m3) * rng.uniform(0.002, 0.006), 3)
    flushing_m3 = round((household_m3 + commercial_m3) * rng.uniform(0.003, 0.008), 3)
    export_m3 = round(rng.uniform(120.0, 900.0), 1) if rng.random() < 0.28 else 0.0

    data_error_rate = round(rng.uniform(0.0020, 0.0060), 5)
    unauth_fraction = rng.uniform(0.0028, 0.0048)
    if scenario == "THEFT_UNBILLED":
        unauth_fraction = rng.uniform(0.045, 0.085)

    target_ili = {
        "CLEAN": rng.uniform(1.2, 2.4),
    }.get(scenario, rng.uniform(1.3, 3.6)) * (0.85 + 0.15 * condition / 3.0) * (0.9 + 0.2 * burst_factor / 1.2)
    target_ili = round(max(1.05, min(target_ili, 6.5)), 3)

    rate_of_rise = round(mains_km * (0.62 + 0.22 * condition) * ground_factor, 2)

    return {
        "district_id": did,
        "name": f"{name} DMA",
        "region": region,
        "household_connections": households,
        "commercial_connections": commercial,
        "industrial_connections": industrial,
        "connections_total": connections,
        "mains_length_km": mains_km,
        "connection_density_per_km": round(connections / mains_km, 1),
        "average_property_line_length_m": property_line_m,
        "private_pipe_length_km": private_km,
        "area_km2": area_km2,
        "pipe_cohorts": cohorts,
        "n1_exponent": n1,
        "mean_condition_grade": round(condition, 2),
        "ground_conditions": {
            "soil_type": soil,
            "corrosivity": corrosivity,
            "water_table": rng.choice(["SHALLOW", "MODERATE", "DEEP"]),
            "traffic_loading": rng.choice(TRAFFIC),
            "ground_movement_risk": "HIGH" if soil in ("CLAY", "PEAT") else rng.choice(["LOW", "MEDIUM"]),
        },
        "minimum_service_pressure_m": min_service,
        "average_zone_point_static_head_m": azp_static,
        "critical_point_static_offset_m": cp_offset,
        "data_handling_error_rate": data_error_rate,
        "rate_of_rise_m3_per_day_per_year": rate_of_rise,
        "logger_installed_date": (as_of - timedelta(days=HISTORY_DAYS - (1 if index in SHORT_LOG_DISTRICTS else 0))).isoformat(),
        "synthetic_scenario": scenario,
        "_household_m3": household_m3,
        "_commercial_m3": commercial_m3,
        "_industrial_m3": industrial_m3,
        "_municipal_m3": municipal_m3,
        "_flushing_m3": flushing_m3,
        "_export_m3": export_m3,
        "_headloss_peak": headloss_peak,
        "_cp_headloss": cp_headloss,
        "_target_ili": target_ili,
        "_cp_min_steady": cp_min_steady,
        "_unauth_fraction": unauth_fraction,
        "_burst_factor": burst_factor,
    }


def _register_rows(rng: random.Random, dist: dict[str, Any]) -> list[dict[str, Any]]:
    """Customer meter register rolled up by category, meter class and age cohort."""
    scenario = dist["synthetic_scenario"]
    rows: list[dict[str, Any]] = []
    volumes = {"HOUSEHOLD": dist["_household_m3"], "COMMERCIAL": dist["_commercial_m3"],
               "INDUSTRIAL": dist["_industrial_m3"]}
    counts = {"HOUSEHOLD": dist["household_connections"], "COMMERCIAL": dist["commercial_connections"],
              "INDUSTRIAL": dist["industrial_connections"]}
    for category in ("HOUSEHOLD", "COMMERCIAL", "INDUSTRIAL"):
        count = counts[category]
        if count == 0:
            continue
        daily = volumes[category]
        if scenario == "METER_UNDER_REGISTRATION":
            split = [(rng.choice(OLD_CLASSES), rng.uniform(16.0, 27.0), 0.62),
                     (rng.choice(OLD_CLASSES), rng.uniform(11.0, 18.0), 0.26),
                     (rng.choice(NEW_CLASSES), rng.uniform(1.0, 5.0), 0.12)]
        else:
            split = [(rng.choice(NEW_CLASSES), rng.uniform(1.0, 6.0), 0.46),
                     (rng.choice(NEW_CLASSES), rng.uniform(5.0, 11.0), 0.37),
                     (rng.choice(OLD_CLASSES), rng.uniform(12.0, 19.0), 0.17)]
        allocated = 0
        for pos, (meter_class, age, share) in enumerate(split):
            cohort_count = count - allocated if pos == len(split) - 1 else int(round(count * share))
            cohort_count = max(0, min(cohort_count, count - allocated))
            allocated += cohort_count
            if cohort_count == 0:
                continue
            base, per_year = METER_CLASSES[meter_class]
            pct = min(0.26, base + per_year * age)
            rows.append({
                "district_id": dist["district_id"],
                "category": category,
                "meter_class": meter_class,
                "meter_count": cohort_count,
                "mean_age_years": round(age, 1),
                "annual_billed_m3": round(daily * (cohort_count / count) * 365.0, 1),
                "under_registration_pct": round(pct, 5),
            })
    return rows


def _weighted_under_registration(rows: list[dict[str, Any]]) -> float:
    volume = sum(r["annual_billed_m3"] for r in rows)
    if volume <= 0:
        return 0.0
    return sum(r["annual_billed_m3"] * r["under_registration_pct"] for r in rows) / volume


def _night_indices(start_hour: int, end_hour: int) -> list[int]:
    return [i for i in range(INTERVALS_PER_DAY) if start_hour <= i * INTERVAL_HOURS < end_hour]


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    as_of = anchor.date()
    dates = [as_of - timedelta(days=HISTORY_DAYS - i) for i in range(HISTORY_DAYS)]
    temps = _temperature_series(rng)
    temp_mean = sum(temps) / len(temps)
    rainfall = [round(max(0.0, rng.gauss(1.4, 3.0)), 1) for _ in dates]

    districts: list[dict[str, Any]] = []
    for index, (name, region, scenario) in enumerate(DISTRICT_SPECS):
        districts.append(_build_district(rng, index, name, region, scenario, as_of))

    register: list[dict[str, Any]] = []
    prvs: list[dict[str, Any]] = []
    leaks: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    scenario_events: dict[str, dict[str, Any]] = {}

    for index, dist in enumerate(districts):
        did = dist["district_id"]
        scenario = dist["synthetic_scenario"]
        rows = _register_rows(rng, dist)
        register.extend(rows)
        under_reg = _weighted_under_registration(rows)
        error_rate = dist["data_handling_error_rate"]

        # ---------------- pressure-reducing valve -------------------------- #
        prv_id = None
        if rng.random() < 0.72:
            prv_id = f"PRV-{index + 1:02d}"
            set_point = dist["average_zone_point_static_head_m"]
            prvs.append({
                "prv_id": prv_id,
                "district_id": did,
                "valve_type": rng.choice(["FIXED_OUTLET", "TIME_MODULATED", "FLOW_MODULATED"]),
                "diameter_mm": rng.choice([100, 150, 200, 250, 300]),
                "current_set_point_m": round(set_point, 1),
                "min_set_point_m": round(set_point - rng.uniform(9.0, 20.0), 1),
                "max_set_point_m": round(set_point + rng.uniform(4.0, 10.0), 1),
                "controllable": rng.random() < 0.88,
                "last_adjusted": (as_of - timedelta(days=rng.randint(40, 900))).isoformat(),
            })
        dist["prv_id"] = prv_id

        # ---------------- scenario parameters ------------------------------ #
        event: dict[str, Any] = {"start": None, "detail": ""}
        burst_lps = 0.0
        burst_day_index = None
        burst_interval = None
        gradual_lps_per_day = 0.0
        gradual_start_index = HISTORY_DAYS - SERIES_DAYS
        repaired_lps = 0.0
        repair_day_index = None
        repair_interval = None
        drift_per_day = 0.0
        seasonal_sensitivity = 0.0
        transient_days: list[tuple[int, int, float]] = []
        gap_days: dict[int, list[int]] = {}

        if scenario == "BURST_OVERNIGHT":
            burst_lps = round(rng.uniform(2.4, 6.5), 2)
            burst_day_index = HISTORY_DAYS - rng.choice([2, 3])
            burst_interval = rng.choice([4, 5, 6, 7])          # 01:00 - 01:45
            event["start"] = datetime.combine(dates[burst_day_index], time(0, 0), tzinfo=timezone.utc) + \
                timedelta(minutes=15 * burst_interval)
            event["detail"] = f"unreported burst of {burst_lps} L/s running since the event time"
        elif scenario == "GRADUAL_LEAK":
            gradual_lps_per_day = round(rng.uniform(0.26, 0.42), 3)
            gradual_start_index = HISTORY_DAYS - SERIES_DAYS
            event["start"] = datetime.combine(dates[gradual_start_index], time(0, 0), tzinfo=timezone.utc)
            event["detail"] = f"background leakage rising {gradual_lps_per_day} L/s per day"
        elif scenario == "REPAIRED_LEAK":
            repaired_lps = round(rng.uniform(3.2, 7.4), 2)
            repair_day_index = HISTORY_DAYS - 5
            repair_interval = rng.choice([40, 44, 48])
            event["start"] = datetime.combine(dates[repair_day_index], time(0, 0), tzinfo=timezone.utc) + \
                timedelta(minutes=15 * repair_interval)
            event["detail"] = f"leak of {repaired_lps} L/s repaired at the event time"
        elif scenario == "SENSOR_DRIFT":
            drift_per_day = round(rng.uniform(0.0075, 0.0095), 5)
            event["start"] = datetime.combine(dates[0], time(0, 0), tzinfo=timezone.utc)
            event["detail"] = f"inlet meter over-reading, drift {drift_per_day * 100:.2f}% per day"
        elif scenario == "SEASONAL_DEMAND":
            seasonal_sensitivity = round(rng.uniform(0.030, 0.042), 4)
            event["start"] = datetime.combine(dates[HISTORY_DAYS - SERIES_DAYS], time(0, 0), tzinfo=timezone.utc)
            event["detail"] = f"demand rising {seasonal_sensitivity * 100:.1f}% per degree C above the window mean"
        elif scenario == "PRESSURE_TRANSIENT":
            depth_cap = max(4.0, dist["_cp_min_steady"] - 6.0)
            for day_index in rng.sample(range(HISTORY_DAYS - SERIES_DAYS, HISTORY_DAYS), 2):
                transient_days.append((day_index, rng.randint(44, 62),
                                       round(min(rng.uniform(14.0, 24.0), depth_cap), 1)))
            transient_days.sort()
            event["start"] = datetime.combine(dates[transient_days[0][0]], time(0, 0), tzinfo=timezone.utc) + \
                timedelta(minutes=15 * transient_days[0][1])
            event["detail"] = "pump trip / rapid valve operation producing a short pressure excursion"
        elif scenario == "DATA_GAP":
            chosen = rng.sample(range(HISTORY_DAYS - SERIES_DAYS, HISTORY_DAYS), 4)
            for pos, day_index in enumerate(sorted(chosen)):
                start = rng.randint(4, 10) if pos < 2 else rng.randint(20, 70)
                gap_days[day_index] = list(range(start, min(INTERVALS_PER_DAY, start + rng.randint(14, 28))))
            first = min(gap_days)
            event["start"] = datetime.combine(dates[first], time(0, 0), tzinfo=timezone.utc) + \
                timedelta(minutes=15 * gap_days[first][0])
            event["detail"] = "telemetry outage removing intervals from the logger record"
        elif scenario == "THEFT_UNBILLED":
            event["start"] = datetime.combine(dates[0], time(0, 0), tzinfo=timezone.utc)
            event["detail"] = "illegal connections drawing unbilled daytime volume"
        elif scenario == "METER_UNDER_REGISTRATION":
            event["detail"] = "ageing class A/B customer meters under-recording delivered volume"
        else:
            event["detail"] = "no seeded anomaly"

        dist["synthetic_event_start_utc"] = iso_utc(event["start"]) if event["start"] else None
        dist["synthetic_detail"] = event["detail"]
        scenario_events[did] = event

        # ---------------- known leaks -------------------------------------- #
        if scenario == "REPAIRED_LEAK":
            leak_type = "MAIN_BREAK"
            low, high, cost_low, cost_high, visible = LEAK_TYPES[leak_type]
            reported = datetime.combine(dates[repair_day_index] - timedelta(days=rng.randint(3, 9)),
                                        time(rng.randint(6, 18), 0), tzinfo=timezone.utc)
            repaired_at = datetime.combine(dates[repair_day_index], time(0, 0), tzinfo=timezone.utc) + \
                timedelta(minutes=15 * repair_interval)
            leaks.append({
                "leak_id": f"LK-{len(leaks) + 1:04d}",
                "district_id": did,
                "leak_type": leak_type,
                "status": "REPAIRED",
                "surface_visible": True,
                "reported_utc": iso_utc(reported),
                "awareness_days": round(rng.uniform(0.5, 3.0), 2),
                "location_days": round(rng.uniform(0.3, 2.0), 2),
                "repair_days": round(rng.uniform(0.2, 1.0), 2),
                "estimated_flow_lps": repaired_lps,
                "estimated_flow_m3_day": round(repaired_lps * LPS_TO_M3_PER_DAY, 1),
                "repair_cost": str(dec(rng.uniform(cost_low, cost_high))),
                "repaired_utc": iso_utc(repaired_at),
            })
        for _ in range(rng.choice([0, 0, 1, 1, 2])):
            leak_type = rng.choice(list(LEAK_TYPES))
            low, high, cost_low, cost_high, visible = LEAK_TYPES[leak_type]
            flow = round(rng.uniform(low, high), 2)
            status = rng.choice(["OPEN", "OPEN", "OPEN", "SCHEDULED", "REPAIRED"])
            reported = datetime.combine(dates[rng.randrange(HISTORY_DAYS)], time(rng.randint(6, 20), 0),
                                        tzinfo=timezone.utc)
            repaired_at = None
            if status == "REPAIRED":
                repaired_at = reported + timedelta(days=rng.uniform(1.0, 6.0))
                if repaired_at.date() >= as_of:
                    status = "OPEN"
                    repaired_at = None
            leaks.append({
                "leak_id": f"LK-{len(leaks) + 1:04d}",
                "district_id": did,
                "leak_type": leak_type,
                "status": status,
                "surface_visible": rng.random() < visible,
                "reported_utc": iso_utc(reported),
                "awareness_days": round(rng.uniform(0.5, 14.0), 2),
                "location_days": round(rng.uniform(0.3, 9.0), 2),
                "repair_days": round(rng.uniform(0.2, 4.0), 2),
                "estimated_flow_lps": flow,
                "estimated_flow_m3_day": round(flow * LPS_TO_M3_PER_DAY, 1),
                "repair_cost": str(dec(rng.uniform(cost_low, cost_high))),
                "repaired_utc": iso_utc(repaired_at) if repaired_at else None,
            })

        # ---------------- daily series ------------------------------------- #
        hh = dist["_household_m3"]
        com = dist["_commercial_m3"]
        ind = dist["_industrial_m3"]
        muni = dist["_municipal_m3"]
        flush = dist["_flushing_m3"]
        export_day = dist["_export_m3"]
        azp_static = dist["average_zone_point_static_head_m"]
        headloss_peak = dist["_headloss_peak"]
        cp_offset = dist["critical_point_static_offset_m"]
        cp_headloss = dist["_cp_headloss"]
        n1 = dist["n1_exponent"]
        uarl_day = _uarl_litres_day(dist["mains_length_km"], dist["connections_total"],
                                    dist["private_pipe_length_km"], azp_static - headloss_peak * 0.35) / 1000.0
        background_day = uarl_day * dist["_target_ili"]
        night_use_samples: list[float] = []
        household_night_samples: list[float] = []
        skip_oldest = index in SHORT_LOG_DISTRICTS

        for day_index, day in enumerate(dates):
            if skip_oldest and day_index == 0:
                continue
            dow = DOW_FACTOR[day.weekday()]
            seasonal = 1.0 + seasonal_sensitivity * (temps[day_index] - temp_mean)
            day_noise = 1.0 + rng.uniform(-0.012, 0.012)
            flush_today = flush * (6.0 if rng.random() < 0.08 else 1.0)

            consumption = []
            billed_true = []
            for i in range(INTERVALS_PER_DAY):
                jitter = 1.0 + rng.uniform(-0.025, 0.025)
                billed = (hh * HOUSEHOLD_SHAPE[i] * dow * seasonal
                          + com * COMMERCIAL_SHAPE[i] * seasonal
                          + ind * INDUSTRIAL_SHAPE[i]) / LPS_TO_M3_PER_DAY * day_noise * jitter
                other = (muni * MUNICIPAL_SHAPE[i] + flush_today * COMMERCIAL_SHAPE[i]) / LPS_TO_M3_PER_DAY
                billed_true.append(billed)
                consumption.append(billed + other)

            unauth_total = dist["_unauth_fraction"] * (sum(consumption) * LPS_TO_M3_PER_INTERVAL) / \
                max(0.01, 1.0 - dist["_unauth_fraction"])
            unauth = [unauth_total * COMMERCIAL_SHAPE[i] / LPS_TO_M3_PER_DAY for i in range(INTERVALS_PER_DAY)]

            provisional = [consumption[i] + unauth[i] + background_day / LPS_TO_M3_PER_DAY
                           for i in range(INTERVALS_PER_DAY)]
            peak = max(provisional)
            azp = []
            cp = []
            for i in range(INTERVALS_PER_DAY):
                load = (provisional[i] / peak) ** 1.85
                azp.append(azp_static - headloss_peak * load)
                cp.append(azp_static - headloss_peak * load - cp_offset - cp_headloss * load)
            azp_mean = sum(azp) / INTERVALS_PER_DAY

            weight = sum((azp[i] / azp_mean) ** n1 for i in range(INTERVALS_PER_DAY))
            leak_ref = background_day / (LPS_TO_M3_PER_INTERVAL * weight)
            leakage = [leak_ref * (azp[i] / azp_mean) ** n1 for i in range(INTERVALS_PER_DAY)]

            # Seeded leakage events. Bursts behave as fixed-area orifices, so
            # their pressure exponent is N1 = 0.5 regardless of the zone mix.
            if gradual_lps_per_day and day_index >= gradual_start_index:
                extra = gradual_lps_per_day * (day_index - gradual_start_index)
                for i in range(INTERVALS_PER_DAY):
                    leakage[i] += extra * (azp[i] / azp_mean) ** 0.5
            if burst_lps and burst_day_index is not None and day_index >= burst_day_index:
                for i in range(INTERVALS_PER_DAY):
                    if day_index > burst_day_index or i >= burst_interval:
                        leakage[i] += burst_lps * (azp[i] / azp_mean) ** 0.5
            if repaired_lps and repair_day_index is not None and day_index <= repair_day_index:
                for i in range(INTERVALS_PER_DAY):
                    if day_index < repair_day_index or i < repair_interval:
                        leakage[i] += repaired_lps * (azp[i] / azp_mean) ** 0.5

            for day_i, interval_i, depth in transient_days:
                if day_i == day_index:
                    for offset in range(3):
                        pos = interval_i + offset
                        if pos < INTERVALS_PER_DAY:
                            cp[pos] -= depth * (1.0 - offset * 0.3)
                            azp[pos] -= depth * 0.45 * (1.0 - offset * 0.3)
                    if interval_i < INTERVALS_PER_DAY:
                        leakage[interval_i] += provisional[interval_i] * 0.35

            inlet_true = [consumption[i] + unauth[i] + leakage[i] for i in range(INTERVALS_PER_DAY)]
            export_series = [export_day * EXPORT_SHAPE[i] / LPS_TO_M3_PER_DAY for i in range(INTERVALS_PER_DAY)]
            drift = 1.0 + drift_per_day * day_index
            inlet_meas = [round(max(0.0, (inlet_true[i] + export_series[i]) * drift * (1 + rng.uniform(-0.004, 0.004))), 2)
                          for i in range(INTERVALS_PER_DAY)]
            outlet_meas = [round(max(0.0, export_series[i] * (1 + rng.uniform(-0.004, 0.004))), 2)
                           for i in range(INTERVALS_PER_DAY)]

            inlet_volume = round(sum(inlet_meas) * LPS_TO_M3_PER_INTERVAL, 2)
            outlet_volume = round(sum(outlet_meas) * LPS_TO_M3_PER_INTERVAL, 2)

            billed_true_m3 = sum(billed_true) * LPS_TO_M3_PER_INTERVAL
            billed_recorded = billed_true_m3 * (1.0 - under_reg) * (1.0 - error_rate)
            municipal_m3 = sum(muni * MUNICIPAL_SHAPE[i] for i in range(INTERVALS_PER_DAY)) / \
                LPS_TO_M3_PER_DAY * LPS_TO_M3_PER_INTERVAL
            flushing_m3 = sum(flush_today * COMMERCIAL_SHAPE[i] for i in range(INTERVALS_PER_DAY)) / \
                LPS_TO_M3_PER_DAY * LPS_TO_M3_PER_INTERVAL

            has_series = day_index >= HISTORY_DAYS - SERIES_DAYS
            gaps = gap_days.get(day_index, []) if has_series else []
            completeness = round((INTERVALS_PER_DAY - len(gaps)) / INTERVALS_PER_DAY, 4)
            flags = []
            if gaps:
                flags.append("TELEMETRY_GAP")
            if any(d == day_index for d, _, _ in transient_days):
                flags.append("PRESSURE_EXCURSION_LOGGED")

            # Legitimate night use is assessed over the same minimum-flow hour
            # that the MNF is read from, so the two are directly comparable.
            night_window = _night_indices(2, 4)
            hourly = 4
            best = min(range(len(night_window) - hourly + 1),
                       key=lambda k: sum(consumption[i] for i in night_window[k:k + hourly]))
            chosen = night_window[best:best + hourly]
            night_use_samples.append(sum(consumption[i] for i in chosen) / hourly)
            household_night_samples.append(
                sum(hh * HOUSEHOLD_SHAPE[i] * dow * seasonal for i in chosen) / hourly / LPS_TO_M3_PER_DAY)

            def _series(values: list[float], blanks: list[int]) -> list[float | None]:
                return [None if i in blanks else values[i] for i in range(INTERVALS_PER_DAY)]

            inlet_meters = [{
                "meter_id": f"FM-{did}-I1",
                "direction": "INLET",
                "accuracy_class": "OIML-R49-2",
                "daily_volume_m3": str(dec(inlet_volume)),
                "data_completeness": completeness,
                "series_lps": _series(inlet_meas, gaps) if has_series else None,
            }]
            outlet_meters = []
            if export_day > 0:
                outlet_meters.append({
                    "meter_id": f"FM-{did}-O1",
                    "direction": "OUTLET",
                    "accuracy_class": "OIML-R49-2",
                    "daily_volume_m3": str(dec(outlet_volume)),
                    "data_completeness": completeness,
                    "series_lps": _series(outlet_meas, gaps) if has_series else None,
                })

            records.append({
                "record_id": f"DMD-{did[-2:]}-{day.isoformat()}",
                "district_id": did,
                "date": day.isoformat(),
                "inlet_meters": inlet_meters,
                "outlet_meters": outlet_meters,
                "pressure_azp_m": [round(v, 2) for v in azp] if has_series else None,
                "pressure_cp_m": [round(v, 2) for v in cp] if has_series else None,
                "azp_mean_m": round(azp_mean, 2),
                "azp_min_m": round(min(azp), 2),
                "azp_max_m": round(max(azp), 2),
                "cp_mean_m": round(sum(cp) / INTERVALS_PER_DAY, 2),
                "cp_min_m": round(min(cp), 2),
                "billed_metered_m3": str(dec(billed_recorded)),
                "billed_unmetered_m3": "0.00",
                "unbilled_metered_m3": str(dec(municipal_m3)),
                "unbilled_unmetered_m3": str(dec(flushing_m3)),
                "mean_temperature_c": temps[day_index],
                "rainfall_mm": rainfall[day_index],
                "data_completeness": completeness,
                "data_quality_flags": flags,
                "synthetic_scenario": scenario,
                "synthetic_event_active": bool(
                    (burst_day_index is not None and day_index >= burst_day_index)
                    or (gradual_lps_per_day and day_index >= gradual_start_index)
                    or (repair_day_index is not None and day_index <= repair_day_index)
                    or (drift_per_day > 0)
                    or (seasonal_sensitivity > 0 and day_index >= HISTORY_DAYS - SERIES_DAYS)
                    or any(d == day_index for d, _, _ in transient_days)
                    or day_index in gap_days
                    or scenario in ("THEFT_UNBILLED", "METER_UNDER_REGISTRATION")),
            })

        night_use = sum(night_use_samples) / len(night_use_samples)
        household_night = sum(household_night_samples) / len(household_night_samples)
        dist["legitimate_night_use_lps"] = round(night_use, 3)
        dist["household_night_use_lps"] = round(household_night, 3)
        dist["non_household_night_use_lps"] = round(night_use - household_night, 3)
        dist["household_night_use_l_per_property_hour"] = round(
            household_night * 3600.0 / dist["household_connections"], 2)
        dist["night_day_factor_hours_reference"] = round(rng.uniform(19.5, 23.0), 2)
        dist["unauthorised_consumption_estimate_m3_day"] = round(
            dist["_unauth_fraction"] * (dist["_household_m3"] + dist["_commercial_m3"] + dist["_industrial_m3"]
                                        + background_day) / max(0.01, 1 - dist["_unauth_fraction"]), 2)
        for key in [k for k in dist if k.startswith("_")]:
            del dist[key]

    records.sort(key=lambda r: (r["date"], r["district_id"]), reverse=True)
    if count > len(records):
        raise ValueError(f"at most {len(records)} district-day records are available")
    records = records[:count]
    records.sort(key=lambda r: (r["district_id"], r["date"]))

    interventions = [{
        "code": code, "required_skill": skill, "crew_hours": hours, "night_only": night,
        "fixed_cost": str(dec(fixed)), "cost_per_km_mains": str(dec(per_km)),
        "cost_per_km2_area": str(dec(per_area)), "find_fraction": find,
    } for code, skill, hours, night, fixed, per_km, per_area, find in INTERVENTION_SPECS]

    crews = []
    for crew_id, name, depot, shift, skills, rate in CREW_SPECS:
        crews.append({
            "crew_id": crew_id, "name": name, "depot": depot, "shift": shift,
            "shift_start_hour": 22 if shift == "NIGHT" else 7,
            "shift_length_hours": 8 if shift == "NIGHT" else 10,
            "skills": skills,
            "hourly_cost": str(dec(rate)),
            "max_hours_per_day": 8 if shift == "NIGHT" else 10,
            "unavailable_dates": sorted({(as_of + timedelta(days=rng.randint(0, 13))).isoformat()
                                         for _ in range(rng.randint(0, 2))}),
        })

    annual_siv = sum(sum(float(m["daily_volume_m3"]) for m in r["inlet_meters"])
                     - sum(float(m["daily_volume_m3"]) for m in r["outlet_meters"]) for r in records)
    annual_siv = annual_siv / max(1, len(records)) * len(districts) * 365.0 / 1000.0   # Ml/year
    balance = {
        "period": f"{as_of.year - 1}",
        "units": "Ml/year",
        "system_input_volume": round(annual_siv, 1),
        "billed_metered_consumption": round(annual_siv * 0.671, 1),
        "billed_unmetered_consumption": 0.0,
        "unbilled_metered_consumption": round(annual_siv * 0.004, 1),
        "unbilled_unmetered_consumption": round(annual_siv * 0.006, 1),
        "unauthorised_consumption": round(annual_siv * 0.006, 1),
        "customer_metering_inaccuracies": round(annual_siv * 0.021, 1),
        "systematic_data_handling_errors": round(annual_siv * 0.003, 1),
        "leakage_on_transmission_and_distribution_mains": round(annual_siv * 0.158, 1),
        "leakage_and_overflows_at_storage": round(annual_siv * 0.009, 1),
        "leakage_on_service_connections": round(annual_siv * 0.122, 1),
        "note": "Top-down IWA/AWWA M36 balance published by the utility for the prior year; illustrative figures.",
    }

    return {
        "utility": {
            "name": "Westmarch Water Authority",
            "as_of_date": as_of.isoformat(),
            "currency": "USD",
            "districts": len(districts),
            "analysis_window_days": HISTORY_DAYS,
            "series_days": SERIES_DAYS,
            "logging_interval_minutes": 15,
            "minimum_night_flow_window": "02:00-04:00 UTC",
            "regulatory_minimum_pressure_m": 7.0,
            "service_minimum_pressure_m": 15.0,
            "household_night_use_allowance_l_per_property_hour": 1.7,
            "standards": ["IWA/AWWA M36 standard water balance",
                          "IWA Water Loss Task Force performance indicators",
                          "Lambert et al. (1999) UARL and Infrastructure Leakage Index",
                          "FAVAD pressure-leakage relationship L1/L0 = (P1/P0)^N1"],
        },
        "economics": {
            "marginal_cost_of_water_per_m3": str(dec(MARGINAL_COST_PER_M3, "0.0001")),
            "retail_tariff_per_m3": {k: str(dec(v, "0.0001")) for k, v in TARIFFS.items()},
            "benefit_horizon_days": 365,
            "repair_cost_by_leak_type": {k: str(dec((v[2] + v[3]) / 2)) for k, v in LEAK_TYPES.items()},
        },
        "districts": districts,
        "meter_register": register,
        "prvs": prvs,
        "known_leaks": leaks,
        "crews": crews,
        "interventions": interventions,
        "water_balance_last_year": balance,
        "dma_days": records,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, series lengths, positive residual."""
    district_ids = set()
    for dist in body["districts"]:
        if dist["district_id"] in district_ids:
            raise AssertionError(f"duplicate district {dist['district_id']}")
        district_ids.add(dist["district_id"])
        cohort = round(sum(c["length_km"] for c in dist["pipe_cohorts"]), 2)
        if abs(cohort - dist["mains_length_km"]) > 0.05:
            raise AssertionError(f"{dist['district_id']}: pipe cohorts do not sum to the mains length")
        if not 0.5 <= dist["n1_exponent"] <= 1.5:
            raise AssertionError(f"{dist['district_id']}: N1 outside the FAVAD range")
    prv_ids = {p["prv_id"] for p in body["prvs"]}
    for dist in body["districts"]:
        if dist["prv_id"] is not None and dist["prv_id"] not in prv_ids:
            raise AssertionError(f"{dist['district_id']}: unknown PRV")
    for prv in body["prvs"]:
        if prv["district_id"] not in district_ids:
            raise AssertionError(f"{prv['prv_id']}: unknown district")
        if not prv["min_set_point_m"] < prv["current_set_point_m"] <= prv["max_set_point_m"]:
            raise AssertionError(f"{prv['prv_id']}: set point outside its range")
    for leak in body["known_leaks"]:
        if leak["district_id"] not in district_ids:
            raise AssertionError(f"{leak['leak_id']}: unknown district")
        if leak["status"] == "REPAIRED" and not leak["repaired_utc"]:
            raise AssertionError(f"{leak['leak_id']}: repaired leak without a repair time")
    skills = {s for crew in body["crews"] for s in crew["skills"]}
    for item in body["interventions"]:
        if item["required_skill"] not in skills:
            raise AssertionError(f"{item['code']}: no crew holds {item['required_skill']}")
    register_by_district: dict[str, list[dict[str, Any]]] = {}
    for row in body["meter_register"]:
        if row["district_id"] not in district_ids:
            raise AssertionError("register row for an unknown district")
        register_by_district.setdefault(row["district_id"], []).append(row)

    seen = set()
    per_district: dict[str, int] = {}
    for record in body["dma_days"]:
        if record["record_id"] in seen:
            raise AssertionError(f"duplicate record {record['record_id']}")
        seen.add(record["record_id"])
        if record["district_id"] not in district_ids:
            raise AssertionError(f"{record['record_id']}: unknown district")
        per_district[record["district_id"]] = per_district.get(record["district_id"], 0) + 1
        for meter in record["inlet_meters"] + record["outlet_meters"]:
            if float(meter["daily_volume_m3"]) < 0:
                raise AssertionError(f"{record['record_id']}: negative meter volume")
            if meter["series_lps"] is not None and len(meter["series_lps"]) != INTERVALS_PER_DAY:
                raise AssertionError(f"{record['record_id']}: bad series length")
        for key in ("pressure_azp_m", "pressure_cp_m"):
            if record[key] is not None and len(record[key]) != INTERVALS_PER_DAY:
                raise AssertionError(f"{record['record_id']}: bad {key} length")
        if record["cp_min_m"] < 5.0:
            raise AssertionError(f"{record['record_id']}: critical point below a credible floor")
        siv = (sum(float(m["daily_volume_m3"]) for m in record["inlet_meters"])
               - sum(float(m["daily_volume_m3"]) for m in record["outlet_meters"]))
        rows = register_by_district.get(record["district_id"], [])
        under_reg = _weighted_under_registration(rows)
        dist = next(d for d in body["districts"] if d["district_id"] == record["district_id"])
        error_rate = dist["data_handling_error_rate"]
        billed = float(record["billed_metered_m3"])
        reading = billed / (1 - error_rate)
        apparent = (reading - billed) + (reading / (1 - under_reg) - reading) + \
            max(dist["unauthorised_consumption_estimate_m3_day"], 0.0025 * siv)
        authorised = billed + float(record["unbilled_metered_m3"]) + float(record["unbilled_unmetered_m3"])
        if siv - authorised - apparent <= 0:
            raise AssertionError(f"{record['record_id']}: non-positive real losses residual")
    for did, days in per_district.items():
        if days < 1:
            raise AssertionError(f"{did}: no district-days")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "water_network", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["dma_days"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "as_of_date": body["utility"]["as_of_date"],
                         "history_days": HISTORY_DAYS, "series_days": SERIES_DAYS,
                         "logging_interval_minutes": 15, "currency": "USD",
                         "notes": "Flows in L/s, volumes in m3, pressures in metres of head, money as decimal "
                                  "strings in USD. Every utility, district, crew and meter is fictional."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    for dist in payload["districts"]:
        counts[dist["synthetic_scenario"]] = counts.get(dist["synthetic_scenario"], 0) + 1
    siv = 0.0
    billed = 0.0
    for record in payload["dma_days"]:
        siv += (sum(float(m["daily_volume_m3"]) for m in record["inlet_meters"])
                - sum(float(m["daily_volume_m3"]) for m in record["outlet_meters"]))
        billed += float(record["billed_metered_m3"])
    night_use = sum(d["household_night_use_l_per_property_hour"] for d in payload["districts"]) / \
        len(payload["districts"])
    return [f"districts: {len(payload['districts'])}  scenarios: {dict(sorted(counts.items()))}",
            f"system input {siv / 1000:.1f} Ml over the window, NRW {100 * (1 - billed / siv):.1f} % by volume",
            f"leaks: {len(payload['known_leaks'])}  PRVs: {len(payload['prvs'])}  crews: {len(payload['crews'])}  "
            f"mean night use {night_use:.2f} L/property/h"]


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
