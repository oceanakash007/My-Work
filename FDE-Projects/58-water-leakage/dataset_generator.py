"""
dataset_generator.py -- Water Network Leakage
=============================================

Builds twenty-six days of night-flow logging across 250 district metered areas:
6,500 zone-days, each carrying the inlet meter's night window, the day's pressure,
the day's billed and unbilled consumption and the errors in between, together with
the zones themselves and the leakage-reduction schemes available in each.

Leakage is not measured. It is inferred twice, by two methods that have to agree.
From the bottom up, the minimum night flow less what is legitimately being used at
night, scaled from an hourly rate to a daily volume by the night-day factor. From
the top down, the water put into the zone less everything that can be accounted
for. Where the two disagree by more than the tolerance, one of them is wrong, and
the point of the exercise is to notice.

Scenarios seeded into the period
--------------------------------
CLEAN                       a zone-day where both methods agree
TELEMETRY_GAP               readings missing from the night window
FLATLINE                    a logger repeating the same number
NEGATIVE_NNF                legitimate night use larger than the night flow
BURST                       a step change in the net night flow
LONG_BURST                  a step that has been there longer than the repair target
LARGE_USER                  a step a declared large user explains
HIGH_LEAKAGE                leakage per property above the zone's target
HIGH_PER_KM                 leakage per kilometre of main above the threshold
EXCESS_PRESSURE             more head than the critical point needs
LOW_PRESSURE                less head than the regulator requires
IMPLAUSIBLE_NIGHT_USE       a non-household night use larger than the day's
MNF_ABOVE_MEAN              a night flow above the day's mean flow
VALVE_OPEN                  a boundary valve left open, so the zone is importing
UNDER_RANGE                 night flow below the inlet meter's minimum accurate flow
OVER_RANGE                  peak flow above the meter's maximum
BELOW_UARL                  a zone-day apparently leaking less than is unavoidable
RECONCILIATION              the two methods disagree
DATA_ERROR                  a material data-handling error
UNAUTHORISED                material unauthorised consumption
AFTER_REPAIR                leakage higher after a repair than before it
PRESSURE_MANAGED            a day under active pressure control

Every record carries ``synthetic_scenario`` and ``synthetic_expected_flags``. The
expected flags are derived by running the published methods over each record's own
numbers and over the zone's own history -- never copied from the scenario label.
"""

from collections import defaultdict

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

DATASET_FILENAME = "water_leakage.json"
DEFAULT_COUNT = 6500
DEFAULT_SEED = 582026
SCHEMA_VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
ZONE_COUNT = 250
PERIOD_DAYS = 26
NIGHT_WINDOW_START_HOUR = 2
NIGHT_WINDOW_READINGS = 8
READING_MINUTES = 15
# The United Kingdom industry figure for household night use, in litres per
# property per hour, plus the share of properties with an exceptional night user
# and what one of those uses.
HOUSEHOLD_NIGHT_USE_LITRES_PER_PROPERTY_HOUR = 1.7
EXCEPTIONAL_NIGHT_USER_SHARE = 0.06
EXCEPTIONAL_NIGHT_USE_LITRES_PER_HOUR = 10.0
# The International Water Association's unavoidable annual real losses formula.
UARL_MAINS_COEFFICIENT = 18.0
UARL_CONNECTION_COEFFICIENT = 0.8
UARL_PRIVATE_PIPE_COEFFICIENT = 25.0
# The regulatory minimum head at the boundary stop tap, in metres.
MINIMUM_SERVICE_PRESSURE_M = 7.0
PRESSURE_HEADROOM_M = 28.0
BURST_ABSOLUTE_THRESHOLD_M3_PER_HOUR = 1.6
BURST_RELATIVE_THRESHOLD = 0.35
BASELINE_DAYS = 14
AWARENESS_DAYS = 3
REPAIR_TARGET_DAYS = 7
LEAKAGE_TARGET_LITRES_PER_PROPERTY_DAY = 330.0
LEAKAGE_TARGET_M3_PER_KM_DAY = 30.0
RECONCILIATION_TOLERANCE = 0.06
DATA_ERROR_TOLERANCE = 0.015
UNAUTHORISED_TOLERANCE = 0.012
NON_HOUSEHOLD_NIGHT_SHARE_LIMIT = 0.18
PROGRAMME_COST_UNIT_GBP = 25_000.0

# --------------------------------------------------------------------------- #
# Reference data                                                              #
# --------------------------------------------------------------------------- #
# The International Water Association's standard water balance, as published.
BALANCE_COMPONENTS = [
    ("SYSTEM_INPUT_VOLUME", None, "Everything put into the zone."),
    ("AUTHORISED_CONSUMPTION", "SYSTEM_INPUT_VOLUME",
     "Water taken by customers with the right to take it."),
    ("WATER_LOSSES", "SYSTEM_INPUT_VOLUME",
     "System input less authorised consumption."),
    ("BILLED_AUTHORISED", "AUTHORISED_CONSUMPTION",
     "Authorised consumption that is charged for -- revenue water."),
    ("UNBILLED_AUTHORISED", "AUTHORISED_CONSUMPTION",
     "Authorised consumption that is not charged for."),
    ("BILLED_METERED", "BILLED_AUTHORISED", "Measured and charged for."),
    ("BILLED_UNMETERED", "BILLED_AUTHORISED", "Charged for on an assessment."),
    ("UNBILLED_METERED", "UNBILLED_AUTHORISED",
     "Measured, used by the utility itself."),
    ("UNBILLED_UNMETERED", "UNBILLED_AUTHORISED",
     "Mains flushing, firefighting and the like."),
    ("APPARENT_LOSSES", "WATER_LOSSES",
     "Water that arrived but was not recorded arriving."),
    ("REAL_LOSSES", "WATER_LOSSES", "Water that never arrived -- leakage."),
    ("UNAUTHORISED_CONSUMPTION", "APPARENT_LOSSES", "Taken without the right."),
    ("METERING_INACCURACY", "APPARENT_LOSSES",
     "Customer meters under-registering at low flows."),
    ("DATA_HANDLING_ERROR", "APPARENT_LOSSES",
     "Water accounted for twice, or not at all, in the billing system."),
    ("MAINS_LEAKAGE", "REAL_LOSSES", "Leakage and bursts on distribution mains."),
    ("SERVICE_CONNECTION_LEAKAGE", "REAL_LOSSES",
     "Leakage on connections up to the customer's meter."),
    ("STORAGE_LOSSES", "REAL_LOSSES", "Leakage and overflow at service reservoirs."),
]

# The World Bank Institute's banding for the infrastructure leakage index in
# developed systems.
ILI_BANDS = [
    ("A", 0.0, 2.0, "Further loss reduction may be uneconomic."),
    ("B", 2.0, 4.0, "Scope for improvement; consider pressure management."),
    ("C", 4.0, 8.0, "Poor leakage record; intensify reduction."),
    ("D", 8.0, None, "Very inefficient; a comprehensive programme is required."),
]

# The FAVAD pressure-leakage exponents, by what is leaking.
N1_EXPONENTS = [
    ("RIGID_FIXED_AREA", 0.5,
     "Round holes in rigid pipe: the area does not change with pressure."),
    ("MIXED", 1.0, "A mixed network of rigid and flexible materials."),
    ("FLEXIBLE_VARIABLE_AREA", 1.5,
     "Splits in flexible pipe: the opening grows with pressure."),
    ("BACKGROUND", 1.5, "Background losses at joints and fittings."),
]

# Meter accuracy classes to EN 14154, as a ratio between the permanent flow and
# the lowest flow the meter measures accurately.
METER_CLASSES = [
    ("R40", 40.0, 0.03, 2.0), ("R80", 80.0, 0.02, 1.6),
    ("R160", 160.0, 0.015, 1.25), ("R400", 400.0, 0.01, 1.0),
]

PIPE_MATERIALS = [
    ("CAST_IRON", 0.22, "RIGID_FIXED_AREA", 1890),
    ("DUCTILE_IRON", 0.11, "RIGID_FIXED_AREA", 1965),
    ("ASBESTOS_CEMENT", 0.19, "RIGID_FIXED_AREA", 1950),
    ("UPVC", 0.14, "FLEXIBLE_VARIABLE_AREA", 1975),
    ("MDPE", 0.06, "FLEXIBLE_VARIABLE_AREA", 1990),
    ("HPPE", 0.04, "FLEXIBLE_VARIABLE_AREA", 2005),
    ("STEEL", 0.09, "RIGID_FIXED_AREA", 1940),
]

# Representative diurnal pressure shapes, as a multiple of the average zone
# pressure, hour by hour from midnight.
DIURNAL_SHAPES = [
    ("URBAN_RESIDENTIAL",
     [1.14, 1.16, 1.17, 1.17, 1.15, 1.08, 0.95, 0.86, 0.84, 0.88, 0.92, 0.94,
      0.95, 0.96, 0.97, 0.96, 0.93, 0.88, 0.85, 0.87, 0.93, 1.01, 1.08, 1.12]),
    ("SUBURBAN",
     [1.10, 1.12, 1.13, 1.13, 1.11, 1.06, 0.97, 0.90, 0.88, 0.91, 0.94, 0.96,
      0.97, 0.98, 0.98, 0.97, 0.95, 0.91, 0.89, 0.91, 0.95, 1.01, 1.06, 1.09]),
    ("RURAL",
     [1.06, 1.07, 1.08, 1.08, 1.07, 1.04, 0.99, 0.95, 0.94, 0.96, 0.97, 0.98,
      0.98, 0.99, 0.99, 0.98, 0.97, 0.95, 0.94, 0.95, 0.97, 1.01, 1.04, 1.05]),
    ("COMMERCIAL",
     [1.18, 1.20, 1.21, 1.21, 1.19, 1.12, 0.96, 0.82, 0.78, 0.80, 0.83, 0.85,
      0.84, 0.85, 0.86, 0.85, 0.83, 0.82, 0.86, 0.93, 1.02, 1.09, 1.14, 1.17]),
]

ZONE_FIRST = ["Ashdale", "Beckforth", "Cranmere", "Dalbury", "Elmsworth",
              "Fernhollow", "Gorsemoor", "Hartwell", "Ingleby", "Jarrowfield",
              "Kirkstead", "Lambourne", "Mardenhill", "Nethercote", "Oakhanger",
              "Pyecombe", "Quarrington", "Rushmere", "Stanbridge", "Thorpewood",
              "Uffington", "Vernham", "Westcombe", "Yarnbury", "Zeals"]
ZONE_KIND = ["URBAN_RESIDENTIAL", "SUBURBAN", "RURAL", "COMMERCIAL"]

INTERVENTION_TYPES = [
    ("PRESSURE_MANAGEMENT", 38_000.0,
     "Fit or retune a pressure-reducing valve and hold the critical point at the "
     "lowest head that still serves it."),
    ("ACTIVE_LEAKAGE_CONTROL", 1_900.0,
     "Survey the zone's mains on foot with acoustic loggers and repair what is "
     "found."),
    ("MAINS_REPLACEMENT", 190_000.0,
     "Replace the worst-performing material in the zone."),
    ("SUPPLY_PIPE_REPLACEMENT", 1_250.0,
     "Replace customer-side supply pipes on the connections that leak."),
]

SCENARIO_WEIGHTS = [
    ("CLEAN", 1850), ("TELEMETRY_GAP", 230), ("FLATLINE", 200),
    ("NEGATIVE_NNF", 210), ("BURST", 330), ("LONG_BURST", 260),
    ("LARGE_USER", 240), ("HIGH_LEAKAGE", 300), ("HIGH_PER_KM", 260),
    ("EXCESS_PRESSURE", 280), ("LOW_PRESSURE", 230),
    ("IMPLAUSIBLE_NIGHT_USE", 220), ("MNF_ABOVE_MEAN", 200),
    ("VALVE_OPEN", 230), ("UNDER_RANGE", 220), ("OVER_RANGE", 200),
    ("BELOW_UARL", 230), ("RECONCILIATION", 280), ("DATA_ERROR", 230),
    ("UNAUTHORISED", 230), ("AFTER_REPAIR", 220), ("PRESSURE_MANAGED", 250),
]

EXPECTED_FLAG_CODES = (
    "TELEMETRY_GAP", "METER_FLATLINE", "NEGATIVE_NET_NIGHT_FLOW",
    "BURST_SUSPECTED", "BURST_SUSTAINED", "REPAIR_OVERDUE",
    "LARGE_USER_EVENT_EXPLAINS_STEP", "LEAKAGE_ABOVE_TARGET",
    "HIGH_LEAKAGE_PER_KM", "EXCESS_PRESSURE", "PRESSURE_BELOW_MINIMUM",
    "NON_HOUSEHOLD_NIGHT_USE_IMPLAUSIBLE", "MNF_EXCEEDS_DAILY_MEAN",
    "BOUNDARY_VALVE_SUSPECTED_OPEN", "METER_BELOW_MINIMUM_FLOW",
    "METER_ABOVE_MAXIMUM_FLOW", "BELOW_UNAVOIDABLE_LEAKAGE",
    "RECONCILIATION_GAP", "DATA_HANDLING_ERROR_MATERIAL",
    "UNAUTHORISED_CONSUMPTION_MATERIAL", "LEAKAGE_ROSE_AFTER_REPAIR",
    "PRESSURE_MANAGEMENT_ACTIVE",
)


# --------------------------------------------------------------------------- #
# The leakage methods (identical to the service's)                            #
# --------------------------------------------------------------------------- #
def legitimate_night_use_m3_per_hour(occupied_properties: int,
                                     non_household_m3_per_hour: float) -> float:
    """What is genuinely being used in the zone at two in the morning.

    Two components and not one. Nearly every property uses a trickle -- a cistern
    refilling, an ice maker -- and the industry figure for that is small and well
    established. A minority of properties have something that runs properly at
    night, and leaving them out is what makes a clean zone look like a leaking
    one.
    """
    ordinary = (occupied_properties
                * HOUSEHOLD_NIGHT_USE_LITRES_PER_PROPERTY_HOUR / 1000.0)
    exceptional = (occupied_properties * EXCEPTIONAL_NIGHT_USER_SHARE
                   * EXCEPTIONAL_NIGHT_USE_LITRES_PER_HOUR / 1000.0)
    return ordinary + exceptional + non_household_m3_per_hour


def night_day_factor(shape: list[float], night_hour: int, n1: float) -> float:
    """The hours-per-day the night leakage rate is worth.

    Leakage is not constant through the day: it follows pressure, and pressure is
    highest when demand is lowest, which is exactly when the night flow is
    measured. Multiplying a night rate by twenty-four would therefore overstate
    the day. The night-day factor is the sum over the day of the pressure ratio
    raised to the leakage exponent, which is dimensionally hours and is almost
    always less than twenty-four.
    """
    reference = shape[night_hour]
    if reference <= 0.0:
        return 24.0
    return sum((value / reference) ** n1 for value in shape)


def unavoidable_real_losses_litres_per_day(mains_km: float, connections: int,
                                           private_pipe_km: float,
                                           pressure_m: float) -> float:
    """The International Water Association's unavoidable annual real losses.

    Three terms because leakage comes from three places -- the mains, the
    connections and the private pipe between the main and the meter -- and the
    whole thing scales with pressure, because every leak does.
    """
    return ((UARL_MAINS_COEFFICIENT * mains_km
             + UARL_CONNECTION_COEFFICIENT * connections
             + UARL_PRIVATE_PIPE_COEFFICIENT * private_pipe_km) * pressure_m)


def pressure_corrected(leakage: float, from_pressure_m: float,
                       to_pressure_m: float, n1: float) -> float:
    """What the same leaks would lose at a different pressure.

    The FAVAD relationship, which is a power law and not a proportion. Treating it
    as a proportion -- ten per cent less pressure, ten per cent less leakage --
    understates what pressure management is worth on a flexible network and
    overstates it on a rigid one, and those are the two cases the exponent exists
    to separate.
    """
    if from_pressure_m <= 0.0:
        return leakage
    return leakage * (max(0.0, to_pressure_m) / from_pressure_m) ** n1


def ili_band(index: float | None) -> str | None:
    if index is None:
        return None
    for name, low, high, _ in ILI_BANDS:
        if index >= low and (high is None or index < high):
            return name
    return ILI_BANDS[-1][0]


def median(values: list[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


# --------------------------------------------------------------------------- #
# Reference section builders                                                  #
# --------------------------------------------------------------------------- #
def build_balance_components() -> list[dict[str, Any]]:
    return [{"component": name, "parent": parent, "note": note}
            for name, parent, note in BALANCE_COMPONENTS]


def build_ili_bands() -> list[dict[str, Any]]:
    return [{"band": name, "index_from": low, "index_to": high,
             "note": note} for name, low, high, note in ILI_BANDS]


def build_n1_exponents() -> list[dict[str, Any]]:
    return [{"regime": name, "exponent": value, "note": note}
            for name, value, note in N1_EXPONENTS]


def build_meter_classes() -> list[dict[str, Any]]:
    out = []
    for name, ratio, low_error, high_error in METER_CLASSES:
        out.append({
            "meter_class": name, "flow_ratio": ratio,
            "under_registration_below_q2": low_error,
            "permitted_error_pct_above_q2": high_error,
            "note": f"{name}: measures accurately down to one {ratio:.0f}th of its "
                    f"permanent flow; below that it under-registers by about "
                    f"{low_error:.0%}.",
        })
    return out


def build_pipe_materials() -> list[dict[str, Any]]:
    return [{"material": name, "bursts_per_km_year": rate, "leakage_regime": regime,
             "typical_laid_year": year,
             "note": f"{name}: about {rate} bursts a kilometre a year, leaking as "
                     f"{regime.lower().replace('_', ' ')}."}
            for name, rate, regime, year in PIPE_MATERIALS]


def build_diurnal_shapes() -> list[dict[str, Any]]:
    return [{"shape": name, "hourly_pressure_multiple": list(values),
             "note": f"{name}: pressure peaks overnight at "
                     f"{max(values):.2f} times the daily average and troughs at "
                     f"{min(values):.2f}."}
            for name, values in DIURNAL_SHAPES]


def build_zones(rng: random.Random) -> list[dict[str, Any]]:
    exponents = {name: value for name, value, _ in N1_EXPONENTS}
    materials = {name: (rate, regime) for name, rate, regime, _ in PIPE_MATERIALS}
    classes = [row[0] for row in METER_CLASSES]
    out = []
    for index in range(ZONE_COUNT):
        first = ZONE_FIRST[index % len(ZONE_FIRST)]
        kind = ZONE_KIND[(index // len(ZONE_FIRST)) % len(ZONE_KIND)]
        if kind == "RURAL":
            properties = rng.randint(220, 900)
            mains_km = round(properties * rng.uniform(0.022, 0.040), 2)
        elif kind == "COMMERCIAL":
            properties = rng.randint(300, 1400)
            mains_km = round(properties * rng.uniform(0.010, 0.019), 2)
        else:
            properties = rng.randint(700, 3200)
            mains_km = round(properties * rng.uniform(0.008, 0.016), 2)
        void = int(properties * rng.uniform(0.02, 0.07))
        occupied = properties - void
        connections = int(properties * rng.uniform(0.92, 1.03))
        private_pipe_km = round(connections * rng.uniform(0.010, 0.019), 3)
        material = rng.choice(list(materials))
        regime = materials[material][1]
        average_pressure = round(rng.uniform(20.0, 46.0), 1)
        critical_point = round(average_pressure * rng.uniform(0.55, 0.85), 1)
        required = round(MINIMUM_SERVICE_PRESSURE_M + rng.uniform(4.0, 16.0), 1)
        non_household_daily = round(properties * rng.uniform(0.04, 0.55)
                                    * (3.2 if kind == "COMMERCIAL" else 1.0), 2)
        # Size the inlet meter for the zone it serves: its permanent flow is a
        # multiple of the mean demand, so the day's peak sits inside its range and
        # the night trough sits above its lowest accurate flow. A meter sized off
        # the property count alone is a meter that spends half the year out of
        # range on paper.
        expected_daily = (occupied * 0.27 + non_household_daily
                          + properties * 0.23)
        permanent_flow = round(max(10.0, expected_daily / 24.0 * 2.8), 1)
        out.append({
            "dma_id": f"DMA-{index + 3001}",
            "name": f"{first} {kind.split('_')[0].title()} {index + 1:03d}",
            "zone_type": kind,
            "diurnal_shape": kind,
            "properties": properties,
            "void_properties": void,
            "occupied_properties": occupied,
            "service_connections": connections,
            "mains_length_km": mains_km,
            "private_pipe_length_km": private_pipe_km,
            "dominant_material": material,
            "leakage_regime": regime,
            "n1_exponent": exponents[regime],
            "average_zone_pressure_m": average_pressure,
            "critical_point_pressure_m": critical_point,
            "required_pressure_m": required,
            "inlet_meter_class": rng.choice(classes),
            "inlet_meter_permanent_flow_m3_per_hour": permanent_flow,
            "non_household_daily_use_m3": non_household_daily,
            "note": f"{first}: {properties} properties on {mains_km} km of "
                    f"{material.lower().replace('_', ' ')}, average pressure "
                    f"{average_pressure} m.",
        })
    return out


# --------------------------------------------------------------------------- #
# The record set: one row per zone per day                                    #
# --------------------------------------------------------------------------- #
LOW_FLOW_CONSUMPTION_SHARE = 0.25


def meter_under_registration_m3(billed_metered_m3: float,
                                meter_class: dict[str, Any]) -> float:
    """What the customer meters failed to record.

    A meter is accurate between its lowest and highest rated flows and
    under-registers below the lower one. A quarter of household consumption
    arrives as a trickle, so a quarter of it is measured by a meter that is
    outside its own accuracy class -- which is apparent loss, not leakage, and
    belongs on the other side of the water balance.
    """
    return (billed_metered_m3 * LOW_FLOW_CONSUMPTION_SHARE
            * meter_class["under_registration_below_q2"])


def scenario_queue(count: int, rng: random.Random) -> list[str]:
    total = sum(weight for _, weight in SCENARIO_WEIGHTS)
    out: list[str] = []
    for name, weight in SCENARIO_WEIGHTS:
        if name == "CLEAN":
            continue
        out.extend([name] * int(round(count * weight / total)))
    while len(out) > count:
        out.pop()
    out.extend(["CLEAN"] * (count - len(out)))
    rng.shuffle(out)
    return out


def build_zone_days(rng: random.Random, zones: list[dict[str, Any]],
                    meter_classes: list[dict[str, Any]], count: int,
                    anchor: datetime) -> list[dict[str, Any]]:
    """Log every zone's night window, day by day, in order.

    The night window is settled first and the day's water balance is built on top
    of it, not the other way round. That ordering is the whole point: the volume
    put into the zone has to equal what was used plus what was lost, and what was
    lost is whatever the night flow says it was. Building the balance first and
    then adjusting the readings would leave every scaled record quietly
    unreconcilable.
    """
    shapes = {name: values for name, values in DIURNAL_SHAPES}
    classes = {row["meter_class"]: row for row in meter_classes}
    days = max(1, count // len(zones))
    queue = scenario_queue(count, rng)
    cursor = 0
    start = datetime.combine(anchor.date(), time(0, 0), tzinfo=timezone.utc)
    out: list[dict[str, Any]] = []
    index = 0

    for zone in zones:
        shape = shapes[zone["diurnal_shape"]]
        factor = night_day_factor(shape, NIGHT_WINDOW_START_HOUR,
                                  zone["n1_exponent"])
        unavoidable = unavoidable_real_losses_litres_per_day(
            zone["mains_length_km"], zone["service_connections"],
            zone["private_pipe_length_km"], zone["average_zone_pressure_m"])
        target_index = rng.uniform(0.8, 4.0)
        night_rate = target_index * unavoidable / 1000.0 / factor
        household_daily = zone["occupied_properties"] * rng.uniform(0.21, 0.33)
        meter_class = classes[zone["inlet_meter_class"]]
        burst_until = -1
        burst_size = 0.0

        for day in range(days):
            if len(out) >= count:
                break
            scenario = queue[cursor % len(queue)]
            cursor += 1
            reading_date = (start + timedelta(days=day)).date().isoformat()

            if scenario == "LONG_BURST" and burst_until < day:
                burst_until = day + rng.randint(12, 18)
                burst_size = night_rate * rng.uniform(0.9, 2.4) + 2.0
            elif scenario == "BURST":
                burst_until = max(burst_until, day)
                burst_size = night_rate * rng.uniform(0.8, 2.0) + 2.0

            # ---- what the zone is losing tonight --------------------------- #
            leak = night_rate * rng.uniform(0.94, 1.07)
            if day <= burst_until:
                leak += burst_size
            if scenario == "BELOW_UARL":
                leak = unavoidable / 1000.0 / factor * rng.uniform(0.35, 0.8)
            elif scenario == "AFTER_REPAIR":
                leak = night_rate * rng.uniform(1.6, 2.8)
            elif scenario == "LARGE_USER":
                leak += night_rate * rng.uniform(0.9, 2.0) + 2.0
            elif scenario == "HIGH_LEAKAGE":
                leak = (LEAKAGE_TARGET_LITRES_PER_PROPERTY_DAY
                        * zone["properties"] / 1000.0
                        * rng.uniform(1.25, 2.2) / factor)
            elif scenario == "HIGH_PER_KM":
                leak = (LEAKAGE_TARGET_M3_PER_KM_DAY * zone["mains_length_km"]
                        * rng.uniform(1.25, 2.2) / factor)

            night_share = rng.uniform(0.2, 0.6)
            non_household_night = (zone["non_household_daily_use_m3"] / 24.0
                                   * night_share)
            if scenario == "IMPLAUSIBLE_NIGHT_USE":
                non_household_night = (zone["non_household_daily_use_m3"]
                                       * NON_HOUSEHOLD_NIGHT_SHARE_LIMIT
                                       * rng.uniform(1.4, 3.5)) + 0.4
            legitimate = legitimate_night_use_m3_per_hour(
                zone["occupied_properties"], non_household_night)
            minimum_night_flow = leak + legitimate
            if scenario == "NEGATIVE_NNF":
                minimum_night_flow = legitimate * rng.uniform(0.55, 0.9)
            elif scenario == "UNDER_RANGE":
                floor = (zone["inlet_meter_permanent_flow_m3_per_hour"]
                         / meter_class["flow_ratio"])
                minimum_night_flow = floor * rng.uniform(0.3, 0.9)

            readings = [round(minimum_night_flow + rng.uniform(0.02, 0.9), 4)
                        for _ in range(NIGHT_WINDOW_READINGS)]
            readings[rng.randrange(NIGHT_WINDOW_READINGS)] = round(
                minimum_night_flow, 4)
            if scenario == "FLATLINE":
                readings = [round(minimum_night_flow, 4)] * NIGHT_WINDOW_READINGS
            if scenario == "TELEMETRY_GAP":
                for _ in range(rng.randint(1, 4)):
                    readings[rng.randrange(NIGHT_WINDOW_READINGS)] = None

            # ---- and therefore what the day's balance has to carry ---------- #
            present = [value for value in readings if value is not None]
            observed = min(present)
            daily_leakage = max(0.0, observed - legitimate) * factor

            non_household_daily = (zone["non_household_daily_use_m3"]
                                   * rng.uniform(0.9, 1.1))
            gross = household_daily + non_household_daily
            billed_metered = round(gross * rng.uniform(0.62, 0.82), 3)
            billed_unmetered = round(gross * rng.uniform(0.12, 0.30), 3)
            unbilled_metered = round(gross * rng.uniform(0.004, 0.012), 3)
            unbilled_unmetered = round(gross * rng.uniform(0.004, 0.016), 3)
            authorised = (billed_metered + billed_unmetered + unbilled_metered
                          + unbilled_unmetered)
            unauthorised = round(authorised * rng.uniform(0.001, 0.006), 4)
            data_error = round(authorised * rng.uniform(0.0005, 0.005), 4)
            if scenario == "UNAUTHORISED":
                unauthorised = round(authorised * rng.uniform(0.02, 0.06), 4)
            elif scenario == "DATA_ERROR":
                data_error = round(authorised * rng.uniform(0.025, 0.07), 4)
            under_registration = meter_under_registration_m3(billed_metered,
                                                             meter_class)
            daily_input = (authorised + unauthorised + data_error
                           + under_registration + daily_leakage)
            if scenario == "RECONCILIATION":
                daily_input *= rng.uniform(1.09, 1.26)
            elif scenario == "VALVE_OPEN":
                daily_input *= rng.uniform(1.55, 2.3)
            elif scenario == "MNF_ABOVE_MEAN":
                daily_input = observed * 24.0 * rng.uniform(0.55, 0.9)

            pressure = zone["average_zone_pressure_m"] * rng.uniform(0.96, 1.04)
            if scenario == "EXCESS_PRESSURE":
                pressure = (zone["required_pressure_m"] + PRESSURE_HEADROOM_M) \
                    * rng.uniform(1.12, 1.5)
            managed = scenario == "PRESSURE_MANAGED"
            if managed:
                pressure = max(zone["required_pressure_m"] + 2.0,
                               pressure * rng.uniform(0.72, 0.88))
            if scenario == "LOW_PRESSURE":
                pressure = (MINIMUM_SERVICE_PRESSURE_M * rng.uniform(0.4, 0.95)
                            / (min(shape) * zone["critical_point_pressure_m"]
                               / zone["average_zone_pressure_m"]))
            night_pressure = pressure * shape[NIGHT_WINDOW_START_HOUR]

            peak_flow = daily_input / 24.0 * rng.uniform(1.5, 2.1)
            if scenario == "OVER_RANGE":
                peak_flow = (zone["inlet_meter_permanent_flow_m3_per_hour"]
                             * rng.uniform(1.35, 2.2))

            out.append({
                "zone_day_id": f"ZD-{index + 900001}",
                "dma_id": zone["dma_id"],
                "reading_date": reading_date,
                "night_flow_readings_m3_per_hour": readings,
                "daily_input_m3": round(daily_input, 3),
                "peak_flow_m3_per_hour": round(peak_flow, 3),
                "average_zone_pressure_m": round(pressure, 2),
                "night_pressure_m": round(night_pressure, 2),
                "non_household_night_use_m3_per_hour": round(non_household_night,
                                                             4),
                "billed_metered_m3": billed_metered,
                "billed_unmetered_m3": billed_unmetered,
                "unbilled_metered_m3": unbilled_metered,
                "unbilled_unmetered_m3": unbilled_unmetered,
                "unauthorised_consumption_m3": unauthorised,
                "data_transfer_error_m3": data_error,
                "large_user_event": scenario == "LARGE_USER",
                "pressure_managed": managed,
                "repair_completed": scenario == "AFTER_REPAIR" and day > 2,
                "synthetic_scenario": scenario,
                "synthetic_expected_flags": [],
            })
            index += 1
    return out


SUPPLY_PIPE_LOSS_M3_PER_DAY = 0.21
MAINS_REPLACEMENT_RECOVERY = 0.85


def build_interventions(rng: random.Random, zones: list[dict[str, Any]]
                        ) -> list[dict[str, Any]]:
    """The schemes available in each zone, as parameters rather than as savings.

    What a scheme saves depends on how much the zone is leaking now, which is not
    known until the night flows have been read. So the file carries what the
    scheme would do -- the head it would hold, the kilometres it would survey or
    replace -- and the saving is worked out from that against the measured
    leakage. A stored saving would be a number nobody could check.
    """
    costs = {name: cost for name, cost, _ in INTERVENTION_TYPES}
    out = []
    index = 0
    for zone in zones:
        for name, _, _ in INTERVENTION_TYPES:
            if rng.random() > 0.72:
                continue
            target = None
            coverage = None
            replacement = None
            connections = None
            if name == "PRESSURE_MANAGEMENT":
                target = round(max(zone["required_pressure_m"] + 1.0,
                                   zone["average_zone_pressure_m"]
                                   * rng.uniform(0.6, 0.92)), 1)
                cost = costs[name] * rng.uniform(0.75, 1.6)
            elif name == "ACTIVE_LEAKAGE_CONTROL":
                coverage = round(rng.uniform(0.35, 0.8), 3)
                cost = costs[name] * zone["mains_length_km"] * coverage
            elif name == "MAINS_REPLACEMENT":
                replacement = round(zone["mains_length_km"]
                                    * rng.uniform(0.08, 0.35), 3)
                cost = costs[name] * replacement
            else:
                connections = int(zone["service_connections"]
                                  * rng.uniform(0.02, 0.09))
                cost = costs[name] * max(1, connections)
            out.append({
                "intervention_id": f"INT-{index + 60001}",
                "dma_id": zone["dma_id"],
                "intervention_type": name,
                "capital_cost_gbp": round(cost, 2),
                "target_pressure_m": target,
                "detection_coverage": coverage,
                "replacement_km": replacement,
                "connections_treated": connections,
                "lifetime_years": rng.choice([8, 10, 12, 15, 20]),
                "note": f"{name.replace('_', ' ').title()} in {zone['dma_id']}.",
            })
            index += 1
    return out


def intervention_saving_m3_per_day(intervention: dict[str, Any],
                                   zone: dict[str, Any], leakage_m3_per_day: float,
                                   unavoidable_litres_per_day: float) -> float:
    """What a scheme would save, worked out against what the zone leaks now.

    Pressure management is a power law, not a proportion. Active leakage control
    can only recover what is recoverable, so it works on the excess over the
    unavoidable level and not on the whole of it. Replacing a share of the mains
    recovers a share of the leakage, less what the new pipe will still lose.
    """
    kind = intervention["intervention_type"]
    if kind == "PRESSURE_MANAGEMENT":
        target = intervention["target_pressure_m"]
        if target is None or target < zone["required_pressure_m"]:
            return 0.0
        after = pressure_corrected(leakage_m3_per_day,
                                   zone["average_zone_pressure_m"], target,
                                   zone["n1_exponent"])
        return max(0.0, leakage_m3_per_day - after)
    if kind == "ACTIVE_LEAKAGE_CONTROL":
        coverage = intervention["detection_coverage"] or 0.0
        recoverable = max(0.0, leakage_m3_per_day
                          - unavoidable_litres_per_day / 1000.0)
        return recoverable * coverage
    if kind == "MAINS_REPLACEMENT":
        replaced = intervention["replacement_km"] or 0.0
        if zone["mains_length_km"] <= 0.0:
            return 0.0
        share = min(1.0, replaced / zone["mains_length_km"])
        return leakage_m3_per_day * share * MAINS_REPLACEMENT_RECOVERY
    connections = intervention["connections_treated"] or 0
    return min(leakage_m3_per_day, connections * SUPPLY_PIPE_LOSS_M3_PER_DAY)


# --------------------------------------------------------------------------- #
# Derived truth: the same methods the service applies                         #
# --------------------------------------------------------------------------- #
def evaluate_zone_day(record: dict[str, Any], zone: dict[str, Any],
                      meter_class: dict[str, Any], shape: list[float],
                      history: list[dict[str, Any]]) -> dict[str, Any]:
    """One zone-day, read against its own numbers and the zone's own history."""
    raw = record["night_flow_readings_m3_per_hour"]
    present = [value for value in raw if value is not None]
    gaps = len(raw) - len(present)
    minimum_night_flow = min(present) if present else None
    flatline = len(present) >= 2 and max(present) == min(present)
    legitimate = legitimate_night_use_m3_per_hour(
        zone["occupied_properties"],
        record["non_household_night_use_m3_per_hour"])
    factor = night_day_factor(shape, NIGHT_WINDOW_START_HOUR,
                              zone["n1_exponent"])
    net_night_flow = (None if minimum_night_flow is None
                      else minimum_night_flow - legitimate)
    daily_leakage = (0.0 if net_night_flow is None
                     else max(0.0, net_night_flow) * factor)
    unavoidable = unavoidable_real_losses_litres_per_day(
        zone["mains_length_km"], zone["service_connections"],
        zone["private_pipe_length_km"], record["average_zone_pressure_m"])

    authorised = (record["billed_metered_m3"] + record["billed_unmetered_m3"]
                  + record["unbilled_metered_m3"]
                  + record["unbilled_unmetered_m3"])
    under_registration = meter_under_registration_m3(record["billed_metered_m3"],
                                                     meter_class)
    apparent = (record["unauthorised_consumption_m3"] + under_registration
                + record["data_transfer_error_m3"])
    top_down = record["daily_input_m3"] - authorised - apparent
    divergence = (abs(top_down - daily_leakage) / record["daily_input_m3"]
                  if record["daily_input_m3"] > 0 else 0.0)

    clean = [row for row in history if not row["burst_suspected"]
             and row["net_night_flow"] is not None][-BASELINE_DAYS:]
    baseline = median([row["net_night_flow"] for row in clean]) if len(clean) >= 5 \
        else None
    inputs = [row["daily_input"] for row in history][-BASELINE_DAYS:]
    input_baseline = median(inputs) if len(inputs) >= 5 else None
    step = (None if baseline is None or net_night_flow is None
            else net_night_flow - baseline)
    stepped = (step is not None
               and step > max(BURST_ABSOLUTE_THRESHOLD_M3_PER_HOUR,
                              BURST_RELATIVE_THRESHOLD * max(0.0, baseline)))
    suspected = stepped and not record["large_user_event"]
    run = 1 if suspected else 0
    if suspected:
        for row in reversed(history):
            if row["burst_suspected"]:
                run += 1
            else:
                break
    permanent = zone["inlet_meter_permanent_flow_m3_per_hour"]
    previous = history[-1] if history else None
    return {
        "readings_present": len(present),
        "telemetry_gaps": gaps,
        "flatline": flatline,
        "minimum_night_flow": minimum_night_flow,
        "legitimate_night_use": legitimate,
        "net_night_flow": net_night_flow,
        "night_day_factor": factor,
        "daily_leakage_m3": daily_leakage,
        "leakage_litres_per_property_day": (daily_leakage * 1000.0
                                            / max(1, zone["properties"])),
        "leakage_m3_per_km_day": (daily_leakage
                                  / max(1e-9, zone["mains_length_km"])),
        "unavoidable_litres_per_day": unavoidable,
        "daily_ili": (daily_leakage * 1000.0 / unavoidable
                      if unavoidable > 0 else None),
        "authorised_consumption": authorised,
        "meter_under_registration": under_registration,
        "apparent_losses": apparent,
        "top_down_real_losses": top_down,
        "reconciliation_divergence": divergence,
        "daily_input": record["daily_input_m3"],
        "baseline_net_night_flow": baseline,
        "baseline_daily_input": input_baseline,
        "step_m3_per_hour": step,
        "burst_suspected": suspected,
        "burst_run_days": run,
        "critical_point_minimum_m": (record["average_zone_pressure_m"]
                                     * min(shape)
                                     * zone["critical_point_pressure_m"]
                                     / zone["average_zone_pressure_m"]),
        "meter_minimum_flow": permanent / meter_class["flow_ratio"],
        "meter_maximum_flow": permanent * 1.25,
        "previous_net_night_flow": (previous["net_night_flow"] if previous
                                    else None),
    }


def derive_flags(record: dict[str, Any], zone: dict[str, Any],
                 view: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if view["telemetry_gaps"] > 0:
        flags.append("TELEMETRY_GAP")
    if view["flatline"]:
        flags.append("METER_FLATLINE")
    if view["net_night_flow"] is not None and view["net_night_flow"] < 0.0:
        flags.append("NEGATIVE_NET_NIGHT_FLOW")
    if view["burst_suspected"]:
        flags.append("BURST_SUSPECTED")
        if view["burst_run_days"] >= AWARENESS_DAYS:
            flags.append("BURST_SUSTAINED")
        if view["burst_run_days"] > REPAIR_TARGET_DAYS:
            flags.append("REPAIR_OVERDUE")
    if record["large_user_event"] and view["step_m3_per_hour"] is not None \
            and view["step_m3_per_hour"] > max(
                BURST_ABSOLUTE_THRESHOLD_M3_PER_HOUR,
                BURST_RELATIVE_THRESHOLD
                * max(0.0, view["baseline_net_night_flow"] or 0.0)):
        flags.append("LARGE_USER_EVENT_EXPLAINS_STEP")
    if view["leakage_litres_per_property_day"] \
            > LEAKAGE_TARGET_LITRES_PER_PROPERTY_DAY:
        flags.append("LEAKAGE_ABOVE_TARGET")
    if view["leakage_m3_per_km_day"] > LEAKAGE_TARGET_M3_PER_KM_DAY:
        flags.append("HIGH_LEAKAGE_PER_KM")
    if record["average_zone_pressure_m"] \
            > zone["required_pressure_m"] + PRESSURE_HEADROOM_M:
        flags.append("EXCESS_PRESSURE")
    if view["critical_point_minimum_m"] < MINIMUM_SERVICE_PRESSURE_M:
        flags.append("PRESSURE_BELOW_MINIMUM")
    if record["non_household_night_use_m3_per_hour"] \
            > zone["non_household_daily_use_m3"] * NON_HOUSEHOLD_NIGHT_SHARE_LIMIT:
        flags.append("NON_HOUSEHOLD_NIGHT_USE_IMPLAUSIBLE")
    if view["minimum_night_flow"] is not None and record["daily_input_m3"] > 0 \
            and view["minimum_night_flow"] > record["daily_input_m3"] / 24.0:
        flags.append("MNF_EXCEEDS_DAILY_MEAN")
    if view["baseline_daily_input"] is not None \
            and view["baseline_net_night_flow"] is not None \
            and view["net_night_flow"] is not None \
            and record["daily_input_m3"] > view["baseline_daily_input"] * 1.45 \
            and view["net_night_flow"] \
            <= view["baseline_net_night_flow"] * 1.15:
        flags.append("BOUNDARY_VALVE_SUSPECTED_OPEN")
    if view["minimum_night_flow"] is not None \
            and view["minimum_night_flow"] < view["meter_minimum_flow"]:
        flags.append("METER_BELOW_MINIMUM_FLOW")
    if record["peak_flow_m3_per_hour"] > view["meter_maximum_flow"]:
        flags.append("METER_ABOVE_MAXIMUM_FLOW")
    if view["daily_leakage_m3"] * 1000.0 < view["unavoidable_litres_per_day"]:
        flags.append("BELOW_UNAVOIDABLE_LEAKAGE")
    if view["reconciliation_divergence"] > RECONCILIATION_TOLERANCE:
        flags.append("RECONCILIATION_GAP")
    if record["daily_input_m3"] > 0 and record["data_transfer_error_m3"] \
            / record["daily_input_m3"] > DATA_ERROR_TOLERANCE:
        flags.append("DATA_HANDLING_ERROR_MATERIAL")
    if record["daily_input_m3"] > 0 and record["unauthorised_consumption_m3"] \
            / record["daily_input_m3"] > UNAUTHORISED_TOLERANCE:
        flags.append("UNAUTHORISED_CONSUMPTION_MATERIAL")
    if record["repair_completed"] and view["previous_net_night_flow"] is not None \
            and view["net_night_flow"] is not None \
            and view["net_night_flow"] > view["previous_net_night_flow"] * 1.15:
        flags.append("LEAKAGE_ROSE_AFTER_REPAIR")
    if record["pressure_managed"]:
        flags.append("PRESSURE_MANAGEMENT_ACTIVE")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    component_rows = build_balance_components()
    band_rows = build_ili_bands()
    exponent_rows = build_n1_exponents()
    class_rows = build_meter_classes()
    material_rows = build_pipe_materials()
    shape_rows = build_diurnal_shapes()
    zone_rows = build_zones(rng)
    day_rows = build_zone_days(rng, zone_rows, class_rows, count, anchor)
    intervention_rows = build_interventions(rng, zone_rows)

    zones = {zone["dma_id"]: zone for zone in zone_rows}
    classes = {row["meter_class"]: row for row in class_rows}
    shapes = {name: values for name, values in DIURNAL_SHAPES}

    by_zone: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in day_rows:
        by_zone[record["dma_id"]].append(record)
    for owned in by_zone.values():
        owned.sort(key=lambda r: (r["reading_date"], r["zone_day_id"]))

    for dma_id, owned in by_zone.items():
        zone = zones[dma_id]
        shape = shapes[zone["diurnal_shape"]]
        meter_class = classes[zone["inlet_meter_class"]]
        history: list[dict[str, Any]] = []
        for record in owned:
            view = evaluate_zone_day(record, zone, meter_class, shape, history)
            record["synthetic_expected_flags"] = derive_flags(record, zone, view)
            history.append(view)

    policy = {
        "name": "District night flow, the standard water balance and the "
                "economic level of leakage",
        "standard": "International Water Association standard water balance and "
                    "performance indicators: unavoidable annual real losses from "
                    "the three-term formula, the infrastructure leakage index and "
                    "its World Bank Institute banding, the FAVAD pressure-leakage "
                    "relationship, and minimum night flow analysis with legitimate "
                    "night use and a night-day factor.",
        "as_of_utc": iso_utc(anchor),
        "first_reading_date": day_rows[0]["reading_date"],
        "last_reading_date": max(r["reading_date"] for r in day_rows),
        "night_window_start_hour": NIGHT_WINDOW_START_HOUR,
        "night_window_readings": NIGHT_WINDOW_READINGS,
        "reading_interval_minutes": READING_MINUTES,
        "household_night_use_litres_per_property_hour":
            HOUSEHOLD_NIGHT_USE_LITRES_PER_PROPERTY_HOUR,
        "exceptional_night_user_share": EXCEPTIONAL_NIGHT_USER_SHARE,
        "exceptional_night_use_litres_per_hour":
            EXCEPTIONAL_NIGHT_USE_LITRES_PER_HOUR,
        "uarl_mains_coefficient": UARL_MAINS_COEFFICIENT,
        "uarl_connection_coefficient": UARL_CONNECTION_COEFFICIENT,
        "uarl_private_pipe_coefficient": UARL_PRIVATE_PIPE_COEFFICIENT,
        "minimum_service_pressure_m": MINIMUM_SERVICE_PRESSURE_M,
        "pressure_headroom_m": PRESSURE_HEADROOM_M,
        "burst_absolute_threshold_m3_per_hour":
            BURST_ABSOLUTE_THRESHOLD_M3_PER_HOUR,
        "burst_relative_threshold": BURST_RELATIVE_THRESHOLD,
        "baseline_days": BASELINE_DAYS,
        "awareness_days": AWARENESS_DAYS,
        "repair_target_days": REPAIR_TARGET_DAYS,
        "leakage_target_litres_per_property_day":
            LEAKAGE_TARGET_LITRES_PER_PROPERTY_DAY,
        "leakage_target_m3_per_km_day": LEAKAGE_TARGET_M3_PER_KM_DAY,
        "reconciliation_tolerance": RECONCILIATION_TOLERANCE,
        "data_error_tolerance": DATA_ERROR_TOLERANCE,
        "unauthorised_tolerance": UNAUTHORISED_TOLERANCE,
        "non_household_night_share_limit": NON_HOUSEHOLD_NIGHT_SHARE_LIMIT,
        "low_flow_consumption_share": LOW_FLOW_CONSUMPTION_SHARE,
        "supply_pipe_loss_m3_per_day": SUPPLY_PIPE_LOSS_M3_PER_DAY,
        "mains_replacement_recovery": MAINS_REPLACEMENT_RECOVERY,
        "programme_cost_unit_gbp": PROGRAMME_COST_UNIT_GBP,
        "notes": "The water balance structure, the unavoidable loss formula, the "
                 "leakage index banding, the pressure-leakage exponents, the "
                 "meter accuracy classes and the household night use figure are "
                 "published standards. The zones, their assets, every reading and "
                 "every scheme are invented.",
    }

    return {
        "policy": policy,
        "balance_components": component_rows,
        "ili_bands": band_rows,
        "n1_exponents": exponent_rows,
        "meter_classes": class_rows,
        "pipe_materials": material_rows,
        "diurnal_shapes": shape_rows,
        "dmas": zone_rows,
        "interventions": intervention_rows,
        "zone_days": day_rows,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, a closed balance."""
    zones = {zone["dma_id"]: zone for zone in body["dmas"]}
    classes = {row["meter_class"] for row in body["meter_classes"]}
    shapes = {row["shape"] for row in body["diurnal_shapes"]}
    materials = {row["material"] for row in body["pipe_materials"]}
    regimes = {row["regime"]: row["exponent"] for row in body["n1_exponents"]}
    if len(zones) != len(body["dmas"]):
        raise AssertionError("duplicate zone")
    parents = {row["component"] for row in body["balance_components"]}
    for row in body["balance_components"]:
        if row["parent"] is not None and row["parent"] not in parents:
            raise AssertionError(f"{row['component']}: unknown parent")
    for zone in body["dmas"]:
        if zone["occupied_properties"] + zone["void_properties"] \
                != zone["properties"]:
            raise AssertionError(f"{zone['dma_id']}: properties do not add up")
        if zone["inlet_meter_class"] not in classes:
            raise AssertionError(f"{zone['dma_id']}: unknown meter class")
        if zone["diurnal_shape"] not in shapes:
            raise AssertionError(f"{zone['dma_id']}: unknown shape")
        if zone["dominant_material"] not in materials:
            raise AssertionError(f"{zone['dma_id']}: unknown material")
        if zone["n1_exponent"] != regimes.get(zone["leakage_regime"]):
            raise AssertionError(f"{zone['dma_id']}: the exponent does not match "
                                 "the regime")
        if zone["mains_length_km"] <= 0 or zone["service_connections"] <= 0:
            raise AssertionError(f"{zone['dma_id']}: an impossible zone")
        if zone["critical_point_pressure_m"] > zone["average_zone_pressure_m"]:
            raise AssertionError(f"{zone['dma_id']}: the critical point is above "
                                 "the average")
    for row in body["interventions"]:
        if row["dma_id"] not in zones:
            raise AssertionError(f"{row['intervention_id']}: unknown zone")
        if row["capital_cost_gbp"] <= 0:
            raise AssertionError(f"{row['intervention_id']}: a free scheme")
        if row["intervention_type"] == "PRESSURE_MANAGEMENT" \
                and row["target_pressure_m"] is None:
            raise AssertionError(f"{row['intervention_id']}: no target pressure")
    seen = set()
    pairs = set()
    for record in body["zone_days"]:
        identifier = record["zone_day_id"]
        if identifier in seen:
            raise AssertionError(f"duplicate zone-day {identifier}")
        seen.add(identifier)
        if record["dma_id"] not in zones:
            raise AssertionError(f"{identifier}: unknown zone")
        key = (record["dma_id"], record["reading_date"])
        if key in pairs:
            raise AssertionError(f"{identifier}: a second reading for the same "
                                 "zone on the same day")
        pairs.add(key)
        readings = record["night_flow_readings_m3_per_hour"]
        if len(readings) != NIGHT_WINDOW_READINGS:
            raise AssertionError(f"{identifier}: the night window is the wrong "
                                 "length")
        if all(value is None for value in readings):
            raise AssertionError(f"{identifier}: no readings at all")
        if record["daily_input_m3"] <= 0:
            raise AssertionError(f"{identifier}: no water went in")
        if record["average_zone_pressure_m"] <= 0:
            raise AssertionError(f"{identifier}: no pressure")
        for flag in record["synthetic_expected_flags"]:
            if flag not in EXPECTED_FLAG_CODES:
                raise AssertionError(f"{identifier}: {flag} is not declared")
    fired = {flag for record in body["zone_days"]
             for flag in record["synthetic_expected_flags"]}
    unreachable = sorted(set(EXPECTED_FLAG_CODES) - fired)
    if unreachable:
        raise AssertionError(f"findings that never fire: {unreachable}")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "water_leakage",
                         "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["zone_days"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Flows are cubic metres an hour, volumes cubic "
                                  "metres a day and pressures metres of head. "
                                  "Published standards and formulae; invented "
                                  "zones, assets and readings."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    rows = payload["zone_days"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for record in rows:
        scenarios[record["synthetic_scenario"]] = \
            scenarios.get(record["synthetic_scenario"], 0) + 1
        for flag in record["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    return [
        f"  scenarios: {dict(sorted(scenarios.items()))}",
        f"  expected flags: {dict(sorted(flags.items()))}",
        f"  {len(rows):,} zone-days across {len(payload['dmas'])} zones, with "
        f"{len(payload['interventions'])} schemes available",
    ]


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
