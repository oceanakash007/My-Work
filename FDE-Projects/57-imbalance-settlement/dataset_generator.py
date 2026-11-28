"""
dataset_generator.py -- Electricity Imbalance Settlement
========================================================

Builds one week of balancing-mechanism activity on a Great Britain-style
electricity market: 6,500 bid-offer acceptances issued to 280 balancing mechanism
units owned by 40 parties, across 336 half-hour settlement periods, together with
every party's metered and contracted position in each of those periods.

The arithmetic the file exists to exercise is the single imbalance price. An
acceptance is not a volume: it is an instruction to leave the physical notification
and follow a ramp, so its volume is the *area between two profiles* and has to be
integrated. Once integrated, the volumes go through a tagging cascade -- system
actions out, short actions out, trivial actions out, self-cancelling pairs out, and
then the whole of the shorter side of the market out -- before the dearest megawatt
hour of what survives sets the price for everybody.

Scenarios seeded into the week
------------------------------
CLEAN                       an acceptance inside every dynamic parameter
RUN_RATE                    a ramp steeper than the unit can physically follow
ABOVE_MEL                   instructed above the maximum export limit
BELOW_MIL                   instructed to import more than the unit may
BELOW_SEL                   held at a non-zero level the unit cannot hold
NO_NOTICE                   taken off zero inside the notice to deviate from zero
MIN_NON_ZERO                returned to zero before the minimum non-zero time
MIN_ZERO                    taken off zero before the minimum zero time
SHORT_NOTICE                issued minutes before it starts
CADL                        shorter than the continuous acceptance duration limit
SYSTEM_FLAGGED              taken for a system reason, so priced out
DE_MINIMIS                  a volume too small to count
ZERO_VOLUME                 a level change that integrates to nothing
ARBITRAGE                   a bid priced through an offer in the same period
WRONG_DIRECTION             an offer while the system is long, or the reverse
CHEAP_OFFER                 an offer priced well under the market index
DEAR_BID                    a bid priced well over the market index
NEGATIVE_OFFER              a generator paying to be turned up
DEEMED                      a deemed acceptance from an emergency instruction
REPLACEMENT_RESERVE         a replacement reserve action
BOUNDARY                    a ramp that runs past the end of its settlement period
SCARCITY                    a period thin enough that the scarcity price binds

Every record carries ``synthetic_scenario`` and ``synthetic_expected_flags``. The
expected flags are derived by running the published rules over each record's own
numbers and over the period it sits in -- never copied from the scenario label.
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

DATASET_FILENAME = "imbalance_settlement.json"
DEFAULT_COUNT = 6500
DEFAULT_SEED = 572026
SCHEMA_VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
SETTLEMENT_PERIOD_MINUTES = 30
PERIODS_PER_DAY = 48
SETTLEMENT_DAYS = 7
PAR_VOLUME_MWH = 1.0
DE_MINIMIS_MWH = 1.0
CADL_MINUTES = 15
SHORT_NOTICE_MINUTES = 10
ZERO_VOLUME_MWH = 0.01
VALUE_OF_LOST_LOAD_GBP_PER_MWH = 6000.0
LOSS_SHARE_DELIVERING = 0.45
RUN_RATE_TOLERANCE_MW_PER_MIN = 0.01
WIDE_PRICE_MARGIN_GBP = 60.0
DEMAND_FORECAST_SIGMA_MW = 900.0
TRANSMISSION_LOSS_RATE = 0.019
PARTY_COUNT = 40
UNIT_COUNT = 280

# --------------------------------------------------------------------------- #
# Reference data                                                              #
# --------------------------------------------------------------------------- #
# Great Britain's fourteen grid supply point groups, with their published
# identifiers.
GSP_GROUPS = [
    ("_A", "Eastern England"), ("_B", "East Midlands"), ("_C", "London"),
    ("_D", "Merseyside and North Wales"), ("_E", "West Midlands"),
    ("_F", "North Eastern England"), ("_G", "North Western England"),
    ("_H", "Southern England"), ("_J", "South Eastern England"),
    ("_K", "South Wales"), ("_L", "South Western England"), ("_M", "Yorkshire"),
    ("_N", "Southern Scotland"), ("_P", "Northern Scotland"),
]

# The electricity interconnectors between Great Britain and its neighbours, with
# their published capacities in megawatts.
INTERCONNECTORS = [
    ("IFA", 2000, "France"), ("IFA2", 1000, "France"),
    ("ElecLink", 1000, "France"), ("BritNed", 1000, "Netherlands"),
    ("Nemo Link", 1000, "Belgium"), ("North Sea Link", 1400, "Norway"),
    ("Viking Link", 1400, "Denmark"), ("East West Interconnector", 500, "Ireland"),
    ("Greenlink", 500, "Ireland"), ("Moyle", 500, "Northern Ireland"),
]

# plant type, lowest capacity MW, highest capacity MW, stable export limit as a
# fraction of capacity, maximum import limit as a fraction of capacity (negative),
# the three run-up rates MW/min, the three run-down rates, the two band
# breakpoints as fractions of capacity, notice to deviate from zero in minutes,
# minimum zero time, minimum non-zero time, short run marginal cost GBP/MWh
PLANT_TYPES = [
    ("CCGT", 280, 900, 0.45, 0.0, (9.0, 13.0, 10.0), (11.0, 15.0, 12.0),
     (0.4, 0.8), 90, 120, 180, 72.0),
    ("OCGT", 40, 150, 0.50, 0.0, (26.0, 32.0, 26.0), (30.0, 36.0, 30.0),
     (0.4, 0.8), 5, 10, 15, 185.0),
    ("COAL", 300, 620, 0.50, 0.0, (4.0, 6.5, 5.0), (5.0, 8.0, 6.0),
     (0.4, 0.8), 240, 360, 480, 118.0),
    ("NUCLEAR", 480, 1250, 0.80, 0.0, (2.0, 3.0, 2.0), (2.5, 3.5, 2.5),
     (0.5, 0.9), 720, 1440, 2880, 12.0),
    ("BIOMASS", 240, 660, 0.50, 0.0, (5.0, 7.5, 6.0), (6.0, 9.0, 7.0),
     (0.4, 0.8), 180, 240, 360, 96.0),
    ("HYDRO", 15, 160, 0.20, 0.0, (22.0, 28.0, 22.0), (24.0, 30.0, 24.0),
     (0.3, 0.7), 2, 5, 5, 8.0),
    ("PUMPED_STORAGE", 100, 440, 0.25, -0.75, (62.0, 74.0, 62.0),
     (66.0, 78.0, 66.0), (0.3, 0.7), 1, 2, 2, 54.0),
    ("BATTERY", 10, 120, 0.00, -1.0, (110.0, 110.0, 110.0),
     (110.0, 110.0, 110.0), (0.5, 0.9), 0, 0, 0, 44.0),
    ("WIND_ONSHORE", 20, 220, 0.00, 0.0, (28.0, 34.0, 28.0), (34.0, 40.0, 34.0),
     (0.4, 0.8), 1, 1, 1, -3.0),
    ("WIND_OFFSHORE", 200, 1300, 0.00, 0.0, (40.0, 48.0, 40.0),
     (48.0, 56.0, 48.0), (0.4, 0.8), 1, 1, 1, -5.0),
    ("DEMAND_RESPONSE", 5, 60, 0.00, -1.0, (18.0, 22.0, 18.0),
     (20.0, 24.0, 20.0), (0.4, 0.8), 10, 15, 15, 240.0),
    ("INTERCONNECTOR", 500, 2000, 0.00, -1.0, (25.0, 30.0, 25.0),
     (28.0, 33.0, 28.0), (0.4, 0.8), 15, 20, 20, 84.0),
]

PLANT_WEIGHTS = {"CCGT": 24, "OCGT": 8, "COAL": 3, "NUCLEAR": 5, "BIOMASS": 4,
                 "HYDRO": 8, "PUMPED_STORAGE": 4, "BATTERY": 14,
                 "WIND_ONSHORE": 10, "WIND_OFFSHORE": 7, "DEMAND_RESPONSE": 9,
                 "INTERCONNECTOR": 4}

PARTY_FIRST = ["Alderhay", "Brackenmoor", "Cairnwell", "Dunsmere", "Eastleigh",
               "Fallowbeck", "Garrowby", "Haverstone", "Inchbrae", "Kelmarsh",
               "Longthwaite", "Marchwood", "Netherby", "Ormskeath", "Penhallow",
               "Quarrendon", "Rookhope", "Strathairn", "Thorneyburn", "Upwellan"]
PARTY_KIND = [("Power", "GENERATOR"), ("Energy", "VERTICAL"),
              ("Supply", "SUPPLIER"), ("Trading", "TRADER"),
              ("Renewables", "GENERATOR")]

# The half-hourly shape of national demand, as a fraction of the daily peak, from
# settlement period 1 (23:00 to 23:30 the previous evening) onwards.
DEMAND_SHAPE = [
    0.70, 0.68, 0.66, 0.64, 0.62, 0.61, 0.60, 0.59, 0.58, 0.58, 0.58, 0.59,
    0.61, 0.64, 0.69, 0.74, 0.80, 0.85, 0.89, 0.92, 0.93, 0.93, 0.92, 0.91,
    0.90, 0.90, 0.89, 0.89, 0.88, 0.88, 0.89, 0.91, 0.94, 0.97, 1.00, 1.00,
    0.98, 0.95, 0.92, 0.89, 0.87, 0.85, 0.83, 0.80, 0.78, 0.76, 0.74, 0.72,
]
PEAK_DEMAND_MW = 44000.0
MARKET_INDEX_BASE_GBP = 78.0

SCENARIO_WEIGHTS = [
    ("CLEAN", 1850), ("RUN_RATE", 260), ("ABOVE_MEL", 230), ("BELOW_MIL", 210),
    ("BELOW_SEL", 230), ("NO_NOTICE", 240), ("MIN_NON_ZERO", 220),
    ("MIN_ZERO", 220), ("SHORT_NOTICE", 230), ("CADL", 300),
    ("SYSTEM_FLAGGED", 330), ("DE_MINIMIS", 280), ("ZERO_VOLUME", 180),
    ("ARBITRAGE", 330), ("WRONG_DIRECTION", 300), ("CHEAP_OFFER", 250),
    ("DEAR_BID", 250), ("NEGATIVE_OFFER", 210), ("DEEMED", 200),
    ("REPLACEMENT_RESERVE", 230), ("BOUNDARY", 250), ("SCARCITY", 200),
]

# Every finding the rules can reach. The validator insists each one fires.
EXPECTED_FLAG_CODES = (
    "RUN_RATE_EXCEEDED", "ABOVE_MAXIMUM_EXPORT_LIMIT",
    "BELOW_MAXIMUM_IMPORT_LIMIT", "BELOW_STABLE_EXPORT_LIMIT",
    "NOTICE_TO_DEVIATE_NOT_GIVEN", "MINIMUM_NON_ZERO_TIME_BREACHED",
    "MINIMUM_ZERO_TIME_BREACHED", "SHORT_NOTICE_ACCEPTANCE", "CADL_FLAGGED",
    "SO_FLAGGED", "DE_MINIMIS_VOLUME", "ZERO_VOLUME_ACCEPTANCE",
    "ARBITRAGE_PAIRED", "NIV_TAGGED", "REPLACEMENT_RESERVE_ACTION",
    "PRICE_SETTING_ACTION",
    "OFFER_PRICE_BELOW_MARKET_INDEX", "BID_PRICE_ABOVE_MARKET_INDEX",
    "NEGATIVE_OFFER_PRICE", "PAIR_DIRECTION_CONTRADICTS_VOLUME",
    "DEEMED_ACCEPTANCE", "SPANS_PERIOD_BOUNDARY",
)


# --------------------------------------------------------------------------- #
# The settlement rules (identical to the service's)                           #
# --------------------------------------------------------------------------- #
def normal_cdf(value: float) -> float:
    """The standard normal distribution function, from the error function."""
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def loss_of_load_probability(margin_mw: float, sigma_mw: float) -> float:
    """The chance demand outruns what is available to meet it.

    The margin is what is left after the demand forecast is met; the forecast is
    not exact, so the probability of running out is the probability that the error
    is larger than the margin. Reading it off a table of conditions would be a
    different model and a worse one, because the same margin means something
    different on a day the forecast is trusted and a day it is not.
    """
    if sigma_mw <= 0.0:
        return 0.0 if margin_mw > 0.0 else 1.0
    return normal_cdf(-margin_mw / sigma_mw)


def accepted_volume_mwh(fpn_from_mw: float, fpn_to_mw: float, from_minute: float,
                        to_minute: float, from_level_mw: float,
                        to_level_mw: float, period_minutes: int) -> float:
    """The area between the instructed profile and the physical notification.

    An acceptance is an instruction to leave the notified profile and follow a
    ramp, so what it is worth is not the level it reaches but the energy between
    the two profiles over the settlement period. Both profiles are piecewise
    linear, so the integral is exact trapezoids between the breakpoints and not an
    approximation -- which matters, because a de minimis test at one megawatt hour
    is decided in the third decimal place.
    """
    span = float(period_minutes)

    def notified(minute: float) -> float:
        return fpn_from_mw + (fpn_to_mw - fpn_from_mw) * minute / span

    def ramp(minute: float) -> float:
        if to_minute <= from_minute:
            return to_level_mw
        share = (minute - from_minute) / (to_minute - from_minute)
        return from_level_mw + (to_level_mw - from_level_mw) * share

    # Before the acceptance starts the unit is on its notification and nothing is
    # owed. At the instant it starts the instructed profile can step away from the
    # notification, so the ramp's own value is taken at that boundary rather than
    # the notification's: integrating a jump from the wrong side of it loses half
    # the step times the whole of the ramp, which is small enough to look like
    # rounding and large enough to move a de minimis test.
    start = min(max(from_minute, 0.0), span)
    finish = min(max(to_minute, 0.0), span)
    total = 0.0
    if finish > start:
        total += ((ramp(start) - notified(start))
                  + (ramp(finish) - notified(finish))) / 2.0 * (finish - start)
    if span > finish:
        total += ((to_level_mw - notified(finish))
                  + (to_level_mw - notified(span))) / 2.0 * (span - finish)
    return total / 60.0


def applicable_run_rate(unit: dict[str, Any], from_level_mw: float,
                        to_level_mw: float) -> float:
    """The rate a unit may change output at across the bands the ramp crosses.

    A unit publishes three rates, not one, because what it can do between zero and
    forty per cent of capacity is not what it can do at the top of its range. A
    ramp that crosses two bands is held to the slower of them: the plant has to be
    able to follow the whole instruction, not the easiest part of it.
    """
    rising = to_level_mw > from_level_mw
    rates = unit["run_up_rates_mw_per_min"] if rising \
        else unit["run_down_rates_mw_per_min"]
    breakpoints = unit["run_rate_breakpoints_mw"]
    low = min(abs(from_level_mw), abs(to_level_mw))
    high = max(abs(from_level_mw), abs(to_level_mw))
    bands = []
    edges = [0.0, breakpoints[0], breakpoints[1], float("inf")]
    for index in range(3):
        if high > edges[index] and low < edges[index + 1]:
            bands.append(rates[index])
    return min(bands) if bands else rates[0]


def market_index_price(period: int, rng_value: float) -> float:
    """A day-ahead index shaped by the half-hour's own demand."""
    shape = DEMAND_SHAPE[period - 1]
    return round(MARKET_INDEX_BASE_GBP * (0.55 + 0.75 * shape) + rng_value, 2)


# --------------------------------------------------------------------------- #
# Reference section builders                                                  #
# --------------------------------------------------------------------------- #
def build_plant_types() -> list[dict[str, Any]]:
    out = []
    for (name, low, high, sel, mil, run_up, run_down, breaks, ndz, mzt, mnzt,
         cost) in PLANT_TYPES:
        out.append({
            "plant_type": name, "capacity_from_mw": low, "capacity_to_mw": high,
            "stable_export_fraction": sel, "maximum_import_fraction": mil,
            "run_up_rates_mw_per_min": list(run_up),
            "run_down_rates_mw_per_min": list(run_down),
            "run_rate_breakpoint_fractions": list(breaks),
            "notice_to_deviate_minutes": ndz,
            "minimum_zero_time_minutes": mzt,
            "minimum_non_zero_time_minutes": mnzt,
            "short_run_marginal_cost_gbp_per_mwh": cost,
            "note": f"{name}: {low}-{high} MW, stable above {sel:.0%} of capacity, "
                    f"run-up {run_up[0]}-{run_up[1]} MW a minute, {ndz} minutes' "
                    "notice to deviate from zero.",
        })
    return out


def build_zones() -> list[dict[str, Any]]:
    return [{"gsp_group": code, "name": name,
             "note": f"Grid supply point group {code}: {name}."}
            for code, name in GSP_GROUPS]


def build_interconnectors() -> list[dict[str, Any]]:
    return [{"interconnector": name, "capacity_mw": capacity,
             "connected_market": country,
             "note": f"{name}: {capacity} MW between Great Britain and "
                     f"{country}."}
            for name, capacity, country in INTERCONNECTORS]


def build_parties(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    used: set[str] = set()
    for index in range(PARTY_COUNT):
        first = PARTY_FIRST[index % len(PARTY_FIRST)]
        suffix, kind = PARTY_KIND[(index // len(PARTY_FIRST)) % len(PARTY_KIND)]
        code = f"{first[:3].upper()}{suffix[0].upper()}"
        while code in used:
            code = f"{first[:3].upper()}{rng.choice('XYZQJ')}"
        used.add(code)
        out.append({
            "party_id": f"PTY-{index + 4001}", "name": f"{first} {suffix}",
            "code": code, "role": kind,
            "credit_limit_gbp": float(rng.choice([250_000, 500_000, 1_000_000,
                                                  2_500_000, 5_000_000])),
            "note": f"{first} {suffix}: invented {kind.lower()} party.",
        })
    return out


def build_units(rng: random.Random, parties: list[dict[str, Any]],
                plant_types: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {row["plant_type"]: row for row in plant_types}
    names = list(PLANT_WEIGHTS)
    weights = [PLANT_WEIGHTS[name] for name in names]
    interconnector_pool = list(INTERCONNECTORS)
    out = []
    for index in range(UNIT_COUNT):
        plant = rng.choices(names, weights=weights, k=1)[0]
        row = by_name[plant]
        party = parties[index % len(parties)]
        zone = rng.choice(GSP_GROUPS)[0]
        interconnector = None
        if plant == "INTERCONNECTOR":
            interconnector, capacity_mw, _ = rng.choice(interconnector_pool)
            capacity = float(capacity_mw)
        else:
            capacity = float(rng.randint(row["capacity_from_mw"],
                                         row["capacity_to_mw"]))
        stable = round(capacity * row["stable_export_fraction"], 1)
        import_limit = round(capacity * row["maximum_import_fraction"], 1)
        breaks = [round(capacity * share, 1)
                  for share in row["run_rate_breakpoint_fractions"]]
        out.append({
            "bm_unit_id": f"BMU-{index + 7001}",
            "party_id": party["party_id"],
            "plant_type": plant,
            "gsp_group": zone,
            "interconnector": interconnector,
            "capacity_mw": capacity,
            "maximum_export_limit_mw": capacity,
            "maximum_import_limit_mw": import_limit,
            "stable_export_limit_mw": stable,
            "run_up_rates_mw_per_min": list(row["run_up_rates_mw_per_min"]),
            "run_down_rates_mw_per_min": list(row["run_down_rates_mw_per_min"]),
            "run_rate_breakpoints_mw": breaks,
            "notice_to_deviate_minutes": row["notice_to_deviate_minutes"],
            "minimum_zero_time_minutes": row["minimum_zero_time_minutes"],
            "minimum_non_zero_time_minutes":
                row["minimum_non_zero_time_minutes"],
            "short_run_marginal_cost_gbp_per_mwh":
                row["short_run_marginal_cost_gbp_per_mwh"],
            "note": f"{plant} unit of {capacity:.0f} MW in {zone}"
                    + (f" on {interconnector}" if interconnector else "")
                    + f", stable above {stable:.0f} MW.",
        })
    return out


def build_settlement_periods(rng: random.Random, units: list[dict[str, Any]],
                             anchor: datetime,
                             scarce: set[tuple[str, int]]) -> list[dict[str, Any]]:
    """One row per half hour: the demand, what was available and the index price.

    The loss of load probability is not stored. It is derived from the margin and
    the forecast error on both sides of the comparison, so that a change to the
    forecast standard deviation moves the scarcity price without anybody having to
    regenerate the file.
    """
    fleet = sum(unit["capacity_mw"] for unit in units
                if unit["maximum_export_limit_mw"] > 0)
    scale = PEAK_DEMAND_MW / max(1.0, fleet * 0.86)
    start = datetime.combine(anchor.date(), time(0, 0), tzinfo=timezone.utc)
    out = []
    for day in range(SETTLEMENT_DAYS):
        date_text = (start + timedelta(days=day)).date().isoformat()
        weekend = (start + timedelta(days=day)).weekday() >= 5
        day_factor = (0.88 if weekend else 1.0) * rng.uniform(0.96, 1.05)
        for period in range(1, PERIODS_PER_DAY + 1):
            shape = DEMAND_SHAPE[period - 1]
            demand = PEAK_DEMAND_MW * shape * day_factor * rng.uniform(0.98, 1.02)
            available = fleet * scale * rng.uniform(0.88, 1.02)
            if (date_text, period) in scarce:
                available = demand + rng.uniform(-400.0, 900.0)
            out.append({
                "settlement_date": date_text,
                "settlement_period": period,
                "period_start_utc": iso_utc(
                    start + timedelta(days=day,
                                      minutes=(period - 1)
                                      * SETTLEMENT_PERIOD_MINUTES)),
                "national_demand_forecast_mw": round(demand, 1),
                "available_capacity_mw": round(available, 1),
                "market_index_price_gbp_per_mwh": market_index_price(
                    period, rng.uniform(-9.0, 14.0)),
                "note": f"{date_text} period {period}: "
                        f"{demand / 1000:.1f} GW forecast against "
                        f"{available / 1000:.1f} GW available.",
            })
    return out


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


def notified_level(unit: dict[str, Any], rng: random.Random,
                   shape: float) -> tuple[float, float]:
    """What the unit told the system operator it was going to do."""
    capacity = unit["capacity_mw"]
    if unit["plant_type"] in ("BATTERY", "PUMPED_STORAGE", "INTERCONNECTOR",
                              "DEMAND_RESPONSE"):
        level = capacity * rng.uniform(-0.55, 0.75) * (0.5 + 0.6 * shape)
    elif unit["plant_type"] in ("WIND_ONSHORE", "WIND_OFFSHORE"):
        level = capacity * rng.uniform(0.08, 0.92)
    else:
        floor = max(unit["stable_export_limit_mw"], capacity * 0.3)
        level = rng.uniform(floor, capacity * 0.95)
    level = max(unit["maximum_import_limit_mw"],
                min(unit["maximum_export_limit_mw"], level))
    drift = capacity * rng.uniform(-0.04, 0.04)
    second = max(unit["maximum_import_limit_mw"],
                 min(unit["maximum_export_limit_mw"], level + drift))
    return round(level, 2), round(second, 2)


def build_acceptances(rng: random.Random, units: list[dict[str, Any]],
                      periods: list[dict[str, Any]], count: int,
                      scarce: set[tuple[str, int]],
                      quiet: set[tuple[str, int]]) -> list[dict[str, Any]]:
    """Issue the week's balancing instructions, in the order they were issued."""
    weights = [DEMAND_SHAPE[row["settlement_period"] - 1] ** 2 for row in periods]
    total_weight = sum(weights)
    shares = [max(1, int(round(count * weight / total_weight)))
              for weight in weights]
    while sum(shares) > count:
        shares[shares.index(max(shares))] -= 1
    while sum(shares) < count:
        shares[shares.index(min(shares))] += 1

    queue = scenario_queue(count, rng)
    cursor = 0
    last_by_unit: dict[str, dict[str, Any]] = {}
    flexible = [u for u in units
                if u["plant_type"] in ("BATTERY", "OCGT", "PUMPED_STORAGE",
                                       "HYDRO", "INTERCONNECTOR", "CCGT",
                                       "DEMAND_RESPONSE")]
    out: list[dict[str, Any]] = []
    index = 0

    for position, row in enumerate(periods):
        wanted = shares[position]
        if not wanted:
            continue
        key = (row["settlement_date"], row["settlement_period"])
        period_start = parse_time(row["period_start_utc"])
        shape = DEMAND_SHAPE[row["settlement_period"] - 1]
        short_system = rng.random() < (0.38 + 0.34 * shape)
        index_price = row["market_index_price_gbp_per_mwh"]
        made: list[dict[str, Any]] = []

        for _ in range(wanted):
            scenario = queue[cursor % len(queue)]
            cursor += 1
            if scenario == "SCARCITY" and key not in scarce:
                scenario = "CLEAN"
            elif key in scarce and scenario == "CLEAN" and rng.random() < 0.55:
                scenario = "SCARCITY"
            if key in quiet:
                # An overnight half hour in which the only instructions issued
                # were system ones, so nothing in it can set a price.
                scenario = "SYSTEM_FLAGGED"
            unit = pick_unit(rng, units, flexible, scenario, last_by_unit,
                             period_start)
            record = make_acceptance(rng, unit, row, period_start, scenario,
                                     short_system, index_price, index,
                                     last_by_unit)
            if record is None:
                continue
            made.append(record)
            last_by_unit[unit["bm_unit_id"]] = record
            index += 1

        # Arbitrage is a relationship between two acceptances in the same period,
        # so it can only be priced once the period's other actions exist.
        price_arbitrage(rng, made)
        out.extend(made)
    return out


def pick_unit(rng: random.Random, units: list[dict[str, Any]],
              flexible: list[dict[str, Any]], scenario: str,
              last_by_unit: dict[str, dict[str, Any]],
              period_start: datetime) -> dict[str, Any]:
    """Choose a unit the scenario can actually happen to.

    A notice to deviate from zero cannot be breached on a battery that needs none,
    and a minimum non-zero time cannot be breached by a unit that was not running.
    Picking the unit at random and hoping would fill the file with records labelled
    for a defect they do not carry.
    """
    by_id = {unit["bm_unit_id"]: unit for unit in units}
    if scenario == "NO_NOTICE":
        # Leaving zero is only a notice breach on a unit that is allowed to sit at
        # zero without a stable limit to climb back through on the way out.
        pool = [u for u in units
                if u["notice_to_deviate_minutes"] >= SHORT_NOTICE_MINUTES + 3
                and u["stable_export_limit_mw"] <= 0.0]
        return rng.choice(pool or units)
    if scenario == "BELOW_SEL":
        pool = [u for u in units if u["stable_export_limit_mw"] > 1.0]
        return rng.choice(pool or units)
    if scenario == "BELOW_MIL":
        pool = [u for u in units if u["maximum_import_limit_mw"] < -1.0
                and u["run_down_rates_mw_per_min"][0] * 16.0
                >= u["capacity_mw"] * 0.22]
        return rng.choice(pool or units)
    if scenario == "ABOVE_MEL":
        pool = [u for u in units if u["run_up_rates_mw_per_min"][0] * 16.0
                >= u["capacity_mw"] * 0.22]
        return rng.choice(pool or units)
    if scenario == "RUN_RATE":
        pool = [u for u in units if u["run_up_rates_mw_per_min"][0] <= 30.0
                and u["run_up_rates_mw_per_min"][0] * 26.0
                < u["capacity_mw"] * 0.55]
        return rng.choice(pool or units)
    if scenario in ("MIN_NON_ZERO", "MIN_ZERO"):
        wanted_zero = scenario == "MIN_ZERO"
        pool = []
        for unit_id, previous in last_by_unit.items():
            unit = by_id[unit_id]
            limit = (unit["minimum_zero_time_minutes"] if wanted_zero
                     else unit["minimum_non_zero_time_minutes"])
            if limit <= 0 or unit["stable_export_limit_mw"] > 0.0:
                continue
            at_zero = abs(previous["to_level_mw"]) < 1e-9
            if at_zero != wanted_zero:
                continue
            if not wanted_zero and unit["run_down_rates_mw_per_min"][0] * 16.0 \
                    < abs(previous["to_level_mw"]):
                continue
            gap = (period_start - parse_time(previous["to_time_utc"])
                   ).total_seconds() / 60.0
            if 0.0 <= gap < limit:
                pool.append(unit)
        if pool:
            return rng.choice(pool)
        return rng.choice(flexible or units)
    return rng.choice(flexible if rng.random() < 0.72 else units)


def parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def delta_for_volume(fpn_from: float, fpn_to: float, from_minute: float,
                     to_minute: float, from_level: float,
                     target_mwh: float) -> float:
    """How far the unit has to move to be worth the volume wanted.

    The volume is affine in the level reached -- the ramp's shape is fixed and only
    its height changes -- so two evaluations give the slope and the intercept, and
    the level that hits a target volume follows exactly. Guessing a level and
    hoping for a volume is how a de minimis test ends up deciding what a scenario
    means.
    """
    base = accepted_volume_mwh(fpn_from, fpn_to, from_minute, to_minute,
                               from_level, from_level, SETTLEMENT_PERIOD_MINUTES)
    unit = accepted_volume_mwh(fpn_from, fpn_to, from_minute, to_minute,
                               from_level, from_level + 1.0,
                               SETTLEMENT_PERIOD_MINUTES)
    slope = unit - base
    if abs(slope) < 1e-9:
        return 0.0
    return (target_mwh - base) / slope


def make_acceptance(rng: random.Random, unit: dict[str, Any],
                    row: dict[str, Any], period_start: datetime, scenario: str,
                    short_system: bool, index_price: float, index: int,
                    last_by_unit: dict[str, dict[str, Any]]
                    ) -> dict[str, Any] | None:
    """One instruction: when it was issued, what it asks for and what it costs."""
    capacity = unit["capacity_mw"]
    shape = DEMAND_SHAPE[row["settlement_period"] - 1]

    upwards = short_system
    if scenario in ("WRONG_DIRECTION",):
        upwards = not short_system
    if scenario in ("ABOVE_MEL", "CHEAP_OFFER", "NEGATIVE_OFFER", "SCARCITY",
                    "MIN_ZERO"):
        upwards = True
    if scenario in ("BELOW_MIL", "DEAR_BID", "MIN_NON_ZERO"):
        upwards = False

    if scenario == "CADL":
        duration = float(rng.randint(3, 13))
        from_minute = rng.uniform(0.0, 29.0 - duration)
        to_minute = from_minute + duration
    elif scenario == "BOUNDARY":
        from_minute = rng.uniform(8.0, 22.0)
        to_minute = from_minute + max(16.0, 31.0 - from_minute
                                      + rng.uniform(1.0, 14.0))
    else:
        duration = float(rng.randint(16, 26))
        from_minute = rng.uniform(0.0, max(0.5, 29.0 - duration))
        to_minute = from_minute + duration

    fpn_from, fpn_to = notified_level(unit, rng, shape)
    if scenario in ("NO_NOTICE", "MIN_ZERO"):
        fpn_from = fpn_to = 0.0
    if scenario == "ZERO_VOLUME":
        fpn_to = fpn_from
    if scenario == "MIN_NON_ZERO" and abs(fpn_from) < 1.0:
        fpn_from = fpn_to = round(max(unit["stable_export_limit_mw"],
                                      capacity * 0.4), 2)
    from_level = round(fpn_from + (fpn_to - fpn_from) * from_minute
                       / SETTLEMENT_PERIOD_MINUTES, 3)

    if scenario == "ZERO_VOLUME":
        to_level = from_level
    elif scenario == "MIN_NON_ZERO":
        to_level = 0.0
    elif scenario == "ABOVE_MEL":
        to_level = round(unit["maximum_export_limit_mw"]
                         + capacity * rng.uniform(0.03, 0.14), 2)
    elif scenario == "BELOW_MIL":
        to_level = round(unit["maximum_import_limit_mw"]
                         - capacity * rng.uniform(0.03, 0.14), 2)
    elif scenario == "BELOW_SEL":
        to_level = round(unit["stable_export_limit_mw"]
                         * rng.uniform(0.15, 0.88), 2)
    else:
        target = rng.uniform(4.0, 9.0 + 0.05 * capacity) * (1.0 if upwards else -1.0)
        if scenario == "DE_MINIMIS":
            target = rng.uniform(0.08, 0.86) * (1.0 if upwards else -1.0)
        wanted = delta_for_volume(fpn_from, fpn_to, from_minute, to_minute,
                                  from_level, target)
        to_level = round(from_level + wanted, 2)

    stable = unit["stable_export_limit_mw"]
    if scenario not in ("BELOW_SEL", "MIN_NON_ZERO", "ZERO_VOLUME") \
            and stable > 0.0 and to_level > 1e-9:
        to_level = max(to_level, stable)
    if scenario not in ("ABOVE_MEL", "BELOW_MIL"):
        to_level = round(max(unit["maximum_import_limit_mw"],
                             min(unit["maximum_export_limit_mw"], to_level)), 2)

    span = max(1.0, to_minute - from_minute)
    rate = applicable_run_rate(unit, from_level, to_level)
    if scenario == "RUN_RATE":
        # Overshoot in whichever direction the unit has room to overshoot in,
        # because a ramp clipped by an export limit is a legal ramp.
        up_room = unit["maximum_export_limit_mw"] - from_level
        down_room = from_level - unit["maximum_import_limit_mw"]
        direction = 1.0 if up_room >= down_room else -1.0
        reach = min(max(up_room, down_room), rate * span * rng.uniform(1.4, 2.6))
        to_level = round(from_level + direction * reach, 2)
    elif scenario not in ("ZERO_VOLUME", "ABOVE_MEL", "BELOW_MIL"):
        allowed = rate * span
        if abs(to_level - from_level) > allowed:
            direction = 1.0 if to_level >= from_level else -1.0
            to_level = round(from_level + direction * allowed * 0.94, 2)
    if scenario != "BELOW_SEL" and stable > 0.0 and 1e-9 < to_level < stable:
        # A unit is taken to its stable limit or taken off altogether; it is not
        # parked at a level it cannot hold.
        to_level = stable if abs(stable - from_level) <= rate * span else 0.0

    from_time = period_start + timedelta(minutes=from_minute)
    to_time = period_start + timedelta(minutes=to_minute)
    leaving_zero = abs(from_level) < 1e-9 and abs(to_level) >= 1e-9
    if scenario == "NO_NOTICE":
        # Short of the notice the unit needs, but not so short that the record
        # also carries the separate finding for a last-minute instruction.
        floor = min(float(SHORT_NOTICE_MINUTES),
                    max(1.0, unit["notice_to_deviate_minutes"] - 4.0))
        lead = rng.uniform(floor, max(floor + 0.5,
                                      unit["notice_to_deviate_minutes"] - 1.0))
    elif scenario == "SHORT_NOTICE":
        lead = rng.uniform(1.0, float(SHORT_NOTICE_MINUTES - 2))
    elif leaving_zero:
        lead = unit["notice_to_deviate_minutes"] + rng.uniform(3.0, 45.0)
    else:
        lead = rng.uniform(float(SHORT_NOTICE_MINUTES + 2), 70.0)
    acceptance_time = from_time - timedelta(minutes=lead)

    cost = unit["short_run_marginal_cost_gbp_per_mwh"]
    rising = to_level > from_level
    if scenario == "CHEAP_OFFER":
        price = round(max(0.5, index_price
                          - rng.uniform(WIDE_PRICE_MARGIN_GBP + 14.0,
                                        WIDE_PRICE_MARGIN_GBP + 120.0)), 2)
    elif scenario == "DEAR_BID":
        price = round(index_price + rng.uniform(WIDE_PRICE_MARGIN_GBP + 14.0,
                                                WIDE_PRICE_MARGIN_GBP + 120.0), 2)
    elif scenario == "NEGATIVE_OFFER":
        price = round(-rng.uniform(4.0, 95.0), 2)
    elif scenario == "SCARCITY" or (rising and rng.random() < 0.05):
        price = round(max(cost, index_price) + rng.uniform(180.0, 1400.0), 2)
    elif rising:
        price = round(max(cost, index_price) + rng.uniform(1.5, 95.0), 2)
    else:
        price = round(min(cost, index_price) - rng.uniform(1.5, 65.0), 2)

    pair = rng.randint(1, 3) * (1 if rising else -1)
    return {
        "acceptance_id": f"BOA-{index + 500001}",
        "bm_unit_id": unit["bm_unit_id"],
        "party_id": unit["party_id"],
        "settlement_date": row["settlement_date"],
        "settlement_period": row["settlement_period"],
        "bid_offer_pair_number": pair,
        "acceptance_time_utc": iso_utc(acceptance_time),
        "from_time_utc": iso_utc(from_time),
        "to_time_utc": iso_utc(to_time),
        "fpn_from_mw": round(fpn_from, 2),
        "fpn_to_mw": round(fpn_to, 2),
        "from_level_mw": from_level,
        "to_level_mw": to_level,
        "price_gbp_per_mwh": price,
        "so_flag": scenario == "SYSTEM_FLAGGED",
        "deemed": scenario == "DEEMED",
        "replacement_reserve": scenario == "REPLACEMENT_RESERVE",
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": [],
    }


def price_arbitrage(rng: random.Random, made: list[dict[str, Any]]) -> None:
    """Price the period's arbitrage scenarios through the other side of it.

    An arbitrage pair is not a property of one acceptance. It exists only when a
    bid in the same period is priced above an offer in it, so the price can only
    be set once the period's other actions are on the table.
    """
    offers = [a for a in made
              if a["to_level_mw"] > a["from_level_mw"] and not a["so_flag"]
              and a["synthetic_scenario"] != "ARBITRAGE"]
    bids = [a for a in made
            if a["to_level_mw"] < a["from_level_mw"] and not a["so_flag"]
            and a["synthetic_scenario"] != "ARBITRAGE"]
    for record in made:
        if record["synthetic_scenario"] != "ARBITRAGE":
            continue
        if record["to_level_mw"] < record["from_level_mw"] and offers:
            cheapest = min(a["price_gbp_per_mwh"] for a in offers)
            record["price_gbp_per_mwh"] = round(cheapest + rng.uniform(3.0, 28.0),
                                                2)
        elif record["to_level_mw"] > record["from_level_mw"] and bids:
            dearest = max(a["price_gbp_per_mwh"] for a in bids)
            record["price_gbp_per_mwh"] = round(dearest - rng.uniform(3.0, 28.0),
                                                2)


# --------------------------------------------------------------------------- #
# The tagging cascade and the single price                                    #
# --------------------------------------------------------------------------- #
def tag_and_price(actions: list[dict[str, Any]], par_volume: float,
                  index_price: float, scarcity_price: float) -> dict[str, Any]:
    """Run one settlement period's actions through the cascade to a price.

    Four things are taken out before anybody is paid: actions taken for a system
    reason rather than an energy one, actions too short to be a reliable price
    signal, actions too small to matter, and pairs of actions that cancel each
    other out because a bid was priced through an offer. What is left is then
    netted -- the whole of the shorter side goes, with as much of the longer side
    as matches it -- and the price is the volume-weighted average of the dearest
    megawatt hour of what still stands.

    ``actions`` carries one entry per acceptance with its identifier, its volume
    (positive for an offer, negative for a bid), its price and whether it is
    eligible at all.
    """
    tags: dict[str, set[str]] = {action["id"]: set() for action in actions}
    eligible = [a for a in actions if a["eligible"]]
    offers = sorted(((a["price"], a["id"], a["volume"])
                     for a in eligible if a["volume"] > 0.0),
                    key=lambda row: (row[0], row[1]))
    bids = sorted(((a["price"], a["id"], -a["volume"])
                   for a in eligible if a["volume"] < 0.0),
                  key=lambda row: (-row[0], row[1]))
    left_offer = {row[1]: row[2] for row in offers}
    left_bid = {row[1]: row[2] for row in bids}

    arbitrage_volume = 0.0
    first, second = 0, 0
    while first < len(offers) and second < len(bids):
        offer_price, offer_id, _ = offers[first]
        bid_price, bid_id, _ = bids[second]
        if bid_price <= offer_price:
            break
        take = min(left_offer[offer_id], left_bid[bid_id])
        if take <= 1e-12:
            if left_offer[offer_id] <= 1e-12:
                first += 1
            else:
                second += 1
            continue
        left_offer[offer_id] -= take
        left_bid[bid_id] -= take
        arbitrage_volume += take
        tags[offer_id].add("ARBITRAGE_PAIRED")
        tags[bid_id].add("ARBITRAGE_PAIRED")
        if left_offer[offer_id] <= 1e-9:
            first += 1
        if left_bid[bid_id] <= 1e-9:
            second += 1

    offer_total = sum(left_offer.values())
    bid_total = sum(left_bid.values())
    niv = offer_total - bid_total

    stack: list[tuple[float, str, float]] = []
    if niv > 1e-9:
        for _, bid_id, _ in bids:
            if left_bid[bid_id] > 1e-9:
                tags[bid_id].add("NIV_TAGGED")
        remaining = bid_total
        for price, offer_id, _ in offers:
            available = left_offer[offer_id]
            if available <= 1e-9:
                continue
            taken = min(available, remaining)
            if taken > 1e-9:
                tags[offer_id].add("NIV_TAGGED")
                remaining -= taken
            if available - taken > 1e-9:
                stack.append((price, offer_id, available - taken))
        stack.sort(key=lambda row: (-row[0], row[1]))
    elif niv < -1e-9:
        for _, offer_id, _ in offers:
            if left_offer[offer_id] > 1e-9:
                tags[offer_id].add("NIV_TAGGED")
        remaining = offer_total
        for price, bid_id, _ in bids:
            available = left_bid[bid_id]
            if available <= 1e-9:
                continue
            taken = min(available, remaining)
            if taken > 1e-9:
                tags[bid_id].add("NIV_TAGGED")
                remaining -= taken
            if available - taken > 1e-9:
                stack.append((price, bid_id, available - taken))
        stack.sort(key=lambda row: (row[0], row[1]))
    else:
        for identifier, volume in list(left_offer.items()) + list(left_bid.items()):
            if volume > 1e-9:
                tags[identifier].add("NIV_TAGGED")

    short = niv > 1e-9
    long_system = niv < -1e-9
    replacement = max(index_price, scarcity_price) if short else index_price
    stack_volume = sum(row[2] for row in stack)
    setter: str | None = None
    stack_taken: list[dict[str, Any]] = []
    if not stack:
        unadjusted = index_price
    else:
        needed = par_volume
        value = 0.0
        for price, identifier, volume in stack:
            taken = min(needed, volume)
            value += price * taken
            needed -= taken
            stack_taken.append({"acceptance_id": identifier,
                                "price_gbp_per_mwh": round(price, 4),
                                "volume_mwh": round(taken, 6)})
            setter = identifier
            if needed <= 1e-9:
                break
        value += replacement * max(0.0, needed)
        unadjusted = value / par_volume
    if setter is not None:
        tags[setter].add("PRICE_SETTING_ACTION")
    if short:
        price = max(unadjusted, scarcity_price)
    elif long_system:
        price = unadjusted
    else:
        price = index_price
    return {
        "tags": tags,
        "eligible_actions": len(eligible),
        "offer_volume_mwh": round(sum(max(0.0, a["volume"]) for a in eligible), 6),
        "bid_volume_mwh": round(sum(-min(0.0, a["volume"]) for a in eligible), 6),
        "arbitrage_volume_mwh": round(arbitrage_volume, 6),
        "net_imbalance_volume_mwh": round(niv, 6),
        "par_stack_volume_mwh": round(stack_volume, 6),
        "replacement_price_gbp_per_mwh": round(replacement, 4),
        "unadjusted_price_gbp_per_mwh": round(unadjusted, 4),
        "scarcity_price_gbp_per_mwh": round(scarcity_price, 4),
        "imbalance_price_gbp_per_mwh": round(price, 4),
        "price_setting_acceptance_id": setter,
        "par_stack": stack_taken,
        "system_direction": "SHORT" if short else ("LONG" if long_system
                                                   else "BALANCED"),
    }


def acceptance_view(record: dict[str, Any], unit: dict[str, Any],
                    previous: dict[str, Any] | None,
                    index_price: float) -> dict[str, Any]:
    """Everything about one acceptance that does not need the rest of the period."""
    period_start = parse_time(record["from_time_utc"]).replace(
        minute=(parse_time(record["from_time_utc"]).minute
                // SETTLEMENT_PERIOD_MINUTES) * SETTLEMENT_PERIOD_MINUTES,
        second=0, microsecond=0)
    from_minute = (parse_time(record["from_time_utc"])
                   - period_start).total_seconds() / 60.0
    to_minute = (parse_time(record["to_time_utc"])
                 - period_start).total_seconds() / 60.0
    volume = accepted_volume_mwh(record["fpn_from_mw"], record["fpn_to_mw"],
                                 from_minute, to_minute, record["from_level_mw"],
                                 record["to_level_mw"],
                                 SETTLEMENT_PERIOD_MINUTES)
    duration = to_minute - from_minute
    span = max(1e-9, duration)
    rate = abs(record["to_level_mw"] - record["from_level_mw"]) / span
    allowed = applicable_run_rate(unit, record["from_level_mw"],
                                  record["to_level_mw"])
    lead = (parse_time(record["from_time_utc"])
            - parse_time(record["acceptance_time_utc"])).total_seconds() / 60.0
    leaving_zero = (abs(record["from_level_mw"]) < 1e-9
                    and abs(record["to_level_mw"]) >= 1e-9)
    gap_minutes = None
    previous_at_zero = None
    if previous is not None:
        gap_minutes = (parse_time(record["from_time_utc"])
                       - parse_time(previous["to_time_utc"])).total_seconds() / 60.0
        previous_at_zero = abs(previous["to_level_mw"]) < 1e-9
    return {
        "volume_mwh": volume,
        "duration_minutes": duration,
        "from_minute": from_minute,
        "to_minute": to_minute,
        "ramp_rate_mw_per_min": rate,
        "allowed_rate_mw_per_min": allowed,
        "lead_minutes": lead,
        "leaving_zero": leaving_zero,
        "previous_acceptance_id": previous["acceptance_id"] if previous else None,
        "previous_at_zero": previous_at_zero,
        "gap_from_previous_minutes": gap_minutes,
        "market_index_price_gbp_per_mwh": index_price,
    }


def eligible_for_pricing(record: dict[str, Any], view: dict[str, Any]) -> bool:
    return (not record["so_flag"]
            and view["duration_minutes"] >= CADL_MINUTES
            and abs(view["volume_mwh"]) >= DE_MINIMIS_MWH)


def derive_flags(record: dict[str, Any], unit: dict[str, Any],
                 view: dict[str, Any], tags: set[str]) -> list[str]:
    flags: list[str] = []
    volume = view["volume_mwh"]
    if view["ramp_rate_mw_per_min"] \
            > view["allowed_rate_mw_per_min"] + RUN_RATE_TOLERANCE_MW_PER_MIN:
        flags.append("RUN_RATE_EXCEEDED")
    if record["to_level_mw"] > unit["maximum_export_limit_mw"] + 1e-9:
        flags.append("ABOVE_MAXIMUM_EXPORT_LIMIT")
    if record["to_level_mw"] < unit["maximum_import_limit_mw"] - 1e-9:
        flags.append("BELOW_MAXIMUM_IMPORT_LIMIT")
    if 1e-9 < record["to_level_mw"] < unit["stable_export_limit_mw"] - 1e-9:
        flags.append("BELOW_STABLE_EXPORT_LIMIT")
    if view["leaving_zero"] \
            and view["lead_minutes"] < unit["notice_to_deviate_minutes"] - 1e-9:
        flags.append("NOTICE_TO_DEVIATE_NOT_GIVEN")
    if view["gap_from_previous_minutes"] is not None:
        at_zero_now = abs(record["to_level_mw"]) < 1e-9
        if at_zero_now and view["previous_at_zero"] is False \
                and 0.0 <= view["gap_from_previous_minutes"] \
                < unit["minimum_non_zero_time_minutes"]:
            flags.append("MINIMUM_NON_ZERO_TIME_BREACHED")
        if not at_zero_now and view["previous_at_zero"] is True \
                and 0.0 <= view["gap_from_previous_minutes"] \
                < unit["minimum_zero_time_minutes"]:
            flags.append("MINIMUM_ZERO_TIME_BREACHED")
    if view["lead_minutes"] < SHORT_NOTICE_MINUTES:
        flags.append("SHORT_NOTICE_ACCEPTANCE")
    if view["duration_minutes"] < CADL_MINUTES:
        flags.append("CADL_FLAGGED")
    if record["so_flag"]:
        flags.append("SO_FLAGGED")
    if ZERO_VOLUME_MWH < abs(volume) < DE_MINIMIS_MWH:
        flags.append("DE_MINIMIS_VOLUME")
    if abs(volume) <= ZERO_VOLUME_MWH:
        flags.append("ZERO_VOLUME_ACCEPTANCE")
    if view["to_minute"] > SETTLEMENT_PERIOD_MINUTES + 1e-9:
        flags.append("SPANS_PERIOD_BOUNDARY")
    if record["deemed"]:
        flags.append("DEEMED_ACCEPTANCE")
    if record["replacement_reserve"]:
        flags.append("REPLACEMENT_RESERVE_ACTION")
    index_price = view["market_index_price_gbp_per_mwh"]
    if volume > ZERO_VOLUME_MWH:
        if record["price_gbp_per_mwh"] < 0.0:
            flags.append("NEGATIVE_OFFER_PRICE")
        if record["price_gbp_per_mwh"] < index_price - WIDE_PRICE_MARGIN_GBP:
            flags.append("OFFER_PRICE_BELOW_MARKET_INDEX")
    if volume < -ZERO_VOLUME_MWH \
            and record["price_gbp_per_mwh"] > index_price + WIDE_PRICE_MARGIN_GBP:
        flags.append("BID_PRICE_ABOVE_MARKET_INDEX")
    if abs(volume) > ZERO_VOLUME_MWH \
            and (volume > 0) != (record["bid_offer_pair_number"] > 0):
        flags.append("PAIR_DIRECTION_CONTRADICTS_VOLUME")
    flags.extend(tags)
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Transmission losses and party positions                                     #
# --------------------------------------------------------------------------- #
def loss_multipliers(delivering_mwh: float,
                     offtaking_mwh: float) -> tuple[float, float]:
    """The multipliers that share transmission losses between the two sides.

    Losses are the difference between what was put onto the network and what came
    off it, and the code shares them forty-five to fifty-five between generation
    and demand. The multipliers follow from that split and from nothing else,
    which is why they are derived here rather than published: a stored multiplier
    is a multiplier that can disagree with the metering it came from.
    """
    if delivering_mwh <= 0.0 or offtaking_mwh <= 0.0:
        return 1.0, 1.0
    losses = delivering_mwh - offtaking_mwh
    delivering = 1.0 - LOSS_SHARE_DELIVERING * losses / delivering_mwh
    offtaking = 1.0 + (1.0 - LOSS_SHARE_DELIVERING) * losses / offtaking_mwh
    return delivering, offtaking


def build_positions(rng: random.Random, parties: list[dict[str, Any]],
                    periods: list[dict[str, Any]],
                    accepted_by_party: dict[tuple[str, str, int], float],
                    niv_by_period: dict[tuple[str, int], float]
                    ) -> list[dict[str, Any]]:
    """Each party's metered and contracted position in each settlement period.

    The contract volume is worked backwards from the imbalance the party is meant
    to end up with, so that the file closes: every party's imbalance adds up to
    the opposite of the net imbalance volume, because what the market did not
    balance for itself is exactly what the system operator had to buy.
    """
    profile = {}
    for index, party in enumerate(parties):
        if party["role"] == "GENERATOR":
            share = rng.uniform(0.6, 1.0)
        elif party["role"] == "SUPPLIER":
            share = -rng.uniform(0.6, 1.0)
        elif party["role"] == "VERTICAL":
            share = rng.uniform(-0.6, 0.6)
        else:
            share = rng.uniform(-0.35, 0.35)
        profile[party["party_id"]] = (share, rng.uniform(220.0, 1900.0))

    out: list[dict[str, Any]] = []
    for row in periods:
        key = (row["settlement_date"], row["settlement_period"])
        shape = DEMAND_SHAPE[row["settlement_period"] - 1]
        metered: dict[str, float] = {}
        for party in parties:
            share, base = profile[party["party_id"]]
            level = base * share * (0.55 + 0.7 * shape) * rng.uniform(0.9, 1.1)
            metered[party["party_id"]] = level * 0.5
        delivering = sum(v for v in metered.values() if v > 0.0)
        offtaking = -sum(v for v in metered.values() if v < 0.0)
        if delivering <= 0.0 or offtaking <= 0.0:
            continue
        # Scale the demand side so the week's losses are a constant share of what
        # was delivered, which is what makes the loss multipliers meaningful.
        wanted = delivering * (1.0 - TRANSMISSION_LOSS_RATE)
        factor = wanted / offtaking
        for party_id, value in metered.items():
            if value < 0.0:
                metered[party_id] = value * factor
        offtaking = wanted
        delivering_tlm, offtaking_tlm = loss_multipliers(delivering, offtaking)

        wanted_total = -niv_by_period.get(key, 0.0)
        draws = {party["party_id"]: rng.uniform(-1.0, 1.0) for party in parties}
        spread = sum(abs(value) for value in draws.values()) or 1.0
        scale = max(4.0, abs(wanted_total)) * 1.6
        imbalances = {party_id: value / spread * scale
                      for party_id, value in draws.items()}
        correction = wanted_total - sum(imbalances.values())
        largest = max(parties, key=lambda p: abs(metered[p["party_id"]]))
        imbalances[largest["party_id"]] += correction

        for party in parties:
            party_id = party["party_id"]
            value = metered[party_id]
            credited = value * (delivering_tlm if value > 0.0 else offtaking_tlm)
            accepted = accepted_by_party.get(
                (party_id, row["settlement_date"], row["settlement_period"]), 0.0)
            contract = credited - accepted - imbalances[party_id]
            out.append({
                "party_id": party_id,
                "settlement_date": row["settlement_date"],
                "settlement_period": row["settlement_period"],
                "metered_volume_mwh": round(value, 4),
                "contract_volume_mwh": round(contract, 4),
            })
    return out


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    plant_rows = build_plant_types()
    zone_rows = build_zones()
    interconnector_rows = build_interconnectors()
    party_rows = build_parties(rng)
    unit_rows = build_units(rng, party_rows, plant_rows)

    start = datetime.combine(anchor.date(), time(0, 0), tzinfo=timezone.utc)
    scarce: set[tuple[str, int]] = set()
    for _ in range(44):
        day = rng.randrange(SETTLEMENT_DAYS)
        period = rng.choice([34, 35, 36, 37, 38, 19, 20, 21])
        scarce.add(((start + timedelta(days=day)).date().isoformat(), period))
    quiet: set[tuple[str, int]] = set()
    for _ in range(14):
        day = rng.randrange(SETTLEMENT_DAYS)
        period = rng.choice([5, 6, 7, 8, 9, 10, 11])
        quiet.add(((start + timedelta(days=day)).date().isoformat(), period))

    period_rows = build_settlement_periods(rng, unit_rows, anchor, scarce)
    acceptance_rows = build_acceptances(rng, unit_rows, period_rows, count,
                                        scarce, quiet)

    units = {unit["bm_unit_id"]: unit for unit in unit_rows}
    periods = {(row["settlement_date"], row["settlement_period"]): row
               for row in period_rows}
    fleet = sum(unit["capacity_mw"] for unit in unit_rows)

    chains: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in acceptance_rows:
        chains[record["bm_unit_id"]].append(record)
    previous_of: dict[str, dict[str, Any] | None] = {}
    for chain in chains.values():
        chain.sort(key=lambda r: (parse_time(r["from_time_utc"]),
                                  r["acceptance_id"]))
        earlier = None
        for record in chain:
            previous_of[record["acceptance_id"]] = earlier
            earlier = record

    views: dict[str, dict[str, Any]] = {}
    by_period: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in acceptance_rows:
        key = (record["settlement_date"], record["settlement_period"])
        index_price = periods[key]["market_index_price_gbp_per_mwh"]
        views[record["acceptance_id"]] = acceptance_view(
            record, units[record["bm_unit_id"]],
            previous_of[record["acceptance_id"]], index_price)
        by_period[key].append(record)

    niv_by_period: dict[tuple[str, int], float] = {}
    accepted_by_party: dict[tuple[str, str, int], float] = defaultdict(float)
    for row in period_rows:
        key = (row["settlement_date"], row["settlement_period"])
        actions = []
        for record in by_period.get(key, []):
            view = views[record["acceptance_id"]]
            actions.append({"id": record["acceptance_id"],
                            "volume": view["volume_mwh"],
                            "price": record["price_gbp_per_mwh"],
                            "eligible": eligible_for_pricing(record, view)})
            accepted_by_party[(record["party_id"], key[0], key[1])] += \
                view["volume_mwh"]
        margin = row["available_capacity_mw"] - row["national_demand_forecast_mw"]
        probability = loss_of_load_probability(margin, DEMAND_FORECAST_SIGMA_MW)
        outcome = tag_and_price(actions, PAR_VOLUME_MWH,
                                row["market_index_price_gbp_per_mwh"],
                                VALUE_OF_LOST_LOAD_GBP_PER_MWH * probability)
        niv_by_period[key] = outcome["net_imbalance_volume_mwh"]
        for record in by_period.get(key, []):
            record["synthetic_expected_flags"] = derive_flags(
                record, units[record["bm_unit_id"]],
                views[record["acceptance_id"]],
                outcome["tags"][record["acceptance_id"]])

    position_rows = build_positions(rng, party_rows, period_rows,
                                    accepted_by_party, niv_by_period)

    policy = {
        "name": "Single imbalance pricing and balancing mechanism settlement",
        "standard": "Great Britain Balancing and Settlement Code pricing as "
                    "amended by P305 -- a single imbalance price per settlement "
                    "period, set by the volume-weighted average price of the most "
                    "expensive megawatt hour of net energy actions after system, "
                    "duration, de minimis and arbitrage tagging, with a reserve "
                    "scarcity price of the value of lost load multiplied by the "
                    "loss of load probability.",
        "as_of_utc": iso_utc(anchor),
        "first_settlement_date": period_rows[0]["settlement_date"],
        "last_settlement_date": period_rows[-1]["settlement_date"],
        "settlement_period_minutes": SETTLEMENT_PERIOD_MINUTES,
        "periods_per_day": PERIODS_PER_DAY,
        "par_volume_mwh": PAR_VOLUME_MWH,
        "de_minimis_mwh": DE_MINIMIS_MWH,
        "continuous_acceptance_duration_limit_minutes": CADL_MINUTES,
        "short_notice_minutes": SHORT_NOTICE_MINUTES,
        "zero_volume_mwh": ZERO_VOLUME_MWH,
        "value_of_lost_load_gbp_per_mwh": VALUE_OF_LOST_LOAD_GBP_PER_MWH,
        "loss_share_delivering": LOSS_SHARE_DELIVERING,
        "run_rate_tolerance_mw_per_min": RUN_RATE_TOLERANCE_MW_PER_MIN,
        "wide_price_margin_gbp_per_mwh": WIDE_PRICE_MARGIN_GBP,
        "demand_forecast_sigma_mw": DEMAND_FORECAST_SIGMA_MW,
        "installed_capacity_mw": round(fleet, 1),
        "notes": "The grid supply point groups, the interconnectors and their "
                 "capacities, the plant technologies and their dynamic "
                 "characteristics are real published infrastructure. The parties, "
                 "the balancing mechanism units, every acceptance and every "
                 "metered position are invented.",
    }

    return {
        "policy": policy,
        "plant_types": plant_rows,
        "gsp_groups": zone_rows,
        "interconnectors": interconnector_rows,
        "parties": party_rows,
        "bm_units": unit_rows,
        "settlement_periods": period_rows,
        "party_positions": position_rows,
        "acceptances": acceptance_rows,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, closed arithmetic."""
    parties = {p["party_id"]: p for p in body["parties"]}
    units = {u["bm_unit_id"]: u for u in body["bm_units"]}
    plants = {p["plant_type"] for p in body["plant_types"]}
    zones = {z["gsp_group"] for z in body["gsp_groups"]}
    periods = {(p["settlement_date"], p["settlement_period"]): p
               for p in body["settlement_periods"]}
    if len(parties) != len(body["parties"]):
        raise AssertionError("duplicate party")
    if len(units) != len(body["bm_units"]):
        raise AssertionError("duplicate bm unit")
    if len(periods) != len(body["settlement_periods"]):
        raise AssertionError("duplicate settlement period")
    for unit in body["bm_units"]:
        if unit["party_id"] not in parties:
            raise AssertionError(f"{unit['bm_unit_id']}: unknown party")
        if unit["plant_type"] not in plants:
            raise AssertionError(f"{unit['bm_unit_id']}: unknown plant type")
        if unit["gsp_group"] not in zones:
            raise AssertionError(f"{unit['bm_unit_id']}: unknown zone")
        if unit["capacity_mw"] <= 0:
            raise AssertionError(f"{unit['bm_unit_id']}: no capacity")
        if unit["maximum_import_limit_mw"] > 0:
            raise AssertionError(f"{unit['bm_unit_id']}: an import limit above "
                                 "zero")
        if unit["stable_export_limit_mw"] > unit["maximum_export_limit_mw"]:
            raise AssertionError(f"{unit['bm_unit_id']}: stable above maximum")
        if len(unit["run_up_rates_mw_per_min"]) != 3 \
                or len(unit["run_down_rates_mw_per_min"]) != 3:
            raise AssertionError(f"{unit['bm_unit_id']}: three rates are needed")
        if unit["run_rate_breakpoints_mw"][0] \
                > unit["run_rate_breakpoints_mw"][1]:
            raise AssertionError(f"{unit['bm_unit_id']}: breakpoints out of order")
    for row in body["settlement_periods"]:
        if not 1 <= row["settlement_period"] <= PERIODS_PER_DAY:
            raise AssertionError(f"{row['settlement_period']}: not a period")
        if row["national_demand_forecast_mw"] <= 0 \
                or row["available_capacity_mw"] <= 0:
            raise AssertionError("a period with no demand or no capacity")
    seen = set()
    for record in body["acceptances"]:
        identifier = record["acceptance_id"]
        if identifier in seen:
            raise AssertionError(f"duplicate acceptance {identifier}")
        seen.add(identifier)
        if record["bm_unit_id"] not in units:
            raise AssertionError(f"{identifier}: unknown unit")
        if record["party_id"] != units[record["bm_unit_id"]]["party_id"]:
            raise AssertionError(f"{identifier}: a party that does not own the "
                                 "unit")
        if (record["settlement_date"], record["settlement_period"]) not in periods:
            raise AssertionError(f"{identifier}: unknown settlement period")
        if record["bid_offer_pair_number"] == 0:
            raise AssertionError(f"{identifier}: pair zero does not exist")
        if parse_time(record["acceptance_time_utc"]) \
                > parse_time(record["from_time_utc"]):
            raise AssertionError(f"{identifier}: accepted after it started")
        if parse_time(record["to_time_utc"]) \
                <= parse_time(record["from_time_utc"]):
            raise AssertionError(f"{identifier}: ends before it starts")
        for flag in record["synthetic_expected_flags"]:
            if flag not in EXPECTED_FLAG_CODES:
                raise AssertionError(f"{identifier}: {flag} is not declared")
    fired = {flag for record in body["acceptances"]
             for flag in record["synthetic_expected_flags"]}
    unreachable = sorted(set(EXPECTED_FLAG_CODES) - fired)
    if unreachable:
        raise AssertionError(f"findings that never fire: {unreachable}")

    by_period: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in body["party_positions"]:
        if row["party_id"] not in parties:
            raise AssertionError(f"{row['party_id']}: unknown party")
        key = (row["settlement_date"], row["settlement_period"])
        if key not in periods:
            raise AssertionError(f"{key}: a position in no settlement period")
        by_period[key].append(row)
    for key, rows in by_period.items():
        if len({row["party_id"] for row in rows}) != len(rows):
            raise AssertionError(f"{key}: a party positioned twice")
        delivering = sum(r["metered_volume_mwh"] for r in rows
                         if r["metered_volume_mwh"] > 0)
        offtaking = -sum(r["metered_volume_mwh"] for r in rows
                         if r["metered_volume_mwh"] < 0)
        if delivering <= offtaking:
            raise AssertionError(f"{key}: no transmission losses to share")
        delivering_tlm, offtaking_tlm = loss_multipliers(delivering, offtaking)
        credited = sum(r["metered_volume_mwh"]
                       * (delivering_tlm if r["metered_volume_mwh"] > 0
                          else offtaking_tlm) for r in rows)
        if abs(credited) > 1e-6:
            raise AssertionError(f"{key}: credited volumes do not net to zero "
                                 f"({credited})")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "imbalance_settlement",
                         "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["acceptances"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Volumes are megawatt hours and prices are "
                                  "pounds a megawatt hour. A positive volume is "
                                  "an offer and a negative volume is a bid. Real "
                                  "zones, interconnectors and plant technologies; "
                                  "invented parties, units and instructions."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    acceptances = payload["acceptances"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for record in acceptances:
        scenarios[record["synthetic_scenario"]] = \
            scenarios.get(record["synthetic_scenario"], 0) + 1
        for flag in record["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    return [
        f"  scenarios: {dict(sorted(scenarios.items()))}",
        f"  expected flags: {dict(sorted(flags.items()))}",
        f"  {len(acceptances):,} acceptances from "
        f"{len(payload['bm_units'])} units owned by {len(payload['parties'])} "
        f"parties, over {len(payload['settlement_periods'])} settlement periods, "
        f"with {len(payload['party_positions']):,} party positions",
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
