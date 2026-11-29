#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``fleet_compliance.json`` for the Maritime Decarbonisation Compliance
service.

Sections
--------
* ``policy``: the three regimes' constants for the reporting year -- the IMO
  carbon intensity reduction factor, the FuelEU Maritime baseline and
  reduction, the penalty rate and the energy content of a tonne of very low
  sulphur fuel oil, the banking, borrowing and pooling rules, the reward
  multipliers for renewable fuels of non-biological origin and for wind
  propulsion, the EU Emissions Trading System phase-in and scope shares, the
  allowance price, and the global warming potentials.
* ``ship_types``: 10 types with the MEPC.353(78) reference-line parameters, the
  MEPC.354(78) rating boundaries, the capacity basis each uses, and the EEXI
  reduction factor.
* ``fuels``: 14 marine fuels with their lower calorific value, tank-to-wake
  carbon, methane and nitrous oxide factors, and well-to-tank intensity, plus
  which of them need a proof of sustainability.
* ``ports``: 44 ports, whether they are in the Union and whether shore power is
  available.
* ``ships``: 320 vessels with their dimensions, machinery, ice class, wind
  propulsion, prior ratings, banked compliance surplus and allowances held.
* ``voyages``: the 5,000 voyages of the reporting year (the record set), each
  with its ports, distance, time at berth, shore power and fuel consumed at sea
  and at berth.

Seeded scenarios (``synthetic_scenario``): CLEAN, EXTRA_EU_LEG, OUTSIDE_SCOPE,
UNCERTIFIED_BIOFUEL, RFNBO_BLEND, METHANE_SLIP, OPS_SKIPPED, LONG_BERTH,
DIRTY_FUEL_MIX, MISSING_BUNKER_NOTE, IMPLAUSIBLE_SPEED,
IMPLAUSIBLE_CONSUMPTION, WIND_ASSISTED, SMALL_SHIP (voyages); and CLEAN,
RATING_D, RATING_E, PERSISTENT_D, EEXI_FAIL, EEXI_SEVERE, FUELEU_DEFICIT,
REPEAT_DEFICIT, DEEP_DEFICIT, SURPLUS_BANKED, ALLOWANCE_SHORTFALL,
NO_SHORE_POWER, NO_DOC_OF_COMPLIANCE, BORROWED_LAST_PERIOD (ships).

``synthetic_expected_flags`` is not a label copied from the scenario. Every
flag is derived by running the same arithmetic over the record's own numbers.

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

DATASET_FILENAME = "fleet_compliance.json"
DEFAULT_COUNT = 5000
DEFAULT_SEED = 542026
SCHEMA_VERSION = "1.0.0"

SHIP_COUNT = 320
REPORTING_YEAR = 2026

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
CII_REDUCTION_Z_PCT = 11.0
CII_PERSISTENT_D_YEARS = 3

FUELEU_BASELINE_GCO2E_PER_MJ = 91.16
FUELEU_REDUCTION_PCT = 2.0
FUELEU_PENALTY_EUR_PER_TONNE_VLSFO = 2400.0
VLSFO_ENERGY_MJ_PER_TONNE = 41000.0
FUELEU_CONSECUTIVE_INCREMENT = 0.1
BORROWING_LIMIT_PCT = 2.0
BORROWING_MULTIPLIER = 1.1
RFNBO_REWARD_MULTIPLIER = 2.0
RFNBO_REWARD_UNTIL_YEAR = 2033

ETS_PHASE_IN_PCT = 100.0
ETS_INTRA_UNION_SHARE_PCT = 100.0
ETS_EXTRA_UNION_SHARE_PCT = 50.0
ETS_AT_BERTH_SHARE_PCT = 100.0
ETS_MINIMUM_GROSS_TONNAGE = 5000
EUA_PRICE_EUR = 78.50

GWP100_CH4 = 25.0
GWP100_N2O = 298.0

METHANE_SLIP_SHARE_LIMIT = 0.10
BERTH_ENERGY_SHARE_LIMIT = 0.10
SPEED_TOLERANCE_KNOTS = 2.5
POWER_TOLERANCE_SHARE = 1.15
WIND_REWARD_BANDS = [(0.15, 0.95), (0.10, 0.97), (0.05, 0.99)]

# --------------------------------------------------------------------------- #
# Reference data                                                              #
# --------------------------------------------------------------------------- #
# type_id, name, capacity basis, the MEPC.353(78) reference-line a and c, the
# capacity cap (None for no cap), the four MEPC.354(78) rating boundaries, the
# EEXI reduction factor per cent, the EEDI reference-line a and c that the
# required EEXI is built from, and the voyages a ship of the type makes in a
# year. The two reference lines are different curves fitted for different
# purposes: one for the carbon a ship emits over a year of trading, the other
# for the design efficiency of the hull and machinery.
SHIP_TYPE_TABLE = [
    ("BULK", "Bulk carrier", "DWT", 4745.0, 0.622, 279000.0,
     0.86, 0.94, 1.06, 1.18, 20.0, 961.79, 0.477, 9),
    ("TANKER", "Oil tanker", "DWT", 5247.0, 0.610, None,
     0.82, 0.93, 1.08, 1.28, 20.0, 1218.80, 0.488, 11),
    ("CONTAINER", "Container ship", "DWT", 1984.0, 0.489, None,
     0.83, 0.94, 1.07, 1.19, 35.0, 174.22, 0.201, 26),
    ("GAS", "Gas carrier", "DWT", 8104.0, 0.639, None,
     0.85, 0.95, 1.06, 1.25, 20.0, 1120.00, 0.456, 10),
    ("LNG", "LNG carrier", "DWT", 9.827, 0.0, None,
     0.89, 0.98, 1.06, 1.13, 30.0, 2253.70, 0.474, 12),
    ("GENCARGO", "General cargo ship", "DWT", 31948.0, 0.792, None,
     0.83, 0.94, 1.06, 1.19, 30.0, 107.48, 0.216, 18),
    ("REEFER", "Refrigerated cargo carrier", "DWT", 4600.0, 0.557, None,
     0.78, 0.91, 1.07, 1.20, 15.0, 227.01, 0.244, 14),
    ("VEHICLE", "Ro-ro cargo ship (vehicle carrier)", "GT", 3627.0, 0.590, None,
     0.86, 0.94, 1.06, 1.16, 15.0, 780.36, 0.471, 13),
    ("ROPAX", "Ro-ro passenger ship", "GT", 2023.0, 0.460, None,
     0.76, 0.92, 1.14, 1.30, 5.0, 902.59, 0.381, 42),
    ("CRUISE", "Cruise passenger ship", "GT", 930.0, 0.383, None,
     0.87, 0.95, 1.06, 1.16, 30.0, 170.84, 0.214, 16),
]

# fuel_id, name, family, lower calorific value MJ/g, tank-to-wake carbon
# gCO2/gfuel, methane slip gCH4/gfuel, nitrous oxide gN2O/gfuel, well-to-tank
# gCO2eq/MJ, needs a proof of sustainability, is an RFNBO, the fossil pathway it
# falls back to when the proof is missing.
FUEL_TABLE = [
    ("HFO", "Heavy fuel oil", "FOSSIL", 0.0405, 3.114, 0.00005, 0.00018, 13.5,
     False, False, None),
    ("VLSFO", "Very low sulphur fuel oil", "FOSSIL", 0.0410, 3.151, 0.00005,
     0.00018, 13.2, False, False, None),
    ("MGO", "Marine gas oil", "FOSSIL", 0.0427, 3.206, 0.00005, 0.00018, 14.4,
     False, False, None),
    ("LNG_OTTO_MS", "LNG, Otto cycle medium speed dual fuel", "FOSSIL", 0.0491,
     2.750, 0.0312, 0.00011, 18.5, False, False, None),
    ("LNG_DIESEL_SS", "LNG, diesel cycle slow speed dual fuel", "FOSSIL", 0.0491,
     2.750, 0.0017, 0.00011, 18.5, False, False, None),
    ("LPG", "Liquefied petroleum gas (propane)", "FOSSIL", 0.0460, 3.000, 0.00005,
     0.00018, 7.8, False, False, None),
    ("METHANOL", "Methanol from natural gas", "FOSSIL", 0.0199, 1.375, 0.00005,
     0.00018, 31.3, False, False, None),
    ("BIO_FAME", "Fatty acid methyl ester", "BIO", 0.0370, 2.834, 0.00005,
     0.00018, 20.8, True, False, "VLSFO"),
    ("BIO_HVO", "Hydrotreated vegetable oil", "BIO", 0.0440, 3.115, 0.00005,
     0.00018, 16.1, True, False, "MGO"),
    ("BIO_LNG", "Liquefied biomethane", "BIO", 0.0491, 2.750, 0.0312, 0.00011,
     24.6, True, False, "LNG_OTTO_MS"),
    ("BIO_METHANOL", "Methanol from biomass", "BIO", 0.0199, 1.375, 0.00005,
     0.00018, 13.5, True, False, "METHANOL"),
    ("E_METHANOL", "Methanol from renewable electricity", "RFNBO", 0.0199, 1.375,
     0.00005, 0.00018, 1.2, True, True, "METHANOL"),
    ("E_AMMONIA", "Ammonia from renewable electricity", "RFNBO", 0.0186, 0.0, 0.0,
     0.00009, 0.6, True, True, "MGO"),
    ("E_LNG", "Synthetic liquefied methane", "RFNBO", 0.0491, 2.750, 0.0312,
     0.00011, 2.4, True, True, "LNG_OTTO_MS"),
]

# name, country, in the Union, shore power at the berths used, latitude,
# longitude (the positions are approximate and are used only to put a
# plausible great-circle distance between two ports).
PORT_TABLE = [
    ("Rotterdam", "NL", True, True, 51.95, 4.14),
    ("Antwerp", "BE", True, True, 51.26, 4.4),
    ("Hamburg", "DE", True, True, 53.54, 9.98),
    ("Bremerhaven", "DE", True, False, 53.54, 8.58),
    ("Le Havre", "FR", True, True, 49.48, 0.11),
    ("Marseille", "FR", True, True, 43.34, 5.36),
    ("Barcelona", "ES", True, True, 41.35, 2.16),
    ("Valencia", "ES", True, False, 39.44, -0.32),
    ("Algeciras", "ES", True, False, 36.13, -5.44),
    ("Genoa", "IT", True, True, 44.41, 8.92),
    ("Gioia Tauro", "IT", True, False, 38.45, 15.9),
    ("Trieste", "IT", True, False, 45.65, 13.76),
    ("Piraeus", "GR", True, True, 37.94, 23.64),
    ("Thessaloniki", "GR", True, False, 40.63, 22.93),
    ("Constanta", "RO", True, False, 44.17, 28.65),
    ("Gdansk", "PL", True, True, 54.4, 18.67),
    ("Gothenburg", "SE", True, True, 57.69, 11.95),
    ("Helsinki", "FI", True, True, 60.17, 24.94),
    ("Aarhus", "DK", True, True, 56.15, 10.21),
    ("Tallinn", "EE", True, True, 59.44, 24.75),
    ("Riga", "LV", True, False, 56.97, 24.11),
    ("Klaipeda", "LT", True, False, 55.7, 21.14),
    ("Dublin", "IE", True, False, 53.35, -6.21),
    ("Lisbon", "PT", True, True, 38.7, -9.14),
    ("Sines", "PT", True, False, 37.95, -8.87),
    ("Koper", "SI", True, False, 45.55, 13.73),
    ("Rijeka", "HR", True, False, 45.33, 14.44),
    ("Limassol", "CY", True, False, 34.65, 33.04),
    ("Valletta", "MT", True, False, 35.89, 14.51),
    ("Felixstowe", "GB", False, False, 51.95, 1.35),
    ("Southampton", "GB", False, True, 50.9, -1.4),
    ("Bergen", "NO", False, True, 60.39, 5.32),
    ("Istanbul", "TR", False, False, 41.01, 28.98),
    ("Alexandria", "EG", False, False, 31.2, 29.92),
    ("Jebel Ali", "AE", False, False, 25.01, 55.06),
    ("Singapore", "SG", False, True, 1.26, 103.82),
    ("Shanghai", "CN", False, True, 31.23, 121.47),
    ("Busan", "KR", False, True, 35.1, 129.04),
    ("Yokohama", "JP", False, True, 35.44, 139.64),
    ("Santos", "BR", False, False, -23.96, -46.33),
    ("Houston", "US", False, False, 29.76, -95.37),
    ("New York", "US", False, True, 40.71, -74.01),
    ("Durban", "ZA", False, False, -29.87, 31.02),
    ("Melbourne", "AU", False, False, -37.84, 144.95),
]

VOYAGE_SCENARIO_WEIGHTS = [
    ("CLEAN", 1500), ("EXTRA_EU_LEG", 620), ("OUTSIDE_SCOPE", 300),
    ("UNCERTIFIED_BIOFUEL", 260), ("RFNBO_BLEND", 240), ("METHANE_SLIP", 300),
    ("OPS_SKIPPED", 280), ("LONG_BERTH", 260), ("DIRTY_FUEL_MIX", 320),
    ("MISSING_BUNKER_NOTE", 220), ("IMPLAUSIBLE_SPEED", 200),
    ("IMPLAUSIBLE_CONSUMPTION", 200), ("WIND_ASSISTED", 180), ("SMALL_SHIP", 120),
]

SHIP_SCENARIO_WEIGHTS = [
    ("CLEAN", 96), ("RATING_D", 24), ("RATING_E", 18), ("PERSISTENT_D", 20),
    ("EEXI_FAIL", 22), ("EEXI_SEVERE", 10), ("FUELEU_DEFICIT", 26), ("REPEAT_DEFICIT", 20),
    ("DEEP_DEFICIT", 18), ("SURPLUS_BANKED", 22), ("ALLOWANCE_SHORTFALL", 20),
    ("NO_SHORE_POWER", 18), ("NO_DOC_OF_COMPLIANCE", 8),
    ("BORROWED_LAST_PERIOD", 8),
]


# --------------------------------------------------------------------------- #
# The three regimes' arithmetic (identical to the service's)                  #
# --------------------------------------------------------------------------- #
def fuel_intensity(fuel: dict[str, Any], certified: bool,
                   fuels: dict[str, dict[str, Any]]) -> tuple[float, bool]:
    """A fuel's well-to-wake intensity in gCO2eq/MJ, and whether a default was used.

    Article 10 of the FuelEU regulation is the part that bites: a fuel claimed as
    renewable without a proof of sustainability is accounted for as the fossil pathway
    it substitutes. A bunker note that says biodiesel is not a biofuel.
    """
    if fuel["needs_certificate"] and not certified:
        fallback = fuels[fuel["fallback_fuel_id"]]
        return fuel_intensity(fallback, False, fuels)[0], True
    tank_to_wake = (fuel["co2_g_per_g"] + fuel["ch4_g_per_g"] * GWP100_CH4
                    + fuel["n2o_g_per_g"] * GWP100_N2O)
    if fuel["needs_certificate"]:
        # A certified renewable fuel carries its lifecycle intensity from the proof,
        # and its combustion carbon is not counted again -- but the methane that slips
        # past the cylinder is, because it is methane whatever it was made from.
        slip = (fuel["ch4_g_per_g"] * GWP100_CH4
                + fuel["n2o_g_per_g"] * GWP100_N2O) / fuel["lcv_mj_per_g"]
        return fuel["well_to_tank_gco2e_per_mj"] + slip, False
    return (fuel["well_to_tank_gco2e_per_mj"]
            + tank_to_wake / fuel["lcv_mj_per_g"]), False


def wind_reward_factor(share: float) -> float:
    """The FuelEU reward for wind propulsion, by its share of propulsion power."""
    for threshold, factor in WIND_REWARD_BANDS:
        if share >= threshold:
            return factor
    return 1.0


def scope_shares(departure_in_union: bool, arrival_in_union: bool) -> tuple[float, float]:
    """The share of a voyage's energy at sea and at berth that the Union regulates.

    Both ends in the Union is the whole voyage; one end is half of it; neither end is
    none of it. Time at berth counts in full, but only at a Union port.
    """
    if departure_in_union and arrival_in_union:
        sea = ETS_INTRA_UNION_SHARE_PCT / 100.0
    elif departure_in_union or arrival_in_union:
        sea = ETS_EXTRA_UNION_SHARE_PCT / 100.0
    else:
        sea = 0.0
    berth = ETS_AT_BERTH_SHARE_PCT / 100.0 if arrival_in_union else 0.0
    return sea, berth


def cii_reference(ship_type: dict[str, Any], capacity: float) -> float:
    """The MEPC.353(78) reference line: a times capacity to the minus c."""
    cap = ship_type["capacity_cap"]
    effective = min(capacity, cap) if cap else capacity
    return ship_type["cii_a"] * effective ** (-ship_type["cii_c"])


def cii_rating(attained: float, required: float, ship_type: dict[str, Any]) -> str:
    """A to E, from the ratio of attained to required and the type's own boundaries."""
    if required <= 0:
        return "E"
    ratio = attained / required
    if ratio < ship_type["boundary_d1"]:
        return "A"
    if ratio < ship_type["boundary_d2"]:
        return "B"
    if ratio < ship_type["boundary_d3"]:
        return "C"
    if ratio < ship_type["boundary_d4"]:
        return "D"
    return "E"


def auxiliary_power_kw(main_engine_kw: float) -> float:
    """The EEDI auxiliary power formula, which is a step function of installed power."""
    if main_engine_kw >= 10000.0:
        return 0.025 * main_engine_kw + 250.0
    return 0.05 * main_engine_kw


def eexi_attained(ship: dict[str, Any], fuels: dict[str, dict[str, Any]]) -> float:
    """Attained EEXI in gCO2 per tonne-mile, from the machinery as it is installed.

    The shaft power limit, where one is fitted, is what the main engine may deliver,
    so it is the limited power and not the installed power that goes into the
    seventy-five per cent.
    """
    fuel = fuels[ship["main_fuel_id"]]
    available = ship["shaft_power_limit_kw"] or ship["main_engine_kw"]
    main_power = 0.75 * available
    auxiliary = auxiliary_power_kw(ship["main_engine_kw"])
    carbon = (main_power * ship["main_sfc_g_per_kwh"] * fuel["co2_g_per_g"]
              + auxiliary * ship["auxiliary_sfc_g_per_kwh"]
              * fuels[ship["auxiliary_fuel_id"]]["co2_g_per_g"])
    return carbon / (ship["eexi_capacity"] * ship["reference_speed_knots"])


def eexi_required(ship_type: dict[str, Any], capacity: float) -> float:
    """The EEDI reference line for the type, reduced by the type's EEXI factor."""
    reference = ship_type["eedi_a"] * capacity ** (-ship_type["eedi_c"])
    return reference * (1.0 - ship_type["eexi_reduction_pct"] / 100.0)


def limiting_power_for_eexi(ship: dict[str, Any], required: float,
                            fuels: dict[str, dict[str, Any]]) -> float | None:
    """The shaft power that would bring a non-compliant ship inside its required EEXI.

    Invert the attained formula for the main engine's contribution. Where the auxiliary
    engines alone already exceed the limit, no limitation helps and the answer is that
    the ship needs a different machinery arrangement.
    """
    fuel = fuels[ship["main_fuel_id"]]
    auxiliary = auxiliary_power_kw(ship["main_engine_kw"])
    auxiliary_carbon = (auxiliary * ship["auxiliary_sfc_g_per_kwh"]
                        * fuels[ship["auxiliary_fuel_id"]]["co2_g_per_g"])
    budget = (required * ship["eexi_capacity"] * ship["reference_speed_knots"]
              - auxiliary_carbon)
    if budget <= 0:
        return None
    power = budget / (0.75 * ship["main_sfc_g_per_kwh"] * fuel["co2_g_per_g"])
    return min(power, ship["main_engine_kw"])


def fueleu_target(year: int) -> float:
    """The GHG intensity limit for the reporting year."""
    return FUELEU_BASELINE_GCO2E_PER_MJ * (1.0 - FUELEU_REDUCTION_PCT / 100.0)


def fueleu_penalty(deficit_gco2e: float, intensity: float,
                   consecutive_years: int) -> float:
    """Article 23: the deficit priced as the fuel it would have taken to close it.

    The deficit is in grams of carbon dioxide equivalent; dividing by the intensity
    turns it into megajoules, and dividing by the energy in a tonne of very low
    sulphur fuel oil turns that into tonnes. The multiplier rises a tenth for every
    consecutive period a ship has been in deficit.
    """
    if deficit_gco2e >= 0 or intensity <= 0:
        return 0.0
    tonnes = abs(deficit_gco2e) / (intensity * VLSFO_ENERGY_MJ_PER_TONNE)
    multiplier = 1.0 + FUELEU_CONSECUTIVE_INCREMENT * max(0, consecutive_years - 1)
    return tonnes * FUELEU_PENALTY_EUR_PER_TONNE_VLSFO * multiplier


# --------------------------------------------------------------------------- #
# Reference section builders                                                  #
# --------------------------------------------------------------------------- #
def build_ship_types() -> list[dict[str, Any]]:
    out = []
    for (type_id, name, basis, cii_a, cii_c, cap, d1, d2, d3, d4, reduction,
         eedi_a, eedi_c, voyages) in SHIP_TYPE_TABLE:
        out.append({
            "ship_type_id": type_id, "name": name, "capacity_basis": basis,
            "cii_a": cii_a, "cii_c": cii_c, "capacity_cap": cap,
            "boundary_d1": d1, "boundary_d2": d2, "boundary_d3": d3,
            "boundary_d4": d4, "eexi_reduction_pct": reduction,
            "eedi_a": eedi_a, "eedi_c": eedi_c, "voyages_per_year": voyages,
            "note": f"{name}: carbon intensity against {basis.lower()}, rated at "
                    f"{d1}/{d2}/{d3}/{d4} of the required value, with the design "
                    f"index reduced {reduction:.0f} per cent below its reference line.",
        })
    return out


def build_fuels() -> list[dict[str, Any]]:
    out = []
    for (fuel_id, name, family, lcv, co2, ch4, n2o, wtt, certificate, rfnbo,
         fallback) in FUEL_TABLE:
        out.append({
            "fuel_id": fuel_id, "name": name, "family": family,
            "lcv_mj_per_g": lcv, "co2_g_per_g": co2, "ch4_g_per_g": ch4,
            "n2o_g_per_g": n2o, "well_to_tank_gco2e_per_mj": wtt,
            "needs_certificate": certificate, "is_rfnbo": rfnbo,
            "fallback_fuel_id": fallback,
            "note": f"{name}: {lcv * 1000:.1f} MJ per kilogram, {co2:.3f} grams of "
                    f"carbon dioxide a gram burnt"
                    + (f", {ch4 * 100:.2f} per cent of the fuel mass slipping as "
                       "methane" if ch4 >= 0.001 else "") + ".",
        })
    return out


def build_ports() -> list[dict[str, Any]]:
    out = []
    for index, (name, country, in_union, shore_power, lat, lon) \
            in enumerate(PORT_TABLE):
        out.append({
            "port_id": f"PORT-{index + 1001}", "name": name, "country": country,
            "in_union": in_union, "shore_power_available": shore_power,
            "latitude": lat, "longitude": lon,
            "note": f"{name} ({country}): "
                    + ("inside the Union" if in_union else "outside the Union")
                    + (", shore power at the berth." if shore_power
                       else ", no shore power."),
        })
    return out


def weighted_scenarios(weights: list[tuple[str, int]], count: int) -> list[str]:
    total = sum(w for _, w in weights)
    out: list[str] = []
    for name, weight in weights:
        out.extend([name] * max(1, round(count * weight / total)))
    while len(out) > count:
        out.pop(out.index("CLEAN"))
    while len(out) < count:
        out.append("CLEAN")
    return out


SHIP_DIMENSIONS = {
    "BULK": (20000.0, 300000.0, 0.55, 6000.0, 25000.0, 12.5, 15.5),
    "TANKER": (15000.0, 320000.0, 0.53, 7000.0, 30000.0, 13.0, 16.0),
    "CONTAINER": (12000.0, 230000.0, 1.05, 10000.0, 75000.0, 17.0, 24.0),
    "GAS": (5000.0, 60000.0, 1.00, 5000.0, 20000.0, 14.0, 17.5),
    "LNG": (100000.0, 130000.0, 1.10, 25000.0, 40000.0, 17.5, 20.0),
    "GENCARGO": (3000.0, 30000.0, 0.75, 2000.0, 9000.0, 11.5, 15.0),
    "REEFER": (5000.0, 15000.0, 0.80, 6000.0, 15000.0, 16.0, 21.0),
    "VEHICLE": (30000.0, 75000.0, 0.30, 10000.0, 20000.0, 16.0, 20.0),
    "ROPAX": (10000.0, 60000.0, 0.25, 8000.0, 40000.0, 18.0, 25.0),
    "CRUISE": (25000.0, 230000.0, 0.11, 20000.0, 70000.0, 17.0, 23.0),
}

SHIP_NAME_FIRST = ["Nordic", "Atlantic", "Baltic", "Adriatic", "Iberian", "Celtic",
                   "Aegean", "Thyrrenian", "Frisian", "Hanseatic", "Ligurian",
                   "Pontic", "Boreal", "Austral", "Levant", "Anatolian"]
SHIP_NAME_SECOND = ["Harrier", "Kestrel", "Marlin", "Pioneer", "Sentinel", "Voyager",
                    "Endeavour", "Meridian", "Horizon", "Lantern", "Vanguard",
                    "Beacon", "Sovereign", "Pathfinder", "Mariner", "Trader",
                    "Explorer", "Guardian", "Compass", "Anchor"]


def build_ships(rng: random.Random, types: list[dict[str, Any]],
                fuels: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    scenarios = weighted_scenarios(SHIP_SCENARIO_WEIGHTS, SHIP_COUNT)
    rng.shuffle(scenarios)
    out = []
    for index in range(SHIP_COUNT):
        scenario = scenarios[index]
        ship_type = types[index % len(types)]
        type_id = ship_type["ship_type_id"]
        low, high, ratio, power_low, power_high, speed_low, speed_high = \
            SHIP_DIMENSIONS[type_id]
        position = rng.random()
        primary = low + position * (high - low)
        if ship_type["capacity_basis"] == "DWT":
            deadweight = round(primary, 0)
            gross_tonnage = round(primary * ratio, 0)
        else:
            gross_tonnage = round(primary, 0)
            deadweight = round(primary * ratio, 0)
        if scenario == "SMALL_SHIP_UNUSED":
            gross_tonnage = round(rng.uniform(1200.0, 4500.0), 0)
        capacity = deadweight if ship_type["capacity_basis"] == "DWT" \
            else gross_tonnage
        eexi_capacity = gross_tonnage if type_id in ("ROPAX", "CRUISE") \
            else deadweight

        main_fuel_id = rng.choices(
            ["HFO", "VLSFO", "MGO", "LNG_OTTO_MS", "LNG_DIESEL_SS", "METHANOL", "LPG"],
            weights=[26, 30, 14, 12, 8, 6, 4], k=1)[0]
        auxiliary_fuel_id = "MGO"
        main_sfc = round(rng.uniform(165.0, 200.0), 1)
        auxiliary_sfc = round(rng.uniform(200.0, 230.0), 1)
        speed = round(speed_low + position * (speed_high - speed_low)
                      + rng.uniform(-0.8, 0.8), 2)

        # The machinery is sized backwards from the design index the ship is meant to
        # land on, because an engine drawn out of a hat produces an EEXI nowhere near
        # the reference line the regulation measures it against.
        required = eexi_required(ship_type, eexi_capacity)
        target_ratio = rng.uniform(0.72, 0.97)
        if scenario == "EEXI_FAIL":
            target_ratio = rng.uniform(1.04, 1.32)
        elif scenario == "EEXI_SEVERE":
            # An old steam-turbine or a high-speed hull can sit two or three times its
            # required index, which is where a power limitation stops being an option.
            target_ratio = rng.uniform(2.8, 4.2)
        attained_target = required * target_ratio
        main_cf = fuels[main_fuel_id]["co2_g_per_g"]
        auxiliary_cf = fuels[auxiliary_fuel_id]["co2_g_per_g"]
        budget = attained_target * eexi_capacity * speed
        power = ((budget - 250.0 * auxiliary_sfc * auxiliary_cf)
                 / (0.75 * main_sfc * main_cf + 0.025 * auxiliary_sfc * auxiliary_cf))
        if power < 10000.0:
            power = budget / (0.75 * main_sfc * main_cf
                              + 0.05 * auxiliary_sfc * auxiliary_cf)
        power = round(min(max(power, power_low * 0.5), power_high * 1.6), 0)

        previous = []
        for _ in range(3):
            if scenario == "PERSISTENT_D":
                previous.append("D")
            elif scenario == "RATING_E":
                previous.append(rng.choice(["D", "E"]))
            else:
                previous.append(rng.choices(["A", "B", "C", "D", "E"],
                                            weights=[12, 22, 42, 18, 6], k=1)[0])
        consecutive = 0
        if scenario == "REPEAT_DEFICIT":
            consecutive = rng.randint(2, 4)
        elif scenario in ("FUELEU_DEFICIT", "DEEP_DEFICIT"):
            consecutive = rng.choice([0, 0, 1])

        banked = 0.0
        if scenario == "SURPLUS_BANKED":
            banked = round(rng.uniform(4.0e8, 2.4e9), 0)
        elif rng.random() < 0.18:
            banked = round(rng.uniform(1.0e7, 3.0e8), 0)

        wind_share = 0.0
        if rng.random() < 0.10:
            wind_share = round(rng.uniform(0.03, 0.19), 3)

        shore_power_capable = scenario != "NO_SHORE_POWER" and rng.random() < 0.72
        first = SHIP_NAME_FIRST[index % len(SHIP_NAME_FIRST)]
        second = SHIP_NAME_SECOND[(index // len(SHIP_NAME_FIRST))
                                  % len(SHIP_NAME_SECOND)]
        out.append({
            "imo_number": f"IMO{9400001 + index}",
            "name": f"{first} {second} {index % 9 + 1}",
            "ship_type_id": type_id,
            "operator": rng.choice(["Kestrelline", "Marevia Shipping", "Northgate Bulk",
                                    "Saltwind Carriers", "Vanderlinde Marine",
                                    "Aurora Ferries"]),
            "gross_tonnage": gross_tonnage,
            "deadweight_tonnes": deadweight,
            "cii_capacity": capacity,
            "eexi_capacity": eexi_capacity,
            "main_engine_kw": power,
            "shaft_power_limit_kw": None,
            "minimum_propulsion_kw": round(power * rng.uniform(0.26, 0.42), 0),
            "main_sfc_g_per_kwh": main_sfc,
            "auxiliary_sfc_g_per_kwh": auxiliary_sfc,
            "main_fuel_id": main_fuel_id,
            "auxiliary_fuel_id": auxiliary_fuel_id,
            "reference_speed_knots": speed,
            "built_year": rng.randint(2004, 2024),
            "ice_class": rng.choices(["NONE", "IC", "IB", "IA"],
                                     weights=[78, 10, 8, 4], k=1)[0],
            "wind_propulsion_share": wind_share,
            "shore_power_capable": shore_power_capable,
            "document_of_compliance_valid": scenario != "NO_DOC_OF_COMPLIANCE",
            "borrowed_last_period": scenario == "BORROWED_LAST_PERIOD",
            "previous_cii_ratings": previous,
            "consecutive_deficit_periods": consecutive,
            "banked_surplus_gco2e": banked,
            "allowances_held": 0,
            "synthetic_scenario": scenario,
            "synthetic_expected_flags": [],
        })
    return out


# --------------------------------------------------------------------------- #
# The record set: the reporting year's voyages                                #
# --------------------------------------------------------------------------- #
ROUTING_FACTOR = 1.18


def great_circle_nm(first: dict[str, Any], second: dict[str, Any]) -> float:
    lat1, lon1 = math.radians(first["latitude"]), math.radians(first["longitude"])
    lat2, lon2 = math.radians(second["latitude"]), math.radians(second["longitude"])
    central = 2.0 * math.asin(math.sqrt(
        math.sin((lat2 - lat1) / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2.0) ** 2))
    return 3440.065 * central


BLEND_STRATEGY = {
    "CLEAN": (0.030, 0.085), "SURPLUS_BANKED": (0.110, 0.200),
    "FUELEU_DEFICIT": (0.0, 0.0), "REPEAT_DEFICIT": (0.0, 0.0),
    "DEEP_DEFICIT": (0.0, 0.0),
}


def build_voyages(rng: random.Random, ships: list[dict[str, Any]],
                  types: dict[str, dict[str, Any]], ports: list[dict[str, Any]],
                  fuels: dict[str, dict[str, Any]], count: int,
                  anchor: datetime) -> list[dict[str, Any]]:
    union_ports = [p for p in ports if p["in_union"]]
    other_ports = [p for p in ports if not p["in_union"]]

    # Share the reporting year's voyages out in proportion to how often a ship of
    # each type sails.
    weights = [types[s["ship_type_id"]]["voyages_per_year"] for s in ships]
    total_weight = sum(weights)
    allocation = [max(3, round(count * w / total_weight)) for w in weights]
    while sum(allocation) > count:
        allocation[allocation.index(max(allocation))] -= 1
    while sum(allocation) < count:
        allocation[allocation.index(min(allocation))] += 1

    slots: list[tuple[int, int]] = []
    for ship_index, voyages in enumerate(allocation):
        for position in range(voyages):
            slots.append((ship_index, position))

    # Scenarios that need a particular kind of ship are placed first, on a ship that
    # really is of that kind, so that the scenario is true of the data rather than
    # true of a label.
    wanted = weighted_scenarios(VOYAGE_SCENARIO_WEIGHTS, len(slots))
    rng.shuffle(wanted)
    assignment: dict[tuple[int, int], str] = {}
    constrained = {
        "WIND_ASSISTED": lambda s: s["wind_propulsion_share"] >= 0.05,
        "SMALL_SHIP": lambda s: s["gross_tonnage"] < ETS_MINIMUM_GROSS_TONNAGE,
        "OPS_SKIPPED": lambda s: s["shore_power_capable"],
    }
    remaining = list(wanted)
    for name, predicate in constrained.items():
        pool = [slot for slot in slots
                if slot not in assignment and predicate(ships[slot[0]])]
        rng.shuffle(pool)
        needed = [x for x in remaining if x == name]
        for slot, scenario in zip(pool, needed):
            assignment[slot] = scenario
        placed = min(len(pool), len(needed))
        for _ in range(placed):
            remaining.remove(name)
        for _ in range(len(needed) - placed):
            remaining.remove(name)
            remaining.append("CLEAN")
    free = [slot for slot in slots if slot not in assignment]
    rng.shuffle(free)
    for slot, scenario in zip(free, remaining):
        assignment[slot] = scenario

    voyages: list[dict[str, Any]] = []
    index = 0
    for ship_index, ship in enumerate(ships):
        ship_type = types[ship["ship_type_id"]]
        own = [(ship_index, position) for position in range(allocation[ship_index])]
        # A ship trades a pattern, not a random walk: a short-sea ship stays inside
        # the Union and a deep-sea ship does not.
        short_sea = ship["ship_type_id"] in ("ROPAX", "GENCARGO", "REEFER") \
            or rng.random() < 0.45
        drafts = []
        for slot in own:
            scenario = assignment[slot]
            if scenario == "OUTSIDE_SCOPE":
                departure = rng.choice(other_ports)
                arrival = rng.choice([p for p in other_ports
                                      if p["port_id"] != departure["port_id"]])
            elif scenario == "EXTRA_EU_LEG":
                departure = rng.choice(other_ports)
                arrival = rng.choice(union_ports)
                if rng.random() < 0.5:
                    departure, arrival = arrival, departure
            elif scenario == "LONG_BERTH" or short_sea:
                departure = rng.choice(union_ports)
                arrival = rng.choice([p for p in union_ports
                                      if p["port_id"] != departure["port_id"]])
            else:
                departure = rng.choice(union_ports)
                arrival = rng.choice(other_ports)
                if rng.random() < 0.5:
                    departure, arrival = arrival, departure
            distance = round(max(60.0, great_circle_nm(departure, arrival)
                                 * ROUTING_FACTOR * rng.uniform(0.96, 1.08)), 1)
            service_speed = ship["reference_speed_knots"] * rng.uniform(0.72, 0.94)
            hours_at_sea = distance / service_speed
            if scenario == "IMPLAUSIBLE_SPEED":
                hours_at_sea = distance / (ship["reference_speed_knots"]
                                           + rng.uniform(3.0, 7.0))
            berth = rng.uniform(8.0, 30.0)
            if ship["ship_type_id"] in ("CRUISE", "ROPAX"):
                berth = rng.uniform(3.0, 12.0)
            if scenario == "LONG_BERTH":
                berth = rng.uniform(60.0, 190.0)
            drafts.append({"slot": slot, "scenario": scenario,
                           "departure": departure, "arrival": arrival,
                           "distance": distance, "hours_at_sea": hours_at_sea,
                           "hours_at_berth": round(berth, 2)})

        # The year's carbon is set by where the ship is meant to land on the carbon
        # intensity scale, then shared over the voyages by the work each one did.
        annual_distance = sum(d["distance"] for d in drafts)
        required_cii = (1.0 - CII_REDUCTION_Z_PCT / 100.0) \
            * cii_reference(ship_type, ship["cii_capacity"])
        scenario = ship["synthetic_scenario"]
        if scenario == "RATING_D":
            ratio = rng.uniform(ship_type["boundary_d3"] + 0.01,
                                ship_type["boundary_d4"] - 0.01)
        elif scenario == "RATING_E":
            ratio = rng.uniform(ship_type["boundary_d4"] + 0.02,
                                ship_type["boundary_d4"] + 0.30)
        elif scenario == "PERSISTENT_D":
            ratio = rng.uniform(ship_type["boundary_d3"] + 0.01,
                                ship_type["boundary_d4"] - 0.01)
        else:
            ratio = rng.uniform(ship_type["boundary_d1"] - 0.10,
                                ship_type["boundary_d3"] + 0.02)
        annual_co2_g = (ratio * required_cii * ship["cii_capacity"] * annual_distance)

        blend_low, blend_high = BLEND_STRATEGY.get(scenario, (0.015, 0.075))
        blend_share = rng.uniform(blend_low, blend_high)
        blend_fuel = rng.choice(["BIO_HVO", "BIO_FAME", "BIO_METHANOL", "BIO_LNG"])
        if scenario == "SURPLUS_BANKED" and rng.random() < 0.4:
            blend_fuel = rng.choice(["E_METHANOL", "E_AMMONIA"])
        main_fuel = ship["main_fuel_id"]
        if scenario == "DEEP_DEFICIT":
            main_fuel = "METHANOL"

        # The year's fuel follows from the carbon the ship is meant to emit, and the
        # fuel in turn fixes the load the main engines were run at: a megajoule of
        # bunkers yields the engine's efficiency in shaft work, and 3.6 megajoules
        # make a kilowatt-hour. Setting the fuel without closing that loop produces
        # voyages whose reported consumption implies more power than the ship has
        # installed, which is the first thing a verifier looks for.
        base_mix: dict[str, float] = {main_fuel: 1.0 - blend_share}
        base_mix[blend_fuel] = base_mix.get(blend_fuel, 0.0) + blend_share
        base_carbon_per_mj = sum(
            portion * fuels[fuel_id]["co2_g_per_g"] / fuels[fuel_id]["lcv_mj_per_g"]
            for fuel_id, portion in base_mix.items())
        annual_energy_mj = annual_co2_g / base_carbon_per_mj
        auxiliary_kw = auxiliary_power_kw(ship["main_engine_kw"])
        hours_at_sea_total = sum(d["hours_at_sea"] for d in drafts)
        hours_at_berth_total = sum(d["hours_at_berth"] for d in drafts)
        demand_kwh = annual_energy_mj * ENGINE_EFFICIENCY / 3.6
        load_factor = ((demand_kwh - auxiliary_kw * hours_at_berth_total)
                       / (ship["main_engine_kw"] * hours_at_sea_total))
        load_factor = min(max(load_factor, 0.18), 0.92)

        for position, draft in enumerate(drafts):
            voyage_scenario = draft["scenario"]
            mix: list[tuple[str, float]] = []
            local_blend = blend_share
            if voyage_scenario == "RFNBO_BLEND":
                mix.append((rng.choice(["E_METHANOL", "E_AMMONIA", "E_LNG"]),
                            rng.uniform(0.08, 0.22)))
            if voyage_scenario == "UNCERTIFIED_BIOFUEL":
                mix.append((rng.choice(["BIO_FAME", "BIO_HVO"]),
                            rng.uniform(0.10, 0.30)))
                local_blend = 0.0
            if voyage_scenario == "METHANE_SLIP":
                mix.append(("LNG_OTTO_MS", rng.uniform(0.70, 0.95)))
            if voyage_scenario == "DIRTY_FUEL_MIX":
                mix.append(("METHANOL", rng.uniform(0.35, 0.65)))
            if local_blend > 0:
                mix.append((blend_fuel, local_blend))
            used = sum(x for _, x in mix)
            mix.append((main_fuel, max(0.05, 1.0 - used)))
            merged: dict[str, float] = {}
            for fuel_id, portion in mix:
                merged[fuel_id] = merged.get(fuel_id, 0.0) + portion
            scale = sum(merged.values())
            shares = {k: v / scale for k, v in merged.items()}

            arrival = draft["arrival"]
            uses_shore_power = (ship["shore_power_capable"]
                                and arrival["shore_power_available"]
                                and voyage_scenario != "OPS_SKIPPED"
                                and rng.random() < 0.8)
            sea_demand_kwh = (draft["hours_at_sea"] * load_factor
                              * ship["main_engine_kw"])
            berth_demand_kwh = draft["hours_at_berth"] * auxiliary_kw
            sea_energy_mj = sea_demand_kwh * 3.6 / ENGINE_EFFICIENCY
            berth_energy_mj = (0.0 if uses_shore_power
                               else berth_demand_kwh * 3.6 / ENGINE_EFFICIENCY)
            shore_power_mwh = (round(berth_demand_kwh / 1000.0, 4)
                               if uses_shore_power else 0.0)
            if voyage_scenario == "IMPLAUSIBLE_CONSUMPTION":
                # Enough over the installed power that no reading of the data makes
                # it possible, whatever load the ship was actually run at.
                excess = POWER_TOLERANCE_SHARE / load_factor * rng.uniform(1.15, 1.9)
                sea_energy_mj *= excess
                berth_energy_mj *= excess
            energy_mj = sea_energy_mj + berth_energy_mj
            berth_share = berth_energy_mj / energy_mj if energy_mj > 0 else 0.0

            lines = []
            missing_note_fuel = (sorted(shares)[rng.randrange(len(shares))]
                                 if voyage_scenario == "MISSING_BUNKER_NOTE" else None)
            for fuel_id, portion in sorted(shares.items()):
                fuel = fuels[fuel_id]
                fuel_energy = energy_mj * portion
                at_berth_energy = fuel_energy * berth_share
                at_sea_energy = fuel_energy - at_berth_energy
                certified = fuel["needs_certificate"] and not (
                    voyage_scenario == "UNCERTIFIED_BIOFUEL" and fuel["family"] == "BIO")
                note = fuel_id != missing_note_fuel
                lines.append({
                    "fuel_id": fuel_id,
                    "tonnes_at_sea": round(at_sea_energy / fuel["lcv_mj_per_g"] / 1e6,
                                           4),
                    "tonnes_at_berth": round(at_berth_energy / fuel["lcv_mj_per_g"]
                                             / 1e6, 4),
                    "certificate_id": (f"POS-{rng.randint(100000, 999999)}"
                                       if certified and fuel["needs_certificate"]
                                       else None),
                    "bunker_delivery_note": note,
                })
            lines = [line for line in lines
                     if line["tonnes_at_sea"] + line["tonnes_at_berth"] > 0]
            if not lines:
                continue
            departure_time = anchor - timedelta(
                hours=rng.uniform(24.0, 8300.0))
            voyages.append({
                "voyage_id": f"VOY-{index + 700001}",
                "imo_number": ship["imo_number"],
                "departure_port_id": draft["departure"]["port_id"],
                "arrival_port_id": arrival["port_id"],
                "departure_utc": iso_utc(departure_time),
                "arrival_utc": iso_utc(departure_time
                                       + timedelta(hours=draft["hours_at_sea"])),
                "distance_nm": draft["distance"],
                "hours_at_sea": round(draft["hours_at_sea"], 3),
                "hours_at_berth": draft["hours_at_berth"],
                "shore_power_mwh": shore_power_mwh,
                "cargo_tonnes": round(ship["deadweight_tonnes"]
                                      * rng.uniform(0.45, 0.95), 1),
                "fuel_lines": lines,
                "synthetic_scenario": voyage_scenario,
                "synthetic_expected_flags": [],
            })
            index += 1
    return voyages


# --------------------------------------------------------------------------- #
# Derived truth: the same arithmetic the service performs                     #
# --------------------------------------------------------------------------- #
ENGINE_EFFICIENCY = 0.45
OPS_SHIP_TYPES = ("CONTAINER", "ROPAX", "CRUISE")


def evaluate_voyage(voyage: dict[str, Any], ship: dict[str, Any],
                    departure: dict[str, Any], arrival: dict[str, Any],
                    fuels: dict[str, dict[str, Any]], year: int) -> dict[str, Any]:
    sea_share, berth_share = scope_shares(departure["in_union"], arrival["in_union"])
    wind = wind_reward_factor(ship["wind_propulsion_share"])
    lines = []
    energy_total = 0.0
    energy_at_berth = 0.0
    well_to_wake_g = 0.0
    methane_g = 0.0
    scoped_energy = 0.0
    scoped_energy_rewarded = 0.0
    scoped_well_to_wake_g = 0.0
    scoped_tank_to_wake_g = 0.0
    defaulted = False
    rewarded = False

    for line in voyage["fuel_lines"]:
        fuel = fuels[line["fuel_id"]]
        mass_sea_g = line["tonnes_at_sea"] * 1e6
        mass_berth_g = line["tonnes_at_berth"] * 1e6
        energy_sea = mass_sea_g * fuel["lcv_mj_per_g"]
        energy_berth = mass_berth_g * fuel["lcv_mj_per_g"]
        certified = line["certificate_id"] is not None
        intensity, used_default = fuel_intensity(fuel, certified, fuels)
        defaulted = defaulted or used_default
        reward = (RFNBO_REWARD_MULTIPLIER
                  if fuel["is_rfnbo"] and certified and year <= RFNBO_REWARD_UNTIL_YEAR
                  else 1.0)
        rewarded = rewarded or reward > 1.0
        # The Trading System rates sustainable biomass and renewable fuels of
        # non-biological origin at zero for carbon dioxide, on the same proof of
        # sustainability that FuelEU asks for -- but it still charges the methane and
        # the nitrous oxide, which are not biogenic whatever the fuel was made from.
        combustion_co2 = (0.0 if fuel["needs_certificate"] and certified
                          else fuel["co2_g_per_g"])
        tank_to_wake_per_g = (combustion_co2 + fuel["ch4_g_per_g"] * GWP100_CH4
                              + fuel["n2o_g_per_g"] * GWP100_N2O)
        in_scope_energy = energy_sea * sea_share + energy_berth * berth_share
        in_scope_mass = mass_sea_g * sea_share + mass_berth_g * berth_share
        energy_total += energy_sea + energy_berth
        energy_at_berth += energy_berth
        well_to_wake_g += intensity * (energy_sea + energy_berth)
        methane_g += fuel["ch4_g_per_g"] * GWP100_CH4 * (mass_sea_g + mass_berth_g)
        scoped_energy += in_scope_energy
        scoped_energy_rewarded += in_scope_energy * reward
        scoped_well_to_wake_g += intensity * in_scope_energy
        scoped_tank_to_wake_g += tank_to_wake_per_g * in_scope_mass
        lines.append({
            "fuel_id": line["fuel_id"],
            "tonnes": round(line["tonnes_at_sea"] + line["tonnes_at_berth"], 4),
            "tonnes_at_sea": line["tonnes_at_sea"],
            "tonnes_at_berth": line["tonnes_at_berth"],
            "energy_mj": energy_sea + energy_berth,
            "intensity_gco2e_per_mj": intensity,
            "default_applied": used_default,
            "reward_multiplier": reward,
            "certificate_id": line["certificate_id"],
            "bunker_delivery_note": line["bunker_delivery_note"],
            "imo_co2_tonnes": (mass_sea_g + mass_berth_g) * fuel["co2_g_per_g"] / 1e6,
        })

    shore_mj = voyage["shore_power_mwh"] * 3600.0
    energy_total += shore_mj
    energy_at_berth += shore_mj
    scoped_energy += shore_mj * berth_share
    scoped_energy_rewarded += shore_mj * berth_share

    intensity = (scoped_well_to_wake_g / scoped_energy_rewarded * wind
                 if scoped_energy_rewarded > 0 else 0.0)
    target = fueleu_target(year)
    balance = ((target - intensity) * scoped_energy_rewarded
               if scoped_energy_rewarded > 0 else 0.0)

    exempt = ship["gross_tonnage"] < ETS_MINIMUM_GROSS_TONNAGE
    ets_tonnes = (0.0 if exempt
                  else scoped_tank_to_wake_g / 1e6 * ETS_PHASE_IN_PCT / 100.0)

    hours = max(voyage["hours_at_sea"], 1e-9)
    average_speed = voyage["distance_nm"] / hours
    sea_energy = energy_total - energy_at_berth
    implied_power = sea_energy * ENGINE_EFFICIENCY / (hours * 3.6)
    imo_co2_tonnes = sum(line["imo_co2_tonnes"] for line in lines)

    return {
        "lines": lines,
        "sea_scope_share": sea_share,
        "berth_scope_share": berth_share,
        "wind_reward_factor": wind,
        "energy_mj": energy_total,
        "energy_at_berth_mj": energy_at_berth,
        "berth_energy_share": energy_at_berth / energy_total if energy_total else 0.0,
        "well_to_wake_tonnes": well_to_wake_g / 1e6,
        "methane_tonnes_co2e": methane_g / 1e6,
        "methane_share": methane_g / well_to_wake_g if well_to_wake_g else 0.0,
        "in_scope_energy_mj": scoped_energy,
        "in_scope_energy_rewarded_mj": scoped_energy_rewarded,
        "in_scope_well_to_wake_tonnes": scoped_well_to_wake_g / 1e6,
        "ghg_intensity_gco2e_per_mj": intensity,
        "ghg_intensity_target": target,
        "compliance_balance_gco2e": balance,
        "ets_scope_tonnes": ets_tonnes,
        "ets_exempt": exempt,
        "imo_co2_tonnes": imo_co2_tonnes,
        "average_speed_knots": average_speed,
        "implied_propulsion_kw": implied_power,
        "default_applied": defaulted,
        "reward_applied": rewarded,
        "shore_power_used": voyage["shore_power_mwh"] > 0,
    }


def derive_voyage_flags(voyage: dict[str, Any], ship: dict[str, Any],
                        arrival: dict[str, Any], view: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if view["sea_scope_share"] == 0.0 and view["berth_scope_share"] == 0.0:
        flags.append("OUTSIDE_UNION_SCOPE")
    elif view["sea_scope_share"] < 1.0:
        flags.append("SCOPE_SPLIT_APPLIED")
    if view["default_applied"]:
        flags.append("UNCERTIFIED_BIOFUEL_DEFAULTED")
    if view["reward_applied"]:
        flags.append("RFNBO_REWARD_APPLIED")
    if view["methane_share"] > METHANE_SLIP_SHARE_LIMIT:
        flags.append("METHANE_SLIP_DOMINATES")
    if (arrival["in_union"] and arrival["shore_power_available"]
            and ship["shore_power_capable"] and voyage["hours_at_berth"] > 0
            and not view["shore_power_used"]):
        flags.append("OPS_AVAILABLE_NOT_USED")
    if view["berth_energy_share"] > BERTH_ENERGY_SHARE_LIMIT:
        flags.append("BERTH_ENERGY_SHARE_HIGH")
    if view["in_scope_energy_rewarded_mj"] > 0 \
            and view["ghg_intensity_gco2e_per_mj"] > view["ghg_intensity_target"]:
        flags.append("VOYAGE_INTENSITY_ABOVE_LIMIT")
    if any(not line["bunker_delivery_note"] for line in view["lines"]):
        flags.append("BUNKER_NOTE_MISSING")
    if view["average_speed_knots"] > ship["reference_speed_knots"] \
            + SPEED_TOLERANCE_KNOTS:
        flags.append("SPEED_IMPLAUSIBLE")
    if view["implied_propulsion_kw"] > ship["main_engine_kw"] * POWER_TOLERANCE_SHARE:
        flags.append("CONSUMPTION_IMPLAUSIBLE")
    if view["wind_reward_factor"] < 1.0:
        flags.append("WIND_REWARD_APPLIED")
    if view["ets_exempt"]:
        flags.append("ETS_EXEMPT_BY_TONNAGE")
    return sorted(set(flags))


def evaluate_ship(ship: dict[str, Any], ship_type: dict[str, Any],
                  views: list[dict[str, Any]], voyages: list[dict[str, Any]],
                  fuels: dict[str, dict[str, Any]], year: int) -> dict[str, Any]:
    distance = sum(v["distance_nm"] for v in voyages)
    imo_co2_tonnes = sum(view["imo_co2_tonnes"] for view in views)
    capacity = ship["cii_capacity"]
    attained_cii = (imo_co2_tonnes * 1e6 / (capacity * distance)
                    if capacity > 0 and distance > 0 else 0.0)
    reference = cii_reference(ship_type, capacity)
    required_cii = (1.0 - CII_REDUCTION_Z_PCT / 100.0) * reference
    rating = cii_rating(attained_cii, required_cii, ship_type)
    history = list(ship["previous_cii_ratings"]) + [rating]
    tail = history[-CII_PERSISTENT_D_YEARS:]
    corrective = rating == "E" or (len(tail) == CII_PERSISTENT_D_YEARS
                                   and all(r == "D" for r in tail))

    attained_eexi = eexi_attained(ship, fuels)
    required_eexi = eexi_required(ship_type, ship["eexi_capacity"])
    limiting = (limiting_power_for_eexi(ship, required_eexi, fuels)
                if attained_eexi > required_eexi else None)

    energy = sum(view["in_scope_energy_rewarded_mj"] for view in views)
    well_to_wake_g = sum(view["in_scope_well_to_wake_tonnes"] * 1e6 for view in views)
    intensity = well_to_wake_g / energy if energy > 0 else 0.0
    # The wind reward is a property of the ship, so it is applied once to the year's
    # intensity rather than voyage by voyage.
    intensity *= wind_reward_factor(ship["wind_propulsion_share"])
    target = fueleu_target(year)
    balance = (target - intensity) * energy if energy > 0 else 0.0
    banked = ship["banked_surplus_gco2e"]
    balance_with_banked = balance + (banked if balance < 0 else 0.0)
    banked_used = min(banked, -balance) if balance < 0 else 0.0
    consecutive = ship["consecutive_deficit_periods"] + \
        (1 if balance_with_banked < 0 else 0)
    penalty = fueleu_penalty(balance_with_banked, intensity, consecutive)
    borrowing_limit = BORROWING_LIMIT_PCT / 100.0 * target * energy

    ets_tonnes = sum(view["ets_scope_tonnes"] for view in views)
    allowances_required = math.ceil(ets_tonnes - 1e-9) if ets_tonnes > 0 else 0
    shortfall = max(0, allowances_required - ship["allowances_held"])

    calls_in_union = sum(1 for view in views if view["berth_scope_share"] > 0)
    quality = sum(1 for view, voyage in zip(views, voyages)
                  if view["average_speed_knots"] > ship["reference_speed_knots"]
                  + SPEED_TOLERANCE_KNOTS
                  or view["implied_propulsion_kw"]
                  > ship["main_engine_kw"] * POWER_TOLERANCE_SHARE
                  or any(not line["bunker_delivery_note"] for line in view["lines"]))

    return {
        "voyages": len(voyages),
        "distance_nm": distance,
        "imo_co2_tonnes": imo_co2_tonnes,
        "attained_cii": attained_cii,
        "reference_cii": reference,
        "required_cii": required_cii,
        "cii_ratio": attained_cii / required_cii if required_cii > 0 else 0.0,
        "cii_rating": rating,
        "rating_history": history,
        "corrective_plan_required": corrective,
        "attained_eexi": attained_eexi,
        "required_eexi": required_eexi,
        "eexi_compliant": attained_eexi <= required_eexi,
        "limiting_power_kw": limiting,
        "minimum_propulsion_kw": ship["minimum_propulsion_kw"],
        "limitation_available": limiting is not None
        and limiting >= ship["minimum_propulsion_kw"],
        "in_scope_energy_mj": energy,
        "ghg_intensity_gco2e_per_mj": intensity,
        "ghg_intensity_target": target,
        "compliance_balance_gco2e": balance,
        "banked_surplus_gco2e": banked,
        "banked_surplus_used_gco2e": banked_used,
        "balance_after_banking_gco2e": balance_with_banked,
        "consecutive_deficit_periods": consecutive,
        "penalty_eur": penalty,
        "borrowing_limit_gco2e": borrowing_limit,
        "ets_scope_tonnes": ets_tonnes,
        "allowances_required": allowances_required,
        "allowances_held": ship["allowances_held"],
        "allowance_shortfall": shortfall,
        "ets_cost_eur": allowances_required * EUA_PRICE_EUR,
        "union_port_calls": calls_in_union,
        "voyages_with_data_quality_issues": quality,
    }


def derive_ship_flags(ship: dict[str, Any], ship_type: dict[str, Any],
                      view: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if view["cii_rating"] == "D":
        flags.append("CII_RATING_D")
    if view["cii_rating"] == "E":
        flags.append("CII_RATING_E")
    if view["corrective_plan_required"]:
        flags.append("CII_CORRECTIVE_PLAN_REQUIRED")
    if not view["eexi_compliant"]:
        flags.append("EEXI_NOT_COMPLIANT")
        if view["limiting_power_kw"] is not None \
                and view["limiting_power_kw"] >= ship["minimum_propulsion_kw"]:
            flags.append("SHAFT_POWER_LIMIT_WOULD_COMPLY")
        else:
            flags.append("MACHINERY_CHANGE_REQUIRED")
    if view["balance_after_banking_gco2e"] < 0:
        flags.append("FUELEU_DEFICIT")
        if view["consecutive_deficit_periods"] > 1:
            flags.append("FUELEU_PENALTY_MULTIPLIER_APPLIED")
        if abs(view["balance_after_banking_gco2e"]) > view["borrowing_limit_gco2e"]:
            flags.append("BORROWING_CANNOT_COVER_DEFICIT")
    if view["banked_surplus_used_gco2e"] > 0:
        flags.append("BANKED_SURPLUS_APPLIED")
    if view["allowance_shortfall"] > 0:
        flags.append("ETS_ALLOWANCE_SHORTFALL")
    if ship["gross_tonnage"] < ETS_MINIMUM_GROSS_TONNAGE:
        flags.append("ETS_EXEMPT_BY_TONNAGE")
    if ship_type["ship_type_id"] in OPS_SHIP_TYPES \
            and not ship["shore_power_capable"] and view["union_port_calls"] > 0:
        flags.append("SHORE_POWER_NOT_FITTED")
    if view["voyages_with_data_quality_issues"] > 0:
        flags.append("MRV_DATA_QUALITY_ISSUE")
    if not ship["document_of_compliance_valid"] or ship["borrowed_last_period"]:
        flags.append("CANNOT_JOIN_A_POOL")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    type_rows = build_ship_types()
    fuel_rows = build_fuels()
    port_rows = build_ports()
    types = {t["ship_type_id"]: t for t in type_rows}
    fuels = {f["fuel_id"]: f for f in fuel_rows}
    ports = {p["port_id"]: p for p in port_rows}
    ship_rows = build_ships(rng, type_rows, fuels)
    voyage_rows = build_voyages(rng, ship_rows, types, port_rows, fuels, count, anchor)

    by_ship: dict[str, list[dict[str, Any]]] = {}
    for voyage in voyage_rows:
        by_ship.setdefault(voyage["imo_number"], []).append(voyage)

    views: dict[str, dict[str, Any]] = {}
    ships = {s["imo_number"]: s for s in ship_rows}
    for voyage in voyage_rows:
        ship = ships[voyage["imo_number"]]
        views[voyage["voyage_id"]] = evaluate_voyage(
            voyage, ship, ports[voyage["departure_port_id"]],
            ports[voyage["arrival_port_id"]], fuels, REPORTING_YEAR)

    # Allowances held are decided once the year's liability is known, because an
    # operator buys against a forecast of it and not against a round number.
    for ship in ship_rows:
        owned = by_ship.get(ship["imo_number"], [])
        liability = sum(views[v["voyage_id"]]["ets_scope_tonnes"] for v in owned)
        required = math.ceil(liability - 1e-9) if liability > 0 else 0
        if ship["synthetic_scenario"] == "ALLOWANCE_SHORTFALL":
            ship["allowances_held"] = int(required * rng.uniform(0.45, 0.88))
        else:
            ship["allowances_held"] = int(math.ceil(required * rng.uniform(1.0, 1.15)))

    for voyage in voyage_rows:
        ship = ships[voyage["imo_number"]]
        voyage["synthetic_expected_flags"] = derive_voyage_flags(
            voyage, ship, ports[voyage["arrival_port_id"]], views[voyage["voyage_id"]])
    for ship in ship_rows:
        owned = by_ship.get(ship["imo_number"], [])
        ship_view = evaluate_ship(ship, types[ship["ship_type_id"]],
                                  [views[v["voyage_id"]] for v in owned], owned,
                                  fuels, REPORTING_YEAR)
        ship["synthetic_expected_flags"] = derive_ship_flags(
            ship, types[ship["ship_type_id"]], ship_view)

    policy = {
        "name": "Northbound Maritime compliance policy",
        "standard": "IMO MEPC.336(76) and MEPC.337(76) (carbon intensity), "
                    "MEPC.353(78) (reference lines), MEPC.354(78) (rating "
                    "boundaries), MARPOL Annex VI regulation 23 (EEXI) and the EEDI "
                    "reference lines; Regulation (EU) 2023/1805 (FuelEU Maritime); "
                    "Directive 2003/87/EC as amended by Directive (EU) 2023/959 (the "
                    "Emissions Trading System extended to maritime transport).",
        "as_of_utc": iso_utc(anchor),
        "reporting_year": REPORTING_YEAR,
        "cii_reduction_z_pct": CII_REDUCTION_Z_PCT,
        "cii_persistent_d_years": CII_PERSISTENT_D_YEARS,
        "fueleu_baseline_gco2e_per_mj": FUELEU_BASELINE_GCO2E_PER_MJ,
        "fueleu_reduction_pct": FUELEU_REDUCTION_PCT,
        "fueleu_target_gco2e_per_mj": round(fueleu_target(REPORTING_YEAR), 6),
        "fueleu_penalty_eur_per_tonne_vlsfo":
            str(dec(FUELEU_PENALTY_EUR_PER_TONNE_VLSFO)),
        "vlsfo_energy_mj_per_tonne": VLSFO_ENERGY_MJ_PER_TONNE,
        "fueleu_consecutive_increment": FUELEU_CONSECUTIVE_INCREMENT,
        "borrowing_limit_pct": BORROWING_LIMIT_PCT,
        "borrowing_multiplier": BORROWING_MULTIPLIER,
        "rfnbo_reward_multiplier": RFNBO_REWARD_MULTIPLIER,
        "rfnbo_reward_until_year": RFNBO_REWARD_UNTIL_YEAR,
        "wind_reward_bands": [[share, factor] for share, factor in WIND_REWARD_BANDS],
        "ets_phase_in_pct": ETS_PHASE_IN_PCT,
        "ets_intra_union_share_pct": ETS_INTRA_UNION_SHARE_PCT,
        "ets_extra_union_share_pct": ETS_EXTRA_UNION_SHARE_PCT,
        "ets_at_berth_share_pct": ETS_AT_BERTH_SHARE_PCT,
        "ets_minimum_gross_tonnage": ETS_MINIMUM_GROSS_TONNAGE,
        "eua_price_eur": str(dec(EUA_PRICE_EUR)),
        "gwp100_ch4": GWP100_CH4,
        "gwp100_n2o": GWP100_N2O,
        "methane_slip_share_limit": METHANE_SLIP_SHARE_LIMIT,
        "berth_energy_share_limit": BERTH_ENERGY_SHARE_LIMIT,
        "speed_tolerance_knots": SPEED_TOLERANCE_KNOTS,
        "power_tolerance_share": POWER_TOLERANCE_SHARE,
        "engine_efficiency": ENGINE_EFFICIENCY,
        "shore_power_ship_types": list(OPS_SHIP_TYPES),
        "notes": "Energy is in megajoules, intensity in grams of carbon dioxide "
                 "equivalent a megajoule, carbon intensity in grams a tonne-mile. "
                 "Synthetic fleet: no real ship, operator, voyage or bunker.",
    }

    return {
        "policy": policy,
        "ship_types": type_rows,
        "fuels": fuel_rows,
        "ports": port_rows,
        "ships": ship_rows,
        "voyages": voyage_rows,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, physical plausibility."""
    types = {t["ship_type_id"]: t for t in body["ship_types"]}
    fuels = {f["fuel_id"]: f for f in body["fuels"]}
    ports = {p["port_id"]: p for p in body["ports"]}
    ships = {s["imo_number"]: s for s in body["ships"]}
    if len(types) != len(body["ship_types"]):
        raise AssertionError("duplicate ship_type_id")
    if len(ships) != len(body["ships"]):
        raise AssertionError("duplicate imo_number")
    if len(ports) != len(body["ports"]):
        raise AssertionError("duplicate port_id")
    for fuel in body["fuels"]:
        if fuel["lcv_mj_per_g"] <= 0:
            raise AssertionError(f"{fuel['fuel_id']}: a fuel with no energy in it")
        if fuel["needs_certificate"] and fuel["fallback_fuel_id"] not in fuels:
            raise AssertionError(f"{fuel['fuel_id']}: no fossil pathway to fall back to")
        if fuel["co2_g_per_g"] < 0 or fuel["ch4_g_per_g"] < 0:
            raise AssertionError(f"{fuel['fuel_id']}: a negative emission factor")
    for ship_type in body["ship_types"]:
        boundaries = [ship_type["boundary_d1"], ship_type["boundary_d2"],
                      ship_type["boundary_d3"], ship_type["boundary_d4"]]
        if boundaries != sorted(boundaries):
            raise AssertionError(f"{ship_type['ship_type_id']}: unordered boundaries")
        if not 0 < ship_type["eexi_reduction_pct"] < 100:
            raise AssertionError(f"{ship_type['ship_type_id']}: an impossible reduction")
    for ship in body["ships"]:
        imo = ship["imo_number"]
        if ship["ship_type_id"] not in types:
            raise AssertionError(f"{imo}: unknown ship type")
        if ship["main_fuel_id"] not in fuels or ship["auxiliary_fuel_id"] not in fuels:
            raise AssertionError(f"{imo}: unknown fuel")
        if ship["gross_tonnage"] <= 0 or ship["deadweight_tonnes"] <= 0:
            raise AssertionError(f"{imo}: a ship with no size")
        if ship["main_engine_kw"] <= 0:
            raise AssertionError(f"{imo}: a ship with no engine")
        if not 5.0 <= ship["reference_speed_knots"] <= 30.0:
            raise AssertionError(f"{imo}: an implausible reference speed")
        if len(ship["previous_cii_ratings"]) != 3:
            raise AssertionError(f"{imo}: the wrong number of prior ratings")
        if any(r not in ("A", "B", "C", "D", "E")
               for r in ship["previous_cii_ratings"]):
            raise AssertionError(f"{imo}: an impossible prior rating")
        if ship["banked_surplus_gco2e"] < 0:
            raise AssertionError(f"{imo}: a negative banked surplus")
        if ship["allowances_held"] < 0:
            raise AssertionError(f"{imo}: negative allowances")
    seen = set()
    sailed: dict[str, int] = {}
    for voyage in body["voyages"]:
        vid = voyage["voyage_id"]
        if vid in seen:
            raise AssertionError(f"duplicate voyage_id {vid}")
        seen.add(vid)
        if voyage["imo_number"] not in ships:
            raise AssertionError(f"{vid}: unknown ship")
        sailed[voyage["imo_number"]] = sailed.get(voyage["imo_number"], 0) + 1
        if voyage["departure_port_id"] not in ports:
            raise AssertionError(f"{vid}: unknown port of departure")
        if voyage["arrival_port_id"] not in ports:
            raise AssertionError(f"{vid}: unknown port of arrival")
        if voyage["departure_port_id"] == voyage["arrival_port_id"]:
            raise AssertionError(f"{vid}: a voyage to the port it left")
        if voyage["distance_nm"] <= 0:
            raise AssertionError(f"{vid}: a voyage of no distance")
        if voyage["hours_at_sea"] <= 0 or voyage["hours_at_berth"] < 0:
            raise AssertionError(f"{vid}: a voyage of no duration")
        if voyage["shore_power_mwh"] < 0:
            raise AssertionError(f"{vid}: negative shore power")
        if not voyage["fuel_lines"]:
            raise AssertionError(f"{vid}: a voyage on no fuel")
        for line in voyage["fuel_lines"]:
            if line["fuel_id"] not in fuels:
                raise AssertionError(f"{vid}: unknown fuel")
            if line["tonnes_at_sea"] < 0 or line["tonnes_at_berth"] < 0:
                raise AssertionError(f"{vid}: a negative bunker figure")
            if line["certificate_id"] is not None \
                    and not fuels[line["fuel_id"]]["needs_certificate"]:
                raise AssertionError(f"{vid}: a proof of sustainability for a fossil "
                                     "fuel")
        if sum(line["tonnes_at_sea"] + line["tonnes_at_berth"]
               for line in voyage["fuel_lines"]) <= 0:
            raise AssertionError(f"{vid}: a voyage that burnt nothing")
    for imo in ships:
        if sailed.get(imo, 0) == 0:
            raise AssertionError(f"{imo}: a ship with no voyages in the year")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "fleet_compliance", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["voyages"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Fuel masses are in tonnes, energy in megajoules, "
                                  "intensity in grams of carbon dioxide equivalent a "
                                  "megajoule. Synthetic fleet: no real ship, operator, "
                                  "voyage or bunker delivery."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    voyages = payload["voyages"]
    ships = payload["ships"]
    voyage_scenarios: dict[str, int] = {}
    voyage_flags: dict[str, int] = {}
    ship_flags: dict[str, int] = {}
    for voyage in voyages:
        voyage_scenarios[voyage["synthetic_scenario"]] = \
            voyage_scenarios.get(voyage["synthetic_scenario"], 0) + 1
        for flag in voyage["synthetic_expected_flags"]:
            voyage_flags[flag] = voyage_flags.get(flag, 0) + 1
    for ship in ships:
        for flag in ship["synthetic_expected_flags"]:
            ship_flags[flag] = ship_flags.get(flag, 0) + 1
    tonnes = sum(line["tonnes_at_sea"] + line["tonnes_at_berth"]
                 for v in voyages for line in v["fuel_lines"])
    distance = sum(v["distance_nm"] for v in voyages)
    return [
        f"  voyage scenarios: {dict(sorted(voyage_scenarios.items()))}",
        f"  voyage flags: {dict(sorted(voyage_flags.items()))}",
        f"  ship flags: {dict(sorted(ship_flags.items()))}",
        f"  {len(voyages):,} voyages by {len(ships)} ships; {distance:,.0f} nautical "
        f"miles; {tonnes:,.0f} tonnes of fuel",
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
