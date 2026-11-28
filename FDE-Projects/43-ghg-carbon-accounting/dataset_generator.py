#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``emissions_activity.json`` for the Corporate GHG Accounting &
Target Tracking service.

Sections
--------
* ``organization``: reporting entity, reporting period, consolidation
  approach (operational control), revenue and production denominators, and
  the business-as-usual growth rate used for projections.
* ``sites``: 12 operating sites in 8 countries with equity share, operational
  and financial control, joint-venture flags and structural changes
  (one acquisition, one divestment inside the reporting year).
* ``unit_conversions``: canonical unit per dimension plus the multiplier for
  every accepted activity unit (energy, volume, mass, freight, passenger,
  spend). Conversion is a single exact multiplication.
* ``gwp_sets``: IPCC AR6 and AR5 100-year global warming potentials used to
  convert CO2, CH4, N2O, HFCs, PFCs and SF6 to CO2 equivalent.
* ``emission_factors``: factor library with source, publication year,
  denominator unit, per-gas factors, uncertainty band and supersession links
  (six deliberately outdated factors are kept to seed stale-factor cases).
* ``scope3_categories``: all 15 Scope 3 Standard categories with the
  relevance decision and the exclusion justification for the irrelevant ones.
* ``market_instruments``: power purchase agreements, unbundled RECs/GOs/
  I-RECs and a green tariff, each with vintage year, market, volume and
  residual factor, plus deliberately bad vintage/market/volume instruments.
* ``supplier_specific_factors``: utility-disclosed rates for the market-based
  Scope 2 hierarchy.
* ``base_year``: base-year inventory (compiled under AR5) by scope with the
  recalculation policy and the 5 % significance threshold.
* ``targets``: science-based near-term absolute targets for Scope 1+2 and
  Scope 3, an intensity target and a net-zero target, each with its annual
  linear reduction rate.
* ``abatement_option_catalogue``: illustrative decarbonisation levers for the
  target-evaluation endpoint.
* ``activities``: the 500 activity records (the record set) across Scope 1,
  Scope 2 and the relevant Scope 3 categories, each with activity data,
  factor reference, pedigree-matrix data quality, uncertainty and the
  base-year comparable.

Seeded scenarios (``synthetic_scenario``): CLEAN, MISSING_ACTIVITY_DATA,
STALE_FACTOR, UNIT_MISMATCH, DOUBLE_COUNT_RISK, ESTIMATED_SPEND_BASED,
REC_VINTAGE_MISMATCH, BOUNDARY_AMBIGUOUS, OUTLIER_INTENSITY,
ACQUISITION_RECALC_NEEDED (ground truth for tests). Every record also carries
``synthetic_expected_issues``, the exact set of issue codes the engine should
raise for it.

Every emission factor here is illustrative and must be replaced with the
published factor set for the reporting year before the numbers are used.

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
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from collections.abc import Sequence

DATASET_FILENAME = "emissions_activity.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 43_2026
SCHEMA_VERSION = "1.0.0"

TQ = "0.000001"          # tonnes CO2e are carried to the gram
AQ = "0.001"             # activity amounts to three decimals
OUTLIER_MIN_GROUP = 8
OUTLIER_Z = 4.0
STALE_FACTOR_YEARS = 3

# --------------------------------------------------------------------------- #
# Units                                                                        #
# --------------------------------------------------------------------------- #
DIMENSIONS: dict[str, dict[str, str]] = {
    "ENERGY": {"kWh": "1", "MWh": "1000", "GJ": "277.777778", "therm": "29.307110", "MMBtu": "293.071070"},
    "VOLUME": {"L": "1", "m3": "1000", "gal_us": "3.785412"},
    "MASS": {"kg": "1", "tonne": "1000", "g": "0.001", "lb": "0.453592"},
    "FREIGHT": {"tkm": "1", "tonne_mi": "1.609344", "kg_km": "0.001"},
    "PASSENGER": {"pkm": "1", "passenger_mi": "1.609344"},
    "SPEND": {"USD": "1", "EUR": "1.080000", "GBP": "1.270000", "INR": "0.012000", "BRL": "0.185000",
              "CNY": "0.138000", "MXN": "0.055000", "JPY": "0.006700"},
}
CANONICAL = {"ENERGY": "kWh", "VOLUME": "L", "MASS": "kg", "FREIGHT": "tkm", "PASSENGER": "pkm", "SPEND": "USD"}
CURRENCY = {"US": "USD", "DE": "EUR", "GB": "GBP", "IN": "INR", "BR": "BRL", "CN": "CNY", "MX": "MXN", "FR": "EUR"}

# --------------------------------------------------------------------------- #
# Global warming potentials                                                    #
# --------------------------------------------------------------------------- #
GWP_AR6 = {"CO2": "1", "CO2_BIOGENIC": "0", "CO2E": "1", "CH4_FOSSIL": "29.8", "CH4_BIOGENIC": "27.0",
           "N2O": "273", "HFC-134a": "1526", "HFC-32": "771", "HFC-125": "3740", "HFC-143a": "5810",
           "R-410A": "2255.5", "R-404A": "4727.8", "SF6": "24300", "CF4": "7380"}
GWP_AR5 = {"CO2": "1", "CO2_BIOGENIC": "0", "CO2E": "1", "CH4_FOSSIL": "30", "CH4_BIOGENIC": "28",
           "N2O": "265", "HFC-134a": "1300", "HFC-32": "677", "HFC-125": "3170", "HFC-143a": "4800",
           "R-410A": "1923.5", "R-404A": "3942.8", "SF6": "23500", "CF4": "6630"}

# --------------------------------------------------------------------------- #
# Sites                                                                        #
# --------------------------------------------------------------------------- #
# id, name, country, grid region, type, equity %, operational control, financial control,
# joint venture, annual throughput (tonnes), floor area (m2), structural change
SITES = [
    ("SITE-01", "Harbour Works", "US", "US-RFC", "MANUFACTURING", 100, True, True, False, 48000, 64000, None),
    ("SITE-02", "Lakeside Mill", "US", "US-WECC", "MANUFACTURING", 100, True, True, False, 36000, 51000, None),
    ("SITE-03", "Rhein Assembly", "DE", "DE", "ASSEMBLY", 100, True, True, False, 22000, 38000, None),
    ("SITE-04", "Thames Assembly", "GB", "GB", "ASSEMBLY", 100, True, True, False, 18000, 29000, None),
    ("SITE-05", "Pune Works", "IN", "IN", "MANUFACTURING", 100, True, True, False, 41000, 57000, None),
    ("SITE-06", "Santos Plant", "BR", "BR", "MANUFACTURING", 60, True, True, True, 27000, 35000, None),
    ("SITE-07", "Suzhou Components", "CN", "CN", "ASSEMBLY", 49, False, False, True, 31000, 40000, None),
    ("SITE-08", "Monterrey Distribution", "MX", "MX", "DISTRIBUTION_CENTRE", 100, True, True, False, 52000, 44000, None),
    ("SITE-09", "Lyon Distribution", "FR", "FR", "DISTRIBUTION_CENTRE", 100, True, True, False, 38000, 33000, None),
    ("SITE-10", "Chicago Head Office", "US", "US-RFC", "OFFICE", 100, True, True, False, 2500, 12000, None),
    ("SITE-11", "Dresden Works", "DE", "DE", "MANUFACTURING", 100, True, True, False, 19000, 26000, "ACQUISITION"),
    ("SITE-12", "Bristol Service Centre", "GB", "GB", "OFFICE", 100, True, True, False, 3000, 9000, "DIVESTMENT"),
]
SITE_LINES = {"SITE-01": 13, "SITE-02": 12, "SITE-03": 12, "SITE-04": 11, "SITE-05": 12, "SITE-06": 11,
              "SITE-07": 9, "SITE-08": 10, "SITE-09": 10, "SITE-10": 9, "SITE-11": 8, "SITE-12": 8}
QUARTER_INDEX = ["1.060000", "0.980000", "0.940000", "1.020000"]

# --------------------------------------------------------------------------- #
# Grids: region, country, grid kgCO2/kWh, residual multiplier,                 #
#        district heat kgCO2/kWh, cooling multiplier, T&D loss rate            #
# --------------------------------------------------------------------------- #
GRIDS = [
    ("US-RFC", "US", "0.389000", "1.18", "0.232000", "0.32", "0.049"),
    ("US-WECC", "US", "0.278000", "1.22", "0.221000", "0.30", "0.049"),
    ("DE", "DE", "0.381000", "1.24", "0.198000", "0.31", "0.041"),
    ("GB", "GB", "0.207000", "1.49", "0.171000", "0.29", "0.077"),
    ("IN", "IN", "0.713000", "1.04", "0.264000", "0.33", "0.187"),
    ("BR", "BR", "0.098000", "1.33", "0.152000", "0.28", "0.148"),
    ("CN", "CN", "0.581000", "1.06", "0.247000", "0.32", "0.059"),
    ("FR", "FR", "0.056000", "1.62", "0.142000", "0.27", "0.064"),
    ("MX", "MX", "0.423000", "1.12", "0.238000", "0.31", "0.126"),
]

DESNZ = "UK DESNZ/BEIS GHG conversion factors (illustrative placeholder)"
EPA = "US EPA GHG Emission Factors Hub (illustrative placeholder)"
IEA = "IEA national electricity emission factors (illustrative placeholder)"
ECO = "Process-LCA cradle-to-gate database (illustrative placeholder)"
EEIO = "Environmentally extended input-output model (illustrative placeholder)"
UTIL = "Utility / supplier disclosure (illustrative placeholder)"


def trace_gases(co2: str) -> dict[str, str]:
    """Combustion trace gases scaled off the CO2 content of a grid or thermal factor."""
    base = Decimal(co2)
    return {"CO2": co2,
            "CH4_FOSSIL": str(dec(base * Decimal("0.00009"), "0.000000001")),
            "N2O": str(dec(base * Decimal("0.000012"), "0.000000001"))}


def build_factors(reporting_year: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(fid: str, name: str, dimension: str, gases: dict[str, str], source: str, year: int,
            unc: float, region: str | None = None, superseded_by: str | None = None,
            note: str | None = None) -> None:
        rows.append({"factor_id": fid, "name": name, "dimension": dimension,
                     "denominator_unit": CANONICAL[dimension], "gas_factors": gases, "source": source,
                     "publication_year": year, "region": region, "uncertainty_pct": unc,
                     "superseded_by": superseded_by, "note": note})

    cur = reporting_year
    # --- Scope 1 stationary combustion -------------------------------------
    add("EF-STAT-NATGAS", "Natural gas (net CV)", "ENERGY",
        {"CO2": "0.182540", "CH4_FOSSIL": "0.000350", "N2O": "0.000010"}, DESNZ, cur, 2.0)
    add("EF-STAT-DIESEL", "Gas oil / diesel - stationary", "VOLUME",
        {"CO2": "2.512330", "CH4_FOSSIL": "0.000100", "N2O": "0.000130"}, DESNZ, cur, 2.5)
    add("EF-STAT-LPG", "LPG - stationary", "VOLUME",
        {"CO2": "1.557130", "CH4_FOSSIL": "0.000090", "N2O": "0.000010"}, DESNZ, cur, 2.5)
    add("EF-STAT-COAL", "Industrial coal", "MASS",
        {"CO2": "2.332970", "CH4_FOSSIL": "0.000270", "N2O": "0.000040"}, EPA, cur, 4.0)
    add("EF-STAT-BIOMASS", "Wood chip (biogenic CO2 reported outside the scopes)", "MASS",
        {"CO2_BIOGENIC": "1.560000", "CH4_FOSSIL": "0.006310", "N2O": "0.000560"}, DESNZ, cur, 8.0,
        note="Biogenic CO2 is reported separately from the scopes per the Corporate Standard.")
    add("EF-STAT-NATGAS-2017", "Natural gas (net CV) - superseded", "ENERGY",
        {"CO2": "0.184160", "CH4_FOSSIL": "0.000290", "N2O": "0.000010"}, DESNZ, cur - 8, 2.0,
        superseded_by="EF-STAT-NATGAS")
    # --- Scope 1 mobile combustion -----------------------------------------
    add("EF-MOB-DIESEL-HGV", "Diesel - heavy goods vehicle", "VOLUME",
        {"CO2": "2.512330", "CH4_FOSSIL": "0.000060", "N2O": "0.000650"}, DESNZ, cur, 3.0)
    add("EF-MOB-PETROL-VAN", "Petrol - light commercial vehicle", "VOLUME",
        {"CO2": "2.195870", "CH4_FOSSIL": "0.002300", "N2O": "0.000290"}, DESNZ, cur, 3.0)
    # --- Scope 1 process ----------------------------------------------------
    add("EF-PROC-CALCINATION", "Carbonate calcination - process CO2", "MASS",
        {"CO2": "0.525000"}, "IPCC 2006 Guidelines Tier 1 (illustrative placeholder)", cur, 6.0)
    add("EF-PROC-ANODE", "Anode consumption - smelting", "MASS",
        {"CO2": "1.550000", "CF4": "0.000035"}, "IPCC 2006 Guidelines Tier 2 (illustrative placeholder)", cur, 9.0)
    # --- Scope 1 fugitive refrigerants (identity factors; the GWP does the work)
    for gas in ("HFC-134a", "HFC-32", "R-410A", "R-404A", "SF6"):
        add(f"EF-FUG-{gas.upper()}", f"Fugitive release of {gas}", "MASS", {gas: "1"},
            "GHG Protocol refrigeration and air-conditioning tool (illustrative placeholder)", cur, 20.0,
            note="Leaked mass = charge x leak rate (screening method).")
    # --- Scope 2 ------------------------------------------------------------
    for region, country, co2, resid_mult, heat, cool_mult, loss in GRIDS:
        add(f"EF-GRID-{region}", f"{region} grid average (location-based)", "ENERGY", trace_gases(co2),
            IEA, cur, 5.0, region=region)
        add(f"EF-RESID-{region}", f"{region} residual mix (market-based)", "ENERGY",
            trace_gases(str(dec(Decimal(co2) * Decimal(resid_mult), "0.000001"))),
            "National residual mix publication (illustrative placeholder)", cur, 8.0, region=region)
        add(f"EF-HEAT-{region}", f"{region} district heat", "ENERGY", trace_gases(heat), IEA, cur, 7.0, region=region)
        add(f"EF-STEAM-{region}", f"{region} purchased steam", "ENERGY",
            trace_gases(str(dec(Decimal(heat) * Decimal("1.18"), "0.000001"))), IEA, cur, 7.0, region=region)
        add(f"EF-COOL-{region}", f"{region} purchased cooling", "ENERGY",
            trace_gases(str(dec(Decimal(co2) * Decimal(cool_mult), "0.000001"))), IEA, cur, 9.0, region=region)
        add(f"EF-S3C3-TD-{region}", f"{region} transmission and distribution losses", "ENERGY",
            trace_gases(str(dec(Decimal(co2) * Decimal(loss), "0.000001"))), IEA, cur, 10.0, region=region)
    add("EF-GRID-GB-2016", "GB grid average (location-based) - superseded", "ENERGY",
        trace_gases("0.412000"), IEA, cur - 9, 5.0, region="GB", superseded_by="EF-GRID-GB")
    # --- Scope 3 ------------------------------------------------------------
    add("EF-S3C1-MAT-STEEL", "Primary steel, cradle to gate", "MASS", {"CO2E": "2.350000"}, ECO, cur - 1, 25.0)
    add("EF-S3C1-MAT-ALUMINIUM", "Primary aluminium, cradle to gate", "MASS", {"CO2E": "11.460000"}, ECO, cur - 1, 28.0)
    add("EF-S3C1-SUP-ALUMINIUM", "Aluminium billet - supplier product carbon footprint", "MASS",
        {"CO2E": "9.820000"}, "Supplier product carbon footprint, third-party verified (illustrative "
        "placeholder)", cur, 8.0, note="Supplier-specific primary data, the preferred Scope 3 data type.")
    add("EF-S3C1-MAT-POLYPROPYLENE", "Polypropylene granulate", "MASS", {"CO2E": "1.950000"}, ECO, cur - 1, 24.0)
    add("EF-S3C1-MAT-PAPERBOARD", "Paperboard packaging", "MASS", {"CO2E": "0.940000"}, ECO, cur - 1, 26.0)
    add("EF-S3C1-SPEND-METALS", "Basic metals - spend based", "SPEND", {"CO2E": "0.860000"}, EEIO, cur - 2, 60.0)
    add("EF-S3C1-SPEND-SERVICES", "Professional services - spend based", "SPEND", {"CO2E": "0.120000"}, EEIO, cur - 2, 65.0)
    add("EF-S3C1-SPEND-METALS-2017", "Basic metals - spend based - superseded", "SPEND",
        {"CO2E": "0.940000"}, EEIO, cur - 8, 60.0, superseded_by="EF-S3C1-SPEND-METALS")
    add("EF-S3C2-SPEND-MACHINERY", "Machinery and equipment - spend based", "SPEND", {"CO2E": "0.390000"}, EEIO, cur - 2, 60.0)
    add("EF-S3C2-SPEND-CONSTRUCTION", "Construction works - spend based", "SPEND", {"CO2E": "0.330000"}, EEIO, cur - 2, 60.0)
    add("EF-S3C3-WTT-NATGAS", "Well-to-tank, natural gas (combustion excluded)", "ENERGY",
        {"CO2E": "0.034140"}, DESNZ, cur, 12.0,
        note="Upstream only; the combustion emissions belong to Scope 1.")
    add("EF-S3C3-WTT-DIESEL", "Well-to-tank, diesel (combustion excluded)", "VOLUME",
        {"CO2E": "0.626950"}, DESNZ, cur, 12.0,
        note="Upstream only; the combustion emissions belong to Scope 1.")
    add("EF-S3C4-ROAD-HGV", "Road freight, articulated HGV", "FREIGHT", {"CO2E": "0.106930"}, DESNZ, cur, 18.0)
    add("EF-S3C4-SEA-CONTAINER", "Container ship freight", "FREIGHT", {"CO2E": "0.016140"}, DESNZ, cur, 20.0)
    add("EF-S3C4-RAIL", "Rail freight", "FREIGHT", {"CO2E": "0.025560"}, DESNZ, cur, 18.0)
    add("EF-S3C5-LANDFILL", "Commercial waste to landfill", "MASS", {"CO2E": "0.458720"}, DESNZ, cur, 30.0)
    add("EF-S3C5-RECYCLING", "Commercial waste to closed-loop recycling", "MASS", {"CO2E": "0.021080"}, DESNZ, cur, 30.0)
    add("EF-S3C5-LANDFILL-2016", "Commercial waste to landfill - superseded", "MASS",
        {"CO2E": "0.587120"}, DESNZ, cur - 9, 30.0, superseded_by="EF-S3C5-LANDFILL")
    for band, cabin, value in (("DOMESTIC", "ECONOMY", "0.245870"), ("SHORT_HAUL", "ECONOMY", "0.151020"),
                               ("SHORT_HAUL", "BUSINESS", "0.226520"), ("LONG_HAUL", "ECONOMY", "0.147870"),
                               ("LONG_HAUL", "PREMIUM_ECONOMY", "0.236590"), ("LONG_HAUL", "BUSINESS", "0.428830"),
                               ("LONG_HAUL", "FIRST", "0.591460")):
        add(f"EF-S3C6-AIR-{band}-{cabin}", f"Air travel, {band.lower().replace('_', ' ')}, {cabin.lower()}",
            "PASSENGER", {"CO2E": value}, DESNZ, cur, 22.0,
            note="Distance-band factor without a radiative-forcing uplift.")
    add("EF-S3C6-AIR-LONG_HAUL-ECONOMY-2016", "Air travel, long haul, economy - superseded", "PASSENGER",
        {"CO2E": "0.182770"}, DESNZ, cur - 9, 22.0, superseded_by="EF-S3C6-AIR-LONG_HAUL-ECONOMY")
    add("EF-S3C7-COMMUTE-CAR", "Employee commuting, average car", "PASSENGER", {"CO2E": "0.168430"}, DESNZ, cur, 35.0)
    add("EF-S3C7-COMMUTE-RAIL", "Employee commuting, national rail", "PASSENGER", {"CO2E": "0.035490"}, DESNZ, cur, 30.0)
    add("EF-S3C9-ROAD-HGV", "Downstream road freight, articulated HGV", "FREIGHT", {"CO2E": "0.106930"}, DESNZ, cur, 18.0)
    add("EF-S3C11-USE-GRID-AVG", "Use phase electricity, global grid average", "ENERGY",
        {"CO2E": "0.420000"}, IEA, cur, 25.0)
    add("EF-S3C12-EOL-LANDFILL", "End-of-life treatment, landfill", "MASS", {"CO2E": "0.458720"}, DESNZ, cur, 30.0)
    return rows


# --------------------------------------------------------------------------- #
# Market instruments (Scope 2 Guidance contractual instruments)                #
# --------------------------------------------------------------------------- #
# id, type, market, vintage offset, volume MWh, residual kgCO2e/kWh, name
INSTRUMENTS = [
    ("INST-PPA-01", "BUNDLED_PPA", "US", 0, 42000, "0.000000", "Prairie Wind bundled PPA"),
    ("INST-PPA-02", "BUNDLED_PPA", "DE", 0, 16000, "0.000000", "Nordsee Wind bundled PPA"),
    ("INST-REC-01", "UNBUNDLED_REC", "US", 0, 30000, "0.000000", "North American REC block"),
    ("INST-REC-02", "UNBUNDLED_GO", "FR", 0, 9000, "0.000000", "French guarantee-of-origin block"),
    ("INST-REC-03", "UNBUNDLED_IREC", "IN", 0, 14000, "0.000000", "India I-REC block"),
    ("INST-GT-01", "GREEN_TARIFF", "GB", 0, 12000, "0.012000", "UK supplier green tariff"),
    ("INST-REC-STALE", "UNBUNDLED_REC", "US", -2, 20000, "0.000000", "Carried-over prior-vintage REC block"),
    ("INST-REC-FOREIGN", "UNBUNDLED_GO", "NO", 0, 20000, "0.000000", "Nordic guarantee-of-origin block"),
    ("INST-REC-SHORT", "UNBUNDLED_REC", "MX", 0, 0, "0.000000", "Mexican REC block (short volume)"),
]
SUPPLIER_FACTORS = [
    ("EF-SUPPLIER-FR-HYDRO", "FR", "0.011000", "Lyon utility disclosed rate"),
    ("EF-SUPPLIER-CN-COAL", "CN", "0.520000", "Suzhou utility disclosed rate"),
]

SCOPE3_CATEGORIES = [
    (1, "CAT_1_PURCHASED_GOODS_AND_SERVICES", True, None),
    (2, "CAT_2_CAPITAL_GOODS", True, None),
    (3, "CAT_3_FUEL_AND_ENERGY_RELATED_ACTIVITIES", True, None),
    (4, "CAT_4_UPSTREAM_TRANSPORT_AND_DISTRIBUTION", True, None),
    (5, "CAT_5_WASTE_GENERATED_IN_OPERATIONS", True, None),
    (6, "CAT_6_BUSINESS_TRAVEL", True, None),
    (7, "CAT_7_EMPLOYEE_COMMUTING", True, None),
    (8, "CAT_8_UPSTREAM_LEASED_ASSETS", False, "All leased assets are inside the operational-control boundary and are reported in Scope 1 and 2."),
    (9, "CAT_9_DOWNSTREAM_TRANSPORT_AND_DISTRIBUTION", True, None),
    (10, "CAT_10_PROCESSING_OF_SOLD_PRODUCTS", False, "Sold products are finished goods; no further processing by downstream customers."),
    (11, "CAT_11_USE_OF_SOLD_PRODUCTS", True, None),
    (12, "CAT_12_END_OF_LIFE_TREATMENT_OF_SOLD_PRODUCTS", True, None),
    (13, "CAT_13_DOWNSTREAM_LEASED_ASSETS", False, "The entity leases no assets to third parties."),
    (14, "CAT_14_FRANCHISES", False, "The entity operates no franchises."),
    (15, "CAT_15_INVESTMENTS", False, "Minority holdings are below the 1 % financial-materiality screen."),
]

# --------------------------------------------------------------------------- #
# Line templates per site type                                                 #
# --------------------------------------------------------------------------- #
T_MANUFACTURING = [
    dict(scope=1, category="STATIONARY_COMBUSTION", factor="EF-STAT-NATGAS", unit="kWh", per_t="180",
         desc="Natural gas - process heat", method="FUEL_BASED", basis="METERED", unc=2.0, dq=(1, 1, 2, 1, 2),
         fuel="NATURAL_GAS"),
    dict(scope=1, category="STATIONARY_COMBUSTION", factor="EF-STAT-BIOMASS", unit="tonne", per_t="0.9",
         desc="Wood chip - biomass boiler", method="FUEL_BASED", basis="METERED", unc=8.0,
         dq=(1, 2, 2, 1, 2), fuel="WOOD_CHIP"),
    dict(scope=2, category="PURCHASED_ELECTRICITY", factor="EF-GRID-{region}", unit="MWh", per_t="0.12",
         desc="Purchased electricity", method="METERED_ENERGY", basis="METERED", unc=1.5, dq=(1, 1, 1, 1, 1),
         carrier="ELECTRICITY"),
    dict(scope=1, category="MOBILE_COMBUSTION", factor="EF-MOB-DIESEL-HGV", unit="L", per_t="1.1",
         desc="Owned heavy goods vehicles - diesel", method="FUEL_BASED", basis="INVOICED", unc=3.0,
         dq=(1, 2, 2, 1, 2), fuel="DIESEL", vehicle_class="HGV_ARTICULATED"),
    dict(scope=1, category="FUGITIVE_EMISSIONS", factor="EF-FUG-R-410A", unit="kg", per_t="0.012",
         desc="Refrigerant top-up - process chillers", method="SCREENING_CHARGE_LEAK", basis="ESTIMATED",
         unc=20.0, dq=(2, 2, 3, 2, 3), gas="R-410A"),
    dict(scope=3, cat_no=1, category="CAT_1_PURCHASED_GOODS_AND_SERVICES", factor="EF-S3C1-MAT-STEEL",
         unit="tonne", per_t="0.6", desc="Purchased steel", method="AVERAGE_DATA", basis="INVOICED", unc=12.0,
         dq=(2, 2, 2, 2, 3), material="STEEL"),
    dict(scope=3, cat_no=4, category="CAT_4_UPSTREAM_TRANSPORT_AND_DISTRIBUTION", factor="EF-S3C4-ROAD-HGV",
         unit="tkm", per_t="420", desc="Inbound road freight", method="DISTANCE_BASED", basis="CALCULATED",
         unc=10.0, dq=(2, 2, 2, 2, 3), mode="ROAD_HGV"),
    dict(scope=1, category="PROCESS_EMISSIONS", factor="EF-PROC-CALCINATION", unit="tonne", per_t="0.25",
         desc="Carbonate calcination", method="MATERIAL_BALANCE", basis="CALCULATED", unc=5.0, dq=(1, 1, 2, 1, 2),
         material="CARBONATE_FEED"),
    dict(scope=3, cat_no=5, category="CAT_5_WASTE_GENERATED_IN_OPERATIONS", factor="EF-S3C5-LANDFILL",
         unit="tonne", per_t="0.02", desc="Operational waste to landfill", method="WASTE_TYPE_SPECIFIC",
         basis="INVOICED", unc=15.0, dq=(2, 2, 3, 2, 3), waste_route="LANDFILL"),
    dict(scope=2, category="PURCHASED_STEAM", factor="EF-STEAM-{region}", unit="MWh", per_t="0.05",
         desc="Purchased steam", method="METERED_ENERGY", basis="METERED", unc=3.0, dq=(1, 2, 2, 1, 2),
         carrier="STEAM"),
    dict(scope=3, cat_no=3, category="CAT_3_FUEL_AND_ENERGY_RELATED_ACTIVITIES", factor="EF-S3C3-WTT-NATGAS",
         unit="kWh", per_t="180", desc="Well-to-tank, natural gas", method="AVERAGE_DATA", basis="CALCULATED",
         unc=8.0, dq=(1, 2, 2, 1, 2), fera_fuel="NATURAL_GAS", fera_link="STATIONARY_COMBUSTION"),
    dict(scope=3, cat_no=9, category="CAT_9_DOWNSTREAM_TRANSPORT_AND_DISTRIBUTION", factor="EF-S3C9-ROAD-HGV",
         unit="tkm", per_t="310", desc="Outbound road freight", method="DISTANCE_BASED", basis="CALCULATED",
         unc=12.0, dq=(2, 3, 2, 2, 3), mode="ROAD_HGV"),
    dict(scope=3, cat_no=12, category="CAT_12_END_OF_LIFE_TREATMENT_OF_SOLD_PRODUCTS",
         factor="EF-S3C12-EOL-LANDFILL", unit="tonne", per_t="0.35", desc="End-of-life treatment of sold products",
         method="AVERAGE_DATA", basis="ESTIMATED", unc=20.0, dq=(3, 3, 3, 2, 3), waste_route="LANDFILL"),
    dict(scope=3, cat_no=6, category="CAT_6_BUSINESS_TRAVEL", factor="EF-S3C6-AIR-LONG_HAUL-ECONOMY",
         unit="pkm", per_t="12", desc="Air travel - long haul economy", method="DISTANCE_BASED", basis="INVOICED",
         unc=8.0, dq=(1, 2, 2, 2, 2), haul_band="LONG_HAUL", cabin_class="ECONOMY"),
]
T_ASSEMBLY = [
    dict(scope=2, category="PURCHASED_ELECTRICITY", factor="EF-GRID-{region}", unit="MWh", per_t="0.09",
         desc="Purchased electricity", method="METERED_ENERGY", basis="METERED", unc=1.5, dq=(1, 1, 1, 1, 1),
         carrier="ELECTRICITY"),
    dict(scope=1, category="STATIONARY_COMBUSTION", factor="EF-STAT-NATGAS", unit="kWh", per_t="65",
         desc="Natural gas - space and paint-shop heat", method="FUEL_BASED", basis="METERED", unc=2.0,
         dq=(1, 1, 2, 1, 2), fuel="NATURAL_GAS"),
    dict(scope=1, category="MOBILE_COMBUSTION", factor="EF-MOB-PETROL-VAN", unit="L", per_t="0.35",
         desc="Owned light commercial vehicles - petrol", method="FUEL_BASED", basis="INVOICED", unc=3.0,
         dq=(1, 2, 2, 1, 2), fuel="PETROL", vehicle_class="LIGHT_COMMERCIAL"),
    dict(scope=1, category="FUGITIVE_EMISSIONS", factor="EF-FUG-HFC-134A", unit="kg", per_t="0.009",
         desc="Refrigerant top-up - air conditioning", method="SCREENING_CHARGE_LEAK", basis="ESTIMATED",
         unc=20.0, dq=(2, 2, 3, 2, 3), gas="HFC-134a"),
    dict(scope=3, cat_no=1, category="CAT_1_PURCHASED_GOODS_AND_SERVICES", factor="EF-S3C1-MAT-ALUMINIUM",
         unit="tonne", per_t="0.11", desc="Purchased aluminium", method="AVERAGE_DATA", basis="INVOICED",
         unc=12.0, dq=(2, 2, 2, 2, 3), material="ALUMINIUM"),
    dict(scope=3, cat_no=1, category="CAT_1_PURCHASED_GOODS_AND_SERVICES", factor="EF-S3C1-MAT-POLYPROPYLENE",
         unit="tonne", per_t="0.18", desc="Purchased polymer granulate", method="AVERAGE_DATA", basis="INVOICED",
         unc=12.0, dq=(2, 2, 2, 2, 3), material="POLYPROPYLENE"),
    dict(scope=3, cat_no=4, category="CAT_4_UPSTREAM_TRANSPORT_AND_DISTRIBUTION", factor="EF-S3C4-SEA-CONTAINER",
         unit="tkm", per_t="3100", desc="Inbound container sea freight", method="DISTANCE_BASED",
         basis="CALCULATED", unc=14.0, dq=(2, 3, 2, 2, 3), mode="SEA_CONTAINER"),
    dict(scope=3, cat_no=5, category="CAT_5_WASTE_GENERATED_IN_OPERATIONS", factor="EF-S3C5-RECYCLING",
         unit="tonne", per_t="0.03", desc="Operational waste to recycling", method="WASTE_TYPE_SPECIFIC",
         basis="INVOICED", unc=15.0, dq=(2, 2, 3, 2, 3), waste_route="RECYCLING"),
    dict(scope=3, cat_no=6, category="CAT_6_BUSINESS_TRAVEL", factor="EF-S3C6-AIR-SHORT_HAUL-ECONOMY",
         unit="pkm", per_t="9", desc="Air travel - short haul economy", method="DISTANCE_BASED", basis="INVOICED",
         unc=8.0, dq=(1, 2, 2, 2, 2), haul_band="SHORT_HAUL", cabin_class="ECONOMY"),
    dict(scope=3, cat_no=7, category="CAT_7_EMPLOYEE_COMMUTING", factor="EF-S3C7-COMMUTE-CAR", unit="pkm",
         per_t="22", desc="Employee commuting - car", method="AVERAGE_DATA", basis="ESTIMATED", unc=25.0,
         dq=(2, 2, 3, 3, 4), mode="CAR"),
    dict(scope=3, cat_no=11, category="CAT_11_USE_OF_SOLD_PRODUCTS", factor="EF-S3C11-USE-GRID-AVG",
         unit="MWh", per_t="0.9", desc="Lifetime electricity of sold products", method="AVERAGE_DATA",
         basis="ESTIMATED", unc=30.0, dq=(3, 3, 3, 3, 4), carrier="ELECTRICITY"),
    dict(scope=2, category="PURCHASED_COOLING", factor="EF-COOL-{region}", unit="MWh", per_t="0.02",
         desc="Purchased cooling", method="METERED_ENERGY", basis="METERED", unc=3.0, dq=(1, 2, 2, 1, 2),
         carrier="COOLING"),
]
T_DISTRIBUTION_CENTRE = [
    dict(scope=2, category="PURCHASED_ELECTRICITY", factor="EF-GRID-{region}", unit="MWh", per_t="0.035",
         desc="Purchased electricity", method="METERED_ENERGY", basis="METERED", unc=1.5, dq=(1, 1, 1, 1, 1),
         carrier="ELECTRICITY"),
    dict(scope=1, category="MOBILE_COMBUSTION", factor="EF-MOB-DIESEL-HGV", unit="L", per_t="2.4",
         desc="Owned delivery fleet - diesel", method="FUEL_BASED", basis="INVOICED", unc=3.0, dq=(1, 2, 2, 1, 2),
         fuel="DIESEL", vehicle_class="HGV_ARTICULATED"),
    dict(scope=1, category="STATIONARY_COMBUSTION", factor="EF-STAT-LPG", unit="L", per_t="0.25",
         desc="LPG - forklift fleet", method="FUEL_BASED", basis="INVOICED", unc=3.0, dq=(1, 2, 2, 1, 2),
         fuel="LPG"),
    dict(scope=1, category="FUGITIVE_EMISSIONS", factor="EF-FUG-R-404A", unit="kg", per_t="0.006",
         desc="Refrigerant top-up - chilled storage", method="SCREENING_CHARGE_LEAK", basis="ESTIMATED",
         unc=20.0, dq=(2, 2, 3, 2, 3), gas="R-404A"),
    dict(scope=3, cat_no=4, category="CAT_4_UPSTREAM_TRANSPORT_AND_DISTRIBUTION", factor="EF-S3C4-ROAD-HGV",
         unit="tkm", per_t="260", desc="Inbound road freight", method="DISTANCE_BASED", basis="CALCULATED",
         unc=10.0, dq=(2, 2, 2, 2, 3), mode="ROAD_HGV"),
    dict(scope=3, cat_no=9, category="CAT_9_DOWNSTREAM_TRANSPORT_AND_DISTRIBUTION", factor="EF-S3C9-ROAD-HGV",
         unit="tkm", per_t="540", desc="Outbound road freight to customers", method="DISTANCE_BASED",
         basis="CALCULATED", unc=12.0, dq=(2, 3, 2, 2, 3), mode="ROAD_HGV"),
    dict(scope=3, cat_no=5, category="CAT_5_WASTE_GENERATED_IN_OPERATIONS", factor="EF-S3C5-LANDFILL",
         unit="tonne", per_t="0.008", desc="Operational waste to landfill", method="WASTE_TYPE_SPECIFIC",
         basis="INVOICED", unc=15.0, dq=(2, 2, 3, 2, 3), waste_route="LANDFILL"),
    dict(scope=3, cat_no=7, category="CAT_7_EMPLOYEE_COMMUTING", factor="EF-S3C7-COMMUTE-CAR", unit="pkm",
         per_t="7", desc="Employee commuting - car", method="AVERAGE_DATA", basis="ESTIMATED", unc=25.0,
         dq=(2, 2, 3, 3, 4), mode="CAR"),
    dict(scope=3, cat_no=3, category="CAT_3_FUEL_AND_ENERGY_RELATED_ACTIVITIES", factor="EF-S3C3-TD-{region}",
         unit="MWh", per_t="0.035", desc="Transmission and distribution losses", method="AVERAGE_DATA",
         basis="CALCULATED", unc=10.0, dq=(1, 2, 2, 1, 2), fera_fuel="ELECTRICITY", fera_link="PURCHASED_ELECTRICITY"),
    dict(scope=3, cat_no=2, category="CAT_2_CAPITAL_GOODS", factor="EF-S3C2-SPEND-MACHINERY", unit="{currency}",
         per_t="18", desc="Capital goods - materials handling equipment", method="SPEND_BASED", basis="INVOICED",
         unc=20.0, dq=(3, 4, 4, 2, 4), spend_category="MACHINERY"),
]
T_OFFICE = [
    dict(scope=2, category="PURCHASED_ELECTRICITY", factor="EF-GRID-{region}", unit="MWh", per_t="0.75",
         desc="Purchased electricity", method="METERED_ENERGY", basis="METERED", unc=1.5, dq=(1, 1, 1, 1, 1),
         carrier="ELECTRICITY"),
    dict(scope=2, category="PURCHASED_HEATING", factor="EF-HEAT-{region}", unit="MWh", per_t="0.40",
         desc="District heating", method="METERED_ENERGY", basis="METERED", unc=3.0, dq=(1, 2, 2, 1, 2),
         carrier="HEATING"),
    dict(scope=1, category="FUGITIVE_EMISSIONS", factor="EF-FUG-HFC-32", unit="kg", per_t="0.03",
         desc="Refrigerant top-up - comfort cooling", method="SCREENING_CHARGE_LEAK", basis="ESTIMATED",
         unc=20.0, dq=(2, 2, 3, 2, 3), gas="HFC-32"),
    dict(scope=3, cat_no=1, category="CAT_1_PURCHASED_GOODS_AND_SERVICES", factor="EF-S3C1-SPEND-SERVICES",
         unit="{currency}", per_t="900", desc="Professional services - spend based", method="SPEND_BASED",
         basis="INVOICED", unc=20.0, dq=(3, 4, 4, 2, 4), spend_category="SERVICES"),
    dict(scope=3, cat_no=6, category="CAT_6_BUSINESS_TRAVEL", factor="EF-S3C6-AIR-LONG_HAUL-BUSINESS",
         unit="pkm", per_t="320", desc="Air travel - long haul business", method="DISTANCE_BASED",
         basis="INVOICED", unc=8.0, dq=(1, 2, 2, 2, 2), haul_band="LONG_HAUL", cabin_class="BUSINESS"),
    dict(scope=3, cat_no=6, category="CAT_6_BUSINESS_TRAVEL", factor="EF-S3C6-AIR-SHORT_HAUL-ECONOMY",
         unit="pkm", per_t="410", desc="Air travel - short haul economy", method="DISTANCE_BASED",
         basis="INVOICED", unc=8.0, dq=(1, 2, 2, 2, 2), haul_band="SHORT_HAUL", cabin_class="ECONOMY"),
    dict(scope=3, cat_no=7, category="CAT_7_EMPLOYEE_COMMUTING", factor="EF-S3C7-COMMUTE-RAIL", unit="pkm",
         per_t="260", desc="Employee commuting - rail", method="AVERAGE_DATA", basis="ESTIMATED", unc=25.0,
         dq=(2, 2, 3, 3, 4), mode="RAIL"),
    dict(scope=3, cat_no=5, category="CAT_5_WASTE_GENERATED_IN_OPERATIONS", factor="EF-S3C5-RECYCLING",
         unit="tonne", per_t="0.012", desc="Office waste to recycling", method="WASTE_TYPE_SPECIFIC",
         basis="INVOICED", unc=15.0, dq=(2, 2, 3, 2, 3), waste_route="RECYCLING"),
    dict(scope=3, cat_no=2, category="CAT_2_CAPITAL_GOODS", factor="EF-S3C2-SPEND-CONSTRUCTION",
         unit="{currency}", per_t="140", desc="Capital goods - fit-out works", method="SPEND_BASED",
         basis="INVOICED", unc=20.0, dq=(3, 4, 4, 2, 4), spend_category="CONSTRUCTION"),
]
TEMPLATES = {"MANUFACTURING": T_MANUFACTURING, "ASSEMBLY": T_ASSEMBLY,
             "DISTRIBUTION_CENTRE": T_DISTRIBUTION_CENTRE, "OFFICE": T_OFFICE}

# Electricity instruments by site (Scope 2 market-based contractual instruments).
SITE_INSTRUMENTS = {"SITE-01": ["INST-PPA-01"], "SITE-02": ["INST-PPA-01", "INST-REC-01"],
                    "SITE-03": ["INST-PPA-02"], "SITE-04": ["INST-GT-01"], "SITE-05": ["INST-REC-03"],
                    "SITE-08": ["INST-REC-SHORT"], "SITE-09": ["INST-REC-02"], "SITE-10": ["INST-REC-01"]}
SITE_SUPPLIER_FACTOR = {"SITE-09": "EF-SUPPLIER-FR-HYDRO", "SITE-07": "EF-SUPPLIER-CN-COAL"}
BAD_INSTRUMENT = {"US": "INST-REC-STALE", "DE": "INST-REC-FOREIGN", "GB": "INST-REC-FOREIGN",
                  "IN": "INST-REC-STALE", "FR": "INST-REC-FOREIGN", "MX": "INST-REC-STALE"}

SCENARIOS = ["CLEAN", "MISSING_ACTIVITY_DATA", "STALE_FACTOR", "UNIT_MISMATCH", "DOUBLE_COUNT_RISK",
             "ESTIMATED_SPEND_BASED", "REC_VINTAGE_MISMATCH", "BOUNDARY_AMBIGUOUS", "OUTLIER_INTENSITY",
             "ACQUISITION_RECALC_NEEDED"]
SUPERSEDED = {"EF-STAT-NATGAS": "EF-STAT-NATGAS-2017", "EF-GRID-GB": "EF-GRID-GB-2016",
              "EF-S3C5-LANDFILL": "EF-S3C5-LANDFILL-2016", "EF-S3C12-EOL-LANDFILL": "EF-S3C5-LANDFILL-2016",
              "EF-S3C6-AIR-LONG_HAUL-ECONOMY": "EF-S3C6-AIR-LONG_HAUL-ECONOMY-2016",
              "EF-S3C1-SPEND-METALS": "EF-S3C1-SPEND-METALS-2017"}
WRONG_UNIT = {"ENERGY": "L", "VOLUME": "kWh", "MASS": "pkm", "FREIGHT": "kg", "PASSENGER": "tonne",
              "SPEND": "kg"}


# --------------------------------------------------------------------------- #
# Emission arithmetic (mirrored exactly by the service and the test suite)     #
# --------------------------------------------------------------------------- #
def convert(amount: Decimal, unit: str, dimension: str) -> Decimal | None:
    table = DIMENSIONS[dimension]
    if unit not in table:
        return None
    return amount * Decimal(table[unit])


def line_tco2e(amount: Decimal, unit: str, factor: dict[str, Any], gwp: dict[str, str]) -> Decimal:
    """activity x unit conversion x factor x GWP, summed over gases, to the gram."""
    canonical = convert(amount, unit, factor["dimension"])
    if canonical is None:
        return Decimal("0.000000")
    total = Decimal("0")
    for gas, value in factor["gas_factors"].items():
        kg_gas = canonical * Decimal(value)
        total += dec(kg_gas * Decimal(gwp[gas]) / Decimal("1000"), TQ)
    return dec(total, TQ)


# --------------------------------------------------------------------------- #
# Generation                                                                   #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    reporting_year = anchor.year - 1
    base_year = reporting_year - 4
    target_year = reporting_year + 5
    net_zero_year = base_year + 29
    factors = build_factors(reporting_year)
    fmap = {f["factor_id"]: f for f in factors}
    sites = [{"site_id": s[0], "name": s[1], "country": s[2], "grid_region": s[3], "site_type": s[4],
              "equity_share_pct": s[5], "operational_control": s[6], "financial_control": s[7],
              "joint_venture": s[8], "annual_throughput_tonnes": s[9], "floor_area_m2": s[10],
              "structural_change": None if s[11] is None else {
                  "change_type": s[11],
                  "effective_date": date(reporting_year, 5 if s[11] == "ACQUISITION" else 9, 1).isoformat(),
                  "counterparty": "Meridian Industrial Holdings (fictional)"}}
             for s in SITES]
    smap = {s["site_id"]: s for s in sites}
    instruments = [{"instrument_id": i[0], "instrument_type": i[1], "market": i[2],
                    "vintage_year": reporting_year + i[3], "volume_mwh": i[4],
                    "factor_kg_co2e_per_kwh": i[5], "name": i[6],
                    "registry": "Illustrative registry; replace with the registry retirement record"}
                   for i in INSTRUMENTS]
    imap = {i["instrument_id"]: i for i in instruments}
    supplier_factors = [{"factor_id": s[0], "market": s[1], "factor_kg_co2e_per_kwh": s[2], "name": s[3],
                         "source": UTIL, "publication_year": reporting_year, "quality_criteria_met": True}
                        for s in SUPPLIER_FACTORS]
    sup_map = {s["factor_id"]: s for s in supplier_factors}

    combos: list[tuple[str, int, int]] = []
    for site in sites:
        template = TEMPLATES[site["site_type"]]
        for idx in range(SITE_LINES[site["site_id"]]):
            if idx >= len(template):
                raise AssertionError(f"{site['site_id']} wants more lines than its template provides")
            for quarter in range(4):
                combos.append((site["site_id"], idx, quarter))
    if count > len(combos):
        raise ValueError(f"at most {len(combos)} site x line x quarter activity records")
    rng.shuffle(combos)
    combos = sorted(combos[:count])

    records: list[dict[str, Any]] = []
    for ordinal, (site_id, idx, quarter) in enumerate(combos, start=1):
        site = smap[site_id]
        tpl = TEMPLATES[site["site_type"]][idx]
        currency = CURRENCY[site["country"]]
        factor_id = tpl["factor"].format(region=site["grid_region"])
        unit = tpl["unit"].format(currency=currency)
        factor = fmap[factor_id]
        season = Decimal(QUARTER_INDEX[quarter])
        jitter = dec(rng.uniform(0.92, 1.09), "0.0001")
        scale = Decimal(site["annual_throughput_tonnes"]) / Decimal("4") * Decimal(tpl["per_t"]) * season * jitter
        refrigerant = None
        if tpl["category"] == "FUGITIVE_EMISSIONS":
            charge = dec(Decimal(site["annual_throughput_tonnes"]) * Decimal(tpl["per_t"]), "0.1")
            leak = dec(rng.uniform(5.0, 9.0), "0.01")
            amount = dec(charge * leak / Decimal("100"), AQ)
            refrigerant = {"gas": tpl["gas"], "charge_kg": str(charge), "leak_rate_pct": str(leak),
                           "derivation": "leaked mass = charge x leak rate"}
        else:
            amount = dec(scale, AQ)
        prior = dec(amount * dec(rng.uniform(0.90, 1.10), "0.0001"), AQ)
        dq = dict(zip(("temporal", "geographical", "technology", "completeness", "reliability"), tpl["dq"]))
        scope2 = None
        if tpl["scope"] == 2:
            scope2 = {"energy_carrier": tpl["carrier"], "grid_region": site["grid_region"],
                      "residual_mix_factor_id": f"EF-RESID-{site['grid_region']}" if tpl["carrier"] == "ELECTRICITY" else None,
                      "supplier_specific_factor_id": SITE_SUPPLIER_FACTOR.get(site_id) if tpl["carrier"] == "ELECTRICITY" else None,
                      "instrument_ids": list(SITE_INSTRUMENTS.get(site_id, [])) if tpl["carrier"] == "ELECTRICITY" else []}
        fera = None
        if "fera_fuel" in tpl:
            fera = {"linked_fuel": tpl["fera_fuel"], "linked_scope1_category": tpl["fera_link"],
                    "includes_combustion_emissions": False}
        freight = None
        if "mode" in tpl and tpl["scope"] == 3 and tpl.get("cat_no") in (4, 9):
            freight = {"mode": tpl["mode"], "carrier_is_own_fleet": False}
        travel = None
        if "haul_band" in tpl:
            travel = {"haul_band": tpl["haul_band"], "cabin_class": tpl["cabin_class"]}
        records.append({
            "activity_id": f"ACT-{ordinal:05d}",
            "reporting_year": reporting_year,
            "period": f"{reporting_year}-Q{quarter + 1}",
            "site_id": site_id,
            "scope": tpl["scope"],
            "category": tpl["category"],
            "scope3_category_number": tpl.get("cat_no"),
            "description": tpl["desc"],
            "fuel_or_material": tpl.get("fuel") or tpl.get("material") or tpl.get("waste_route")
            or tpl.get("spend_category") or tpl.get("mode") or tpl.get("carrier"),
            "vehicle_class": tpl.get("vehicle_class"),
            "activity_amount": str(amount),
            "activity_unit": unit,
            "prior_period_amount": str(prior),
            "currency": currency if unit in DIMENSIONS["SPEND"] else None,
            "factor_id": factor_id,
            "method": tpl["method"],
            "measurement_basis": tpl["basis"],
            "activity_uncertainty_pct": tpl["unc"],
            "data_quality": dq,
            "boundary_basis": "OPERATIONAL_CONTROL",
            "refrigerant": refrigerant,
            "freight": freight,
            "travel": travel,
            "scope2": scope2,
            "fera": fera,
            "base_year_tco2e": "0.000000",
            "synthetic_scenario": "CLEAN",
            "synthetic_expected_issues": [],
        })

    # ---- base-year comparable, computed on the clean data under AR5 --------
    for rec in records:
        site = smap[rec["site_id"]]
        factor = fmap[rec["factor_id"]]
        if site["structural_change"] and site["structural_change"]["change_type"] == "ACQUISITION":
            rec["base_year_tco2e"] = "0.000000"      # the site was outside the base-year inventory
            continue
        clean = line_tco2e(Decimal(rec["activity_amount"]), rec["activity_unit"], factor, GWP_AR5)
        rec["base_year_tco2e"] = str(dec(clean * dec(rng.uniform(1.04, 1.32), "0.0001"), TQ))

    # ---- scenario seeding ---------------------------------------------------
    structural = {s["site_id"] for s in sites if s["structural_change"]}
    pool = [r for r in records if r["site_id"] not in structural]
    rng.shuffle(pool)
    taken: set[str] = set()
    scale_q = Decimal(count) / Decimal(len(combos) if combos else 1)

    def quota(n: int) -> int:
        return max(1, int(round(n * float(scale_q))))

    def pick(n: int, eligible) -> list[dict[str, Any]]:
        out = []
        for rec in pool:
            if len(out) >= n:
                break
            if rec["activity_id"] in taken or not eligible(rec):
                continue
            taken.add(rec["activity_id"])
            out.append(rec)
        return out

    # Spend-based screening estimates are intrinsic to the template, not a mutation.
    for rec in records:
        if rec["method"] == "SPEND_BASED":
            rec["synthetic_scenario"] = "ESTIMATED_SPEND_BASED"

    for rec in pick(quota(20), lambda r: r["method"] == "AVERAGE_DATA" and r["scope3_category_number"] == 1):
        rec["method"] = "SPEND_BASED"
        rec["factor_id"] = "EF-S3C1-SPEND-METALS"
        rec["currency"] = CURRENCY[smap[rec["site_id"]]["country"]]
        rec["activity_unit"] = rec["currency"]
        spend = dec(Decimal(rec["activity_amount"]) * Decimal("1850"), AQ)
        rec["activity_amount"] = str(spend)
        rec["prior_period_amount"] = str(dec(spend * dec(rng.uniform(0.9, 1.1), "0.0001"), AQ))
        rec["description"] = "Purchased metals - spend based screening"
        rec["measurement_basis"] = "ESTIMATED"
        rec["data_quality"] = {"temporal": 3, "geographical": 4, "technology": 4, "completeness": 2, "reliability": 4}
        rec["activity_uncertainty_pct"] = 20.0
        rec["synthetic_scenario"] = "ESTIMATED_SPEND_BASED"

    for rec in pick(quota(24), lambda r: r["category"] != "FUGITIVE_EMISSIONS" and r["scope"] != 2):
        rec["activity_amount"] = None
        if rng.random() < 0.18:
            rec["prior_period_amount"] = None
        rec["measurement_basis"] = "ESTIMATED"
        rec["synthetic_scenario"] = "MISSING_ACTIVITY_DATA"

    for rec in pick(quota(24), lambda r: r["factor_id"] in SUPERSEDED and r["activity_amount"] is not None):
        rec["factor_id"] = SUPERSEDED[rec["factor_id"]]
        rec["synthetic_scenario"] = "STALE_FACTOR"

    for rec in pick(quota(16), lambda r: r["scope"] != 2 and r["activity_amount"] is not None
                    and r["category"] != "FUGITIVE_EMISSIONS"):
        rec["activity_unit"] = WRONG_UNIT[fmap[rec["factor_id"]]["dimension"]]
        rec["synthetic_scenario"] = "UNIT_MISMATCH"

    for rec in pick(quota(20), lambda r: r["fera"] is not None or r["freight"] is not None):
        if rec["fera"] is not None:
            rec["fera"]["includes_combustion_emissions"] = True
        else:
            rec["freight"]["carrier_is_own_fleet"] = True
        rec["synthetic_scenario"] = "DOUBLE_COUNT_RISK"

    for rec in pick(quota(24), lambda r: smap[r["site_id"]]["joint_venture"]):
        rec["boundary_basis"] = "EQUITY_SHARE"
        rec["synthetic_scenario"] = "BOUNDARY_AMBIGUOUS"

    for rec in pick(quota(16), lambda r: r["scope2"] is not None and r["scope2"]["instrument_ids"]):
        bad = BAD_INSTRUMENT[smap[rec["site_id"]]["country"]]
        rec["scope2"]["instrument_ids"] = [bad]
        rec["synthetic_scenario"] = "REC_VINTAGE_MISMATCH"

    # ---- outliers: inflate the activity, keeping the base-year comparable ---
    def group_key(rec: dict[str, Any]) -> Sequence[str]:
        return (str(rec["scope"]), rec["category"], rec["factor_id"], smap[rec["site_id"]]["site_type"])

    def in_group(rec: dict[str, Any]) -> bool:
        amount = rec["activity_amount"] or rec["prior_period_amount"]
        return amount is not None and rec["activity_unit"] in DIMENSIONS[fmap[rec["factor_id"]]["dimension"]]

    sizes: dict[Sequence[str], int] = {}
    for rec in records:
        if in_group(rec):
            sizes[group_key(rec)] = sizes.get(group_key(rec), 0) + 1
    seeded_groups: set[Sequence[str]] = set()

    def outlier_eligible(rec: dict[str, Any]) -> bool:
        key = group_key(rec)
        if rec["activity_amount"] is None or rec["synthetic_scenario"] != "CLEAN" or not in_group(rec):
            return False
        if key in seeded_groups or sizes.get(key, 0) < OUTLIER_MIN_GROUP:
            return False
        seeded_groups.add(key)
        return True

    seeded_outliers = pick(quota(16), outlier_eligible)
    for rec in seeded_outliers:
        factor_mult = dec(rng.uniform(14.0, 30.0), "0.01")
        rec["activity_amount"] = str(dec(Decimal(rec["activity_amount"]) * factor_mult, AQ))
        rec["measurement_basis"] = "CALCULATED"
        rec["synthetic_scenario"] = "OUTLIER_INTENSITY"

    for rec in records:
        if rec["site_id"] in structural:
            rec["synthetic_scenario"] = "ACQUISITION_RECALC_NEEDED"

    # ---- short instrument volume: seed one over-allocation ------------------
    short_lines = sorted((r for r in records if r["scope2"] and "INST-REC-SHORT" in r["scope2"]["instrument_ids"]),
                         key=lambda r: r["activity_id"])
    if len(short_lines) >= 2:
        first_mwh = Decimal(short_lines[0]["activity_amount"] or "0")
        second_mwh = Decimal(short_lines[1]["activity_amount"] or "0")
        imap["INST-REC-SHORT"]["volume_mwh"] = int(first_mwh + second_mwh * Decimal("0.4"))
    else:
        imap["INST-REC-SHORT"]["volume_mwh"] = 1

    # ---- expected issues ----------------------------------------------------
    annotate_expected_issues(records, smap, fmap, imap, sup_map, reporting_year)
    # The short instrument makes a second line fail the Scope 2 instrument rules; it belongs with the
    # other instrument-rule scenarios rather than staying labelled clean.
    instrument_rules = {"REC_VINTAGE_MISMATCH", "MARKET_BOUNDARY_MISMATCH", "INSTRUMENT_OVER_ALLOCATED"}
    for rec in records:
        if rec["synthetic_scenario"] == "CLEAN" and instrument_rules.intersection(rec["synthetic_expected_issues"]):
            rec["synthetic_scenario"] = "REC_VINTAGE_MISMATCH"

    # ---- base-year inventory section ---------------------------------------
    base_scope: dict[str, Decimal] = {"scope_1": Decimal("0"), "scope_2": Decimal("0"), "scope_3": Decimal("0")}
    for rec in records:
        site = smap[rec["site_id"]]
        share = Decimal("1") if site["operational_control"] else Decimal("0")
        base_scope[f"scope_{rec['scope']}"] += dec(Decimal(rec["base_year_tco2e"]) * share, TQ)
    base_total = sum(base_scope.values(), Decimal("0"))
    base_rev = Decimal("3600000000.00")
    base_prod = Decimal("214000")

    organization = {
        "legal_name": "Northwind Materials Group plc (fictional)",
        "reporting_year": reporting_year,
        "period_start": date(reporting_year, 1, 1).isoformat(),
        "period_end": date(reporting_year, 12, 31).isoformat(),
        "consolidation_approach": "OPERATIONAL_CONTROL",
        "inventory_standards": [
            "GHG Protocol Corporate Accounting and Reporting Standard (revised edition)",
            "GHG Protocol Scope 2 Guidance (2015)",
            "GHG Protocol Corporate Value Chain (Scope 3) Accounting and Reporting Standard",
        ],
        "gwp_set": "AR6",
        "revenue": {"amount": "4250000000.00", "currency": "USD"},
        "production_volume": {"amount": "242000", "unit": "tonne_product"},
        "business_as_usual_growth_rate": "0.018",
        "assurance": {"level": "LIMITED", "standard": "ISAE 3410 (illustrative)"},
        "notes": "Every emission factor in this dataset is illustrative and must be replaced with the "
                 "published factor set for the reporting year before any figure is disclosed.",
    }
    targets = [
        {"target_id": "TGT-NT-S12-ABS", "name": "Near-term absolute Scope 1+2", "target_type": "ABSOLUTE",
         "scopes": [1, 2], "scope2_basis": "MARKET_BASED", "base_year": base_year, "target_year": target_year,
         "annual_linear_reduction_rate": "0.042", "ambition": "1.5C",
         "base_year_tco2e": str(dec(base_scope["scope_1"] + base_scope["scope_2"], TQ)),
         "validation": "Science Based Targets initiative Corporate Near-Term Criteria (illustrative)"},
        {"target_id": "TGT-NT-S3-ABS", "name": "Near-term absolute Scope 3", "target_type": "ABSOLUTE",
         "scopes": [3], "scope2_basis": None, "base_year": base_year, "target_year": target_year,
         "annual_linear_reduction_rate": "0.025", "ambition": "WELL_BELOW_2C",
         "base_year_tco2e": str(dec(base_scope["scope_3"], TQ)),
         "validation": "Science Based Targets initiative Corporate Near-Term Criteria (illustrative)"},
        {"target_id": "TGT-NT-INTENSITY", "name": "Near-term intensity, all scopes", "target_type": "INTENSITY",
         "scopes": [1, 2, 3], "scope2_basis": "MARKET_BASED", "base_year": base_year, "target_year": target_year,
         "annual_linear_reduction_rate": "0.070", "ambition": "1.5C",
         "base_year_tco2e": str(dec(base_total, TQ)),
         "intensity_metric": "tCO2e_per_tonne_product",
         "base_year_denominator": str(base_prod),
         "validation": "Science Based Targets initiative physical intensity pathway (illustrative)"},
        {"target_id": "TGT-NET-ZERO", "name": "Net zero, all scopes", "target_type": "NET_ZERO",
         "scopes": [1, 2, 3], "scope2_basis": "MARKET_BASED", "base_year": base_year, "target_year": net_zero_year,
         "annual_linear_reduction_rate": "0.0345", "ambition": "NET_ZERO",
         "base_year_tco2e": str(dec(base_total, TQ)), "residual_limit_pct": "10.0",
         "validation": "Science Based Targets initiative Corporate Net-Zero Standard (illustrative)"},
    ]
    base_year_section = {
        "base_year": base_year,
        "gwp_set": "AR5",
        "revenue": {"amount": str(base_rev), "currency": "USD"},
        "production_volume": {"amount": str(base_prod), "unit": "tonne_product"},
        "consolidated_tco2e": {k: str(dec(v, TQ)) for k, v in base_scope.items()},
        "total_tco2e": str(dec(base_total, TQ)),
        "significance_threshold_pct": "5.0",
        "recalculation_policy": (
            "The base year is recalculated when structural changes (acquisitions, divestments, outsourcing "
            "or insourcing), a change of calculation methodology or improved data together shift base-year "
            "emissions by 5 % or more of the base-year total, per the GHG Protocol Corporate Standard "
            "chapter 5. Organic growth and decline never trigger a recalculation."),
    }
    catalogue = [
        {"option_id": "OPT-LED", "name": "LED relighting and controls", "scope": 2,
         "category": "PURCHASED_ELECTRICITY", "typical_cost_per_tonne": "-18.00", "typical_lifetime_years": 12},
        {"option_id": "OPT-HEATPUMP", "name": "Industrial heat pump for low-grade process heat", "scope": 1,
         "category": "STATIONARY_COMBUSTION", "typical_cost_per_tonne": "64.00", "typical_lifetime_years": 20},
        {"option_id": "OPT-PPA", "name": "Additional bundled renewable PPA", "scope": 2,
         "category": "PURCHASED_ELECTRICITY", "typical_cost_per_tonne": "9.00", "typical_lifetime_years": 15},
        {"option_id": "OPT-EV", "name": "Battery-electric delivery fleet", "scope": 1,
         "category": "MOBILE_COMBUSTION", "typical_cost_per_tonne": "142.00", "typical_lifetime_years": 10},
        {"option_id": "OPT-STEEL", "name": "Low-carbon steel supply agreement", "scope": 3,
         "category": "CAT_1_PURCHASED_GOODS_AND_SERVICES", "typical_cost_per_tonne": "86.00",
         "typical_lifetime_years": 8},
        {"option_id": "OPT-REFRIG", "name": "Low-GWP refrigerant retrofit", "scope": 1,
         "category": "FUGITIVE_EMISSIONS", "typical_cost_per_tonne": "31.00", "typical_lifetime_years": 14},
    ]
    return {
        "organization": organization,
        "sites": sites,
        "unit_conversions": {d: {"canonical_unit": CANONICAL[d], "units": u} for d, u in DIMENSIONS.items()},
        "gwp_sets": {"AR6": {"assessment_report": "IPCC Sixth Assessment Report (AR6)", "horizon_years": 100,
                             "values": GWP_AR6},
                     "AR5": {"assessment_report": "IPCC Fifth Assessment Report (AR5)", "horizon_years": 100,
                             "values": GWP_AR5}},
        "emission_factors": factors,
        "scope3_categories": [{"category_number": n, "category": c, "relevant": r, "exclusion_justification": j}
                              for n, c, r, j in SCOPE3_CATEGORIES],
        "market_instruments": instruments,
        "supplier_specific_factors": supplier_factors,
        "base_year": base_year_section,
        "targets": targets,
        "abatement_option_catalogue": catalogue,
        "activities": records,
    }


def annotate_expected_issues(records: list[dict[str, Any]], smap: dict[str, Any], fmap: dict[str, Any],
                             imap: dict[str, Any], sup_map: dict[str, Any], reporting_year: int) -> None:
    """Replay the engine's detection rules so the ground truth is exact, not approximate."""
    issues: dict[str, set[str]] = {r["activity_id"]: set() for r in records}
    for rec in records:
        site = smap[rec["site_id"]]
        factor = fmap[rec["factor_id"]]
        if rec["activity_amount"] is None:
            issues[rec["activity_id"]].add("MISSING_ACTIVITY_DATA")
        if factor["publication_year"] < reporting_year - STALE_FACTOR_YEARS:
            issues[rec["activity_id"]].add("STALE_FACTOR")
        if rec["activity_unit"] not in DIMENSIONS[factor["dimension"]]:
            issues[rec["activity_id"]].add("UNIT_MISMATCH")
        if rec["method"] == "SPEND_BASED":
            issues[rec["activity_id"]].add("ESTIMATED_SPEND_BASED")
        if (rec["fera"] and rec["fera"]["includes_combustion_emissions"]) or \
                (rec["freight"] and rec["freight"]["carrier_is_own_fleet"]):
            issues[rec["activity_id"]].add("DOUBLE_COUNT_RISK")
        if site["joint_venture"] and rec["boundary_basis"] != "OPERATIONAL_CONTROL":
            issues[rec["activity_id"]].add("BOUNDARY_AMBIGUOUS")
        if site["structural_change"]:
            issues[rec["activity_id"]].add("ACQUISITION_RECALC_NEEDED")

    # Scope 2 instrument rules, allocated in activity-id order across the whole inventory.
    remaining = {i: Decimal(imap[i]["volume_mwh"]) * Decimal("1000") for i in imap}
    for rec in sorted((r for r in records if r["scope2"]), key=lambda r: r["activity_id"]):
        amount = rec["activity_amount"] or rec["prior_period_amount"]
        if amount is None:
            continue
        canonical = convert(Decimal(amount), rec["activity_unit"], "ENERGY")
        if canonical is None:
            continue
        left = canonical
        for iid in rec["scope2"]["instrument_ids"]:
            inst = imap[iid]
            if inst["vintage_year"] != reporting_year:
                issues[rec["activity_id"]].add("REC_VINTAGE_MISMATCH")
                continue
            if inst["market"] != smap[rec["site_id"]]["country"]:
                issues[rec["activity_id"]].add("MARKET_BOUNDARY_MISMATCH")
                continue
            want = min(left, remaining[iid])
            if want < left:
                issues[rec["activity_id"]].add("INSTRUMENT_OVER_ALLOCATED")
            remaining[iid] -= want
            left -= want
            if left <= 0:
                break

    # Robust (median absolute deviation) outlier on log emission intensity per tonne of throughput.
    groups: dict[Sequence[str], list[tuple[str, float]]] = {}
    for rec in records:
        factor = fmap[rec["factor_id"]]
        amount = rec["activity_amount"] or rec["prior_period_amount"]
        if amount is None or rec["activity_unit"] not in DIMENSIONS[factor["dimension"]]:
            continue
        tco2e = line_tco2e(Decimal(amount), rec["activity_unit"], factor, GWP_AR6)
        if tco2e <= 0:
            continue
        intensity = float(tco2e) / float(smap[rec["site_id"]]["annual_throughput_tonnes"])
        key = (str(rec["scope"]), rec["category"], rec["factor_id"], smap[rec["site_id"]]["site_type"])
        groups.setdefault(key, []).append((rec["activity_id"], math.log(intensity)))
    for key, members in groups.items():
        if len(members) < OUTLIER_MIN_GROUP:
            continue
        values = sorted(v for _, v in members)
        mid = len(values) // 2
        median = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
        devs = sorted(abs(v - median) for v in values)
        mad = devs[mid] if len(devs) % 2 else (devs[mid - 1] + devs[mid]) / 2
        sigma = 1.4826 * mad
        if sigma <= 0:
            continue
        for aid, value in members:
            if abs(value - median) / sigma > OUTLIER_Z:
                issues[aid].add("OUTLIER_INTENSITY")

    for rec in records:
        rec["synthetic_expected_issues"] = sorted(issues[rec["activity_id"]])


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, units, base-year totals, ground truth."""
    sites = {s["site_id"] for s in body["sites"]}
    factors = {f["factor_id"]: f for f in body["emission_factors"]}
    instruments = {i["instrument_id"] for i in body["market_instruments"]}
    suppliers = {s["factor_id"] for s in body["supplier_specific_factors"]}
    gwp = body["gwp_sets"]["AR6"]["values"]
    seen: set[str] = set()
    scenarios: set[str] = set()
    for rec in body["activities"]:
        aid = rec["activity_id"]
        if aid in seen:
            raise AssertionError(f"duplicate activity {aid}")
        seen.add(aid)
        scenarios.add(rec["synthetic_scenario"])
        if rec["site_id"] not in sites:
            raise AssertionError(f"{aid}: unknown site {rec['site_id']}")
        if rec["factor_id"] not in factors:
            raise AssertionError(f"{aid}: unknown factor {rec['factor_id']}")
        for gas in factors[rec["factor_id"]]["gas_factors"]:
            if gas not in gwp:
                raise AssertionError(f"{aid}: gas {gas} has no global warming potential")
        if rec["activity_amount"] is not None and Decimal(rec["activity_amount"]) < 0:
            raise AssertionError(f"{aid}: negative activity amount")
        if Decimal(rec["base_year_tco2e"]) < 0:
            raise AssertionError(f"{aid}: negative base-year comparable")
        if rec["scope"] not in (1, 2, 3):
            raise AssertionError(f"{aid}: bad scope")
        if rec["scope"] == 3 and rec["scope3_category_number"] is None:
            raise AssertionError(f"{aid}: Scope 3 line without a category number")
        if rec["scope2"]:
            for iid in rec["scope2"]["instrument_ids"]:
                if iid not in instruments:
                    raise AssertionError(f"{aid}: unknown instrument {iid}")
            ssf = rec["scope2"]["supplier_specific_factor_id"]
            if ssf is not None and ssf not in suppliers:
                raise AssertionError(f"{aid}: unknown supplier factor {ssf}")
    missing = set(SCENARIOS) - scenarios
    if missing:
        raise AssertionError(f"scenarios never seeded: {sorted(missing)}")
    for name in ("MARKET_BOUNDARY_MISMATCH", "INSTRUMENT_OVER_ALLOCATED", "OUTLIER_INTENSITY"):
        if not any(name in r["synthetic_expected_issues"] for r in body["activities"]):
            raise AssertionError(f"issue {name} never seeded")
    for rec in body["activities"]:
        if rec["synthetic_scenario"] == "CLEAN" and rec["synthetic_expected_issues"]:
            raise AssertionError(f"{rec['activity_id']}: clean record carries issues")
        if rec["synthetic_scenario"] == "OUTLIER_INTENSITY" and \
                "OUTLIER_INTENSITY" not in rec["synthetic_expected_issues"]:
            raise AssertionError(f"{rec['activity_id']}: seeded outlier not detectable")
    smap = {s["site_id"]: s for s in body["sites"]}
    totals = {"scope_1": Decimal("0"), "scope_2": Decimal("0"), "scope_3": Decimal("0")}
    for rec in body["activities"]:
        share = Decimal("1") if smap[rec["site_id"]]["operational_control"] else Decimal("0")
        totals[f"scope_{rec['scope']}"] += dec(Decimal(rec["base_year_tco2e"]) * share, TQ)
    for key, value in totals.items():
        if str(dec(value, TQ)) != body["base_year"]["consolidated_tco2e"][key]:
            raise AssertionError(f"base-year {key} does not reconcile with the activity lines")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "emissions_activity", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["activities"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "reporting_year": body["organization"]["reporting_year"],
                         "base_year": body["base_year"]["base_year"],
                         "emissions_unit": "tCO2e (tonnes of carbon dioxide equivalent, six decimal places)",
                         "gwp_source": "IPCC Sixth Assessment Report, 100-year global warming potentials",
                         "notes": "Synthetic and fictional. Every emission factor is illustrative and must be "
                                  "replaced with the published factor set for the reporting year."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    issues: dict[str, int] = {}
    for rec in payload["activities"]:
        counts[rec["synthetic_scenario"]] = counts.get(rec["synthetic_scenario"], 0) + 1
        for code in rec["synthetic_expected_issues"]:
            issues[code] = issues.get(code, 0) + 1
    by_scope: dict[int, int] = {}
    for rec in payload["activities"]:
        by_scope[rec["scope"]] = by_scope.get(rec["scope"], 0) + 1
    return [f"scenarios: {dict(sorted(counts.items()))}",
            f"expected issues: {dict(sorted(issues.items()))}",
            f"lines by scope: {dict(sorted(by_scope.items()))}, "
            f"base-year total {payload['base_year']['total_tco2e']} tCO2e"]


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
