#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``permit_applications.json`` for the Building Permit Zoning & Plan
Review service of a fictional municipality (the City of Harbor Ridge).

Sections
--------
* ``jurisdiction``: ordinance adoption year, the nonconforming-expansion
  threshold, the 50 % substantial-improvement ratio and flood freeboard,
  statutory review clocks by work type, appeal and permit-expiration periods.
* ``zoning_districts``: eight base zones, each with the full dimensional
  envelope (lot minimums, four setbacks, coverage, FAR, height in feet and
  stories, daylight-plane start and slope) and a use table.
* ``overlay_districts``: historic, special flood hazard area, airport approach
  and coastal overlays with the standards they add or tighten.
* ``use_classes``: IBC occupancy group, occupant-load factor and basis,
  off-street parking ratio and shared-parking demand group.
* ``parking_standards``: residential ratios by bedroom count, guest parking,
  the ADA 2010 Standards table 208.2 accessible-stall schedule, the van ratio,
  bicycle and loading ratios, the transit-proximity reduction and the
  shared-parking peak factors by period.
* ``egress_standards``: per occupancy group the single-exit occupant limit,
  common path of travel, dead-end corridor limit and the IBC 903.2 automatic
  sprinkler thresholds; plus the IBC 1005.3 capacity factors.
* ``fee_schedule``: the marginal valuation brackets of the building permit
  fee, the plan-review percentage, impact fees and the state surcharge.
* ``document_catalog``: every plan-set document the intake desk can require.
* ``permit_applications``: the 500 applications (the record array).

Seeded scenarios (``synthetic_scenario``): CLEAN, SETBACK_ENCROACHMENT,
FAR_EXCEEDED, HEIGHT_EXCEEDED, COVERAGE_EXCEEDED, PARKING_SHORTFALL,
PROHIBITED_USE, CONDITIONAL_USE_REQUIRED, NONCONFORMING_EXPANSION,
FLOOD_SUBSTANTIAL_IMPROVEMENT, EGRESS_DEFICIENT, INCOMPLETE_APPLICATION,
HISTORIC_OVERLAY_REVIEW. Each record also carries
``synthetic_expected_findings``, the exact finding codes the review engine
should raise (ground truth for tests; never read by the service).

Deterministic for a given seed and anchor. Standard library only. All parties,
parcels and addresses are fictional.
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

DATASET_FILENAME = "permit_applications.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 44_2026
SCHEMA_VERSION = "1.0.0"

ORDINANCE_YEAR = 1978
NONCONFORMING_EXPANSION_THRESHOLD_PCT = 25.0
SUBSTANTIAL_IMPROVEMENT_RATIO = 0.50
FLOOD_FREEBOARD_FT = 2.0
NET_AREA_FACTOR = 0.85

# --------------------------------------------------------------------------- #
# Zoning districts: the dimensional envelope and the use table                #
# --------------------------------------------------------------------------- #
# code, name, min lot area sf, min width ft, front, side, rear, street-side,
# max coverage %, max FAR, max height ft, max stories, daylight start ft, slope
ZONES = [
    ("R-1", "Single-Family Residential", 7500, 65.0, 25.0, 8.0, 25.0, 15.0, 35.0, 0.45, 30.0, 2, 12.0, 0.50),
    ("R-2", "Two-Family Residential", 5000, 50.0, 20.0, 6.0, 20.0, 12.0, 40.0, 0.60, 35.0, 3, 14.0, 0.45),
    ("R-3", "Low-Rise Multifamily", 8000, 70.0, 20.0, 10.0, 20.0, 12.0, 45.0, 1.00, 40.0, 3, 16.0, 0.40),
    ("RM-1", "Mid-Rise Multifamily", 12000, 80.0, 15.0, 10.0, 20.0, 10.0, 50.0, 1.80, 55.0, 5, 20.0, 0.35),
    ("MU-1", "Mixed Use Main Street", 6000, 50.0, 10.0, 5.0, 15.0, 8.0, 70.0, 2.00, 50.0, 4, 25.0, 0.30),
    ("C-1", "Neighborhood Commercial", 6000, 50.0, 10.0, 0.0, 10.0, 8.0, 70.0, 1.50, 40.0, 3, 25.0, 0.30),
    ("C-2", "General Commercial", 10000, 80.0, 15.0, 10.0, 15.0, 10.0, 65.0, 2.50, 65.0, 5, 30.0, 0.25),
    ("I-1", "Light Industrial", 20000, 100.0, 25.0, 15.0, 20.0, 20.0, 60.0, 1.20, 50.0, 3, 30.0, 0.25),
]

# code, name, IBC occupancy group, occupant-load factor, basis, parking per
# 1000 sf (None for dwellings), shared-parking group, residential, accessory only
USES = [
    ("SINGLE_FAMILY_DWELLING", "Single-family dwelling", "R-3", 200.0, "GROSS", None, "RESIDENTIAL", True, False),
    ("TWO_FAMILY_DWELLING", "Two-family dwelling", "R-3", 200.0, "GROSS", None, "RESIDENTIAL", True, False),
    ("MULTIFAMILY_DWELLING", "Multifamily dwelling", "R-2", 200.0, "GROSS", None, "RESIDENTIAL", True, False),
    ("ACCESSORY_DWELLING_UNIT", "Accessory dwelling unit", "R-3", 200.0, "GROSS", None, "RESIDENTIAL", True, True),
    ("RETAIL_STORE", "Retail store", "M", 60.0, "GROSS", 3.3, "RETAIL", False, False),
    ("RESTAURANT", "Restaurant", "A-2", 15.0, "NET", 10.0, "RESTAURANT", False, False),
    ("BAR_TAVERN", "Bar or tavern", "A-2", 15.0, "NET", 12.0, "RESTAURANT", False, False),
    ("OFFICE", "General office", "B", 150.0, "GROSS", 3.0, "OFFICE", False, False),
    ("MEDICAL_CLINIC", "Medical clinic", "B", 150.0, "GROSS", 4.5, "OFFICE", False, False),
    ("BANK", "Bank or credit union", "B", 150.0, "GROSS", 3.0, "OFFICE", False, False),
    ("PERSONAL_SERVICE", "Personal service shop", "B", 150.0, "GROSS", 3.0, "OFFICE", False, False),
    ("DAY_CARE", "Child day care", "E", 35.0, "NET", 2.0, "INSTITUTIONAL", False, False),
    ("SCHOOL", "School, kindergarten through grade 12", "E", 20.0, "NET", 2.5, "INSTITUTIONAL", False, False),
    ("PLACE_OF_WORSHIP", "Place of worship", "A-3", 15.0, "NET", 8.0, "ASSEMBLY", False, False),
    ("ASSEMBLY_HALL", "Assembly hall", "A-3", 7.0, "NET", 12.0, "ASSEMBLY", False, False),
    ("HOTEL", "Hotel", "R-1", 200.0, "GROSS", 1.2, "LODGING", False, False),
    ("WAREHOUSE", "Warehouse", "S-1", 500.0, "GROSS", 0.5, "INDUSTRIAL", False, False),
    ("LIGHT_MANUFACTURING", "Light manufacturing", "F-1", 100.0, "GROSS", 1.6, "INDUSTRIAL", False, False),
    ("AUTO_REPAIR", "Vehicle repair garage", "S-1", 300.0, "GROSS", 2.5, "INDUSTRIAL", False, False),
    ("SELF_STORAGE", "Self-service storage", "S-1", 500.0, "GROSS", 0.3, "INDUSTRIAL", False, False),
    ("SCRAP_RECYCLING", "Scrap and salvage yard", "F-2", 100.0, "GROSS", 1.0, "INDUSTRIAL", False, False),
]
USE_INFO = {u[0]: {"name": u[1], "group": u[2], "olf": u[3], "basis": u[4], "parking_per_1000_sf": u[5],
                   "shared_group": u[6], "residential": u[7], "accessory_only": u[8]} for u in USES}

USE_TABLE: dict[str, dict[str, str]] = {
    "R-1": {"SINGLE_FAMILY_DWELLING": "PERMITTED", "ACCESSORY_DWELLING_UNIT": "ACCESSORY",
            "DAY_CARE": "CONDITIONAL", "PLACE_OF_WORSHIP": "CONDITIONAL", "SCHOOL": "CONDITIONAL"},
    "R-2": {"SINGLE_FAMILY_DWELLING": "PERMITTED", "TWO_FAMILY_DWELLING": "PERMITTED",
            "ACCESSORY_DWELLING_UNIT": "ACCESSORY", "MULTIFAMILY_DWELLING": "CONDITIONAL",
            "DAY_CARE": "CONDITIONAL", "PLACE_OF_WORSHIP": "CONDITIONAL", "SCHOOL": "CONDITIONAL"},
    "R-3": {"SINGLE_FAMILY_DWELLING": "PERMITTED", "TWO_FAMILY_DWELLING": "PERMITTED",
            "MULTIFAMILY_DWELLING": "PERMITTED", "ACCESSORY_DWELLING_UNIT": "ACCESSORY",
            "DAY_CARE": "CONDITIONAL", "PLACE_OF_WORSHIP": "CONDITIONAL", "SCHOOL": "CONDITIONAL",
            "PERSONAL_SERVICE": "CONDITIONAL"},
    "RM-1": {"MULTIFAMILY_DWELLING": "PERMITTED", "TWO_FAMILY_DWELLING": "PERMITTED", "DAY_CARE": "PERMITTED",
             "ACCESSORY_DWELLING_UNIT": "ACCESSORY", "HOTEL": "CONDITIONAL", "OFFICE": "CONDITIONAL",
             "RETAIL_STORE": "CONDITIONAL", "PLACE_OF_WORSHIP": "CONDITIONAL", "SCHOOL": "CONDITIONAL"},
    "MU-1": {"RETAIL_STORE": "PERMITTED", "OFFICE": "PERMITTED", "RESTAURANT": "PERMITTED",
             "PERSONAL_SERVICE": "PERMITTED", "BANK": "PERMITTED", "MULTIFAMILY_DWELLING": "PERMITTED",
             "MEDICAL_CLINIC": "PERMITTED", "DAY_CARE": "PERMITTED", "ACCESSORY_DWELLING_UNIT": "ACCESSORY",
             "BAR_TAVERN": "CONDITIONAL", "ASSEMBLY_HALL": "CONDITIONAL", "HOTEL": "CONDITIONAL",
             "PLACE_OF_WORSHIP": "CONDITIONAL", "SCHOOL": "CONDITIONAL"},
    "C-1": {"RETAIL_STORE": "PERMITTED", "OFFICE": "PERMITTED", "RESTAURANT": "PERMITTED",
            "PERSONAL_SERVICE": "PERMITTED", "BANK": "PERMITTED", "MEDICAL_CLINIC": "PERMITTED",
            "DAY_CARE": "PERMITTED", "BAR_TAVERN": "CONDITIONAL", "HOTEL": "CONDITIONAL",
            "ASSEMBLY_HALL": "CONDITIONAL", "AUTO_REPAIR": "CONDITIONAL",
            "MULTIFAMILY_DWELLING": "CONDITIONAL", "PLACE_OF_WORSHIP": "CONDITIONAL", "SCHOOL": "CONDITIONAL"},
    "C-2": {"RETAIL_STORE": "PERMITTED", "OFFICE": "PERMITTED", "RESTAURANT": "PERMITTED", "BANK": "PERMITTED",
            "MEDICAL_CLINIC": "PERMITTED", "PERSONAL_SERVICE": "PERMITTED", "HOTEL": "PERMITTED",
            "BAR_TAVERN": "PERMITTED", "ASSEMBLY_HALL": "PERMITTED", "AUTO_REPAIR": "PERMITTED",
            "DAY_CARE": "PERMITTED", "SELF_STORAGE": "CONDITIONAL", "WAREHOUSE": "CONDITIONAL",
            "SCHOOL": "CONDITIONAL", "PLACE_OF_WORSHIP": "CONDITIONAL", "LIGHT_MANUFACTURING": "CONDITIONAL"},
    "I-1": {"WAREHOUSE": "PERMITTED", "LIGHT_MANUFACTURING": "PERMITTED", "AUTO_REPAIR": "PERMITTED",
            "SELF_STORAGE": "PERMITTED", "OFFICE": "CONDITIONAL", "SCRAP_RECYCLING": "CONDITIONAL",
            "RETAIL_STORE": "CONDITIONAL", "DAY_CARE": "CONDITIONAL"},
}

OVERLAYS = {
    "HISTORIC": {
        "overlay_code": "HISTORIC", "name": "Harbor Ridge Historic District",
        "authority": "Historic Preservation Commission; Certificate of Appropriateness required",
        "max_height_ft": 35.0, "max_stories": 3, "max_lot_coverage_pct": None, "max_far": None,
        "added_front_setback_ft": None, "min_shoreline_setback_ft": None,
        "review_work_types": ["NEW_CONSTRUCTION", "ADDITION", "ALTERATION", "DEMOLITION"],
        "required_documents": ["HISTORIC_IMPACT_ASSESSMENT"], "discipline": "HISTORIC",
    },
    "FLOOD": {
        "overlay_code": "FLOOD", "name": "Special Flood Hazard Area (FEMA FIRM)",
        "authority": "44 CFR 59.1 and 60.3; local floodplain management ordinance",
        "max_height_ft": None, "max_stories": None, "max_lot_coverage_pct": None, "max_far": None,
        "added_front_setback_ft": None, "min_shoreline_setback_ft": None,
        "review_work_types": [], "required_documents": ["ELEVATION_CERTIFICATE"], "discipline": "PUBLIC_WORKS",
    },
    "AIRPORT": {
        "overlay_code": "AIRPORT", "name": "Airport Approach Height Overlay",
        "authority": "14 CFR Part 77.19 approach surface, 50:1 inner section",
        "max_height_ft": None, "max_stories": None, "max_lot_coverage_pct": None, "max_far": None,
        "added_front_setback_ft": None, "min_shoreline_setback_ft": None,
        "review_work_types": [], "required_documents": ["AIRPORT_FORM_7460"], "discipline": "PUBLIC_WORKS",
    },
    "COASTAL": {
        "overlay_code": "COASTAL", "name": "Coastal Construction Control Overlay",
        "authority": "State coastal zone management act consistency review",
        "max_height_ft": None, "max_stories": None, "max_lot_coverage_pct": 40.0, "max_far": None,
        "added_front_setback_ft": None, "min_shoreline_setback_ft": 50.0,
        "review_work_types": [], "required_documents": ["COASTAL_CONSISTENCY_CERTIFICATION"],
        "discipline": "PUBLIC_WORKS",
    },
}
AIRPORT_APPROACH_SLOPE = 50.0

# IBC 1006.3.4 / 1006.2.1 / 1020.4 / 903.2, keyed by occupancy group.
EGRESS_BY_GROUP = {
    "A-2": {"single_exit_max_occupants": 49, "common_path_ft": 75.0, "common_path_sprinklered_ft": 75.0,
            "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 20.0,
            "sprinkler": {"all": False, "fire_area_sf": 5000, "occupant_load": 100, "stories_above": None,
                          "combined_area_sf": None}},
    "A-3": {"single_exit_max_occupants": 49, "common_path_ft": 75.0, "common_path_sprinklered_ft": 75.0,
            "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 20.0,
            "sprinkler": {"all": False, "fire_area_sf": 12000, "occupant_load": 300, "stories_above": None,
                          "combined_area_sf": None}},
    "B": {"single_exit_max_occupants": 49, "common_path_ft": 75.0, "common_path_sprinklered_ft": 100.0,
          "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
          "sprinkler": {"all": False, "fire_area_sf": 12000, "occupant_load": None, "stories_above": 3,
                        "combined_area_sf": 24000}},
    "E": {"single_exit_max_occupants": 49, "common_path_ft": 75.0, "common_path_sprinklered_ft": 75.0,
          "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
          "sprinkler": {"all": False, "fire_area_sf": 12000, "occupant_load": None, "stories_above": None,
                        "combined_area_sf": None}},
    "F-1": {"single_exit_max_occupants": 49, "common_path_ft": 75.0, "common_path_sprinklered_ft": 100.0,
            "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
            "sprinkler": {"all": False, "fire_area_sf": 12000, "occupant_load": None, "stories_above": 3,
                          "combined_area_sf": 24000}},
    "F-2": {"single_exit_max_occupants": 49, "common_path_ft": 75.0, "common_path_sprinklered_ft": 100.0,
            "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
            "sprinkler": {"all": False, "fire_area_sf": 12000, "occupant_load": None, "stories_above": 3,
                          "combined_area_sf": 24000}},
    "M": {"single_exit_max_occupants": 49, "common_path_ft": 75.0, "common_path_sprinklered_ft": 75.0,
          "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
          "sprinkler": {"all": False, "fire_area_sf": 12000, "occupant_load": None, "stories_above": 3,
                        "combined_area_sf": 24000}},
    "R-1": {"single_exit_max_occupants": 10, "common_path_ft": 75.0, "common_path_sprinklered_ft": 75.0,
            "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
            "sprinkler": {"all": True, "fire_area_sf": None, "occupant_load": None, "stories_above": None,
                          "combined_area_sf": None}},
    "R-2": {"single_exit_max_occupants": 20, "common_path_ft": 75.0, "common_path_sprinklered_ft": 125.0,
            "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
            "sprinkler": {"all": True, "fire_area_sf": None, "occupant_load": None, "stories_above": None,
                          "combined_area_sf": None}},
    "R-3": {"single_exit_max_occupants": 20, "common_path_ft": 75.0, "common_path_sprinklered_ft": 125.0,
            "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
            "sprinkler": {"all": False, "fire_area_sf": None, "occupant_load": None, "stories_above": None,
                          "combined_area_sf": None}},
    "S-1": {"single_exit_max_occupants": 29, "common_path_ft": 75.0, "common_path_sprinklered_ft": 100.0,
            "dead_end_ft": 20.0, "dead_end_sprinklered_ft": 50.0,
            "sprinkler": {"all": False, "fire_area_sf": 12000, "occupant_load": None, "stories_above": 3,
                          "combined_area_sf": 24000}},
}

PARKING_BY_BEDROOMS = {"0": 1.0, "1": 1.25, "2": 1.5, "3": 2.0, "4": 2.0}
ADA_TABLE = [(25, 1), (50, 2), (75, 3), (100, 4), (150, 5), (200, 6), (300, 7), (400, 8), (500, 9)]
SHARED_PERIODS = ["WEEKDAY_DAY", "WEEKDAY_EVENING", "WEEKEND_DAY"]
SHARED_PEAK = {
    "RESIDENTIAL": {"WEEKDAY_DAY": 0.60, "WEEKDAY_EVENING": 1.00, "WEEKEND_DAY": 0.80},
    "OFFICE": {"WEEKDAY_DAY": 1.00, "WEEKDAY_EVENING": 0.10, "WEEKEND_DAY": 0.05},
    "RETAIL": {"WEEKDAY_DAY": 0.75, "WEEKDAY_EVENING": 0.90, "WEEKEND_DAY": 1.00},
    "RESTAURANT": {"WEEKDAY_DAY": 0.60, "WEEKDAY_EVENING": 1.00, "WEEKEND_DAY": 1.00},
    "ASSEMBLY": {"WEEKDAY_DAY": 0.30, "WEEKDAY_EVENING": 1.00, "WEEKEND_DAY": 1.00},
    "LODGING": {"WEEKDAY_DAY": 0.70, "WEEKDAY_EVENING": 1.00, "WEEKEND_DAY": 1.00},
    "INDUSTRIAL": {"WEEKDAY_DAY": 1.00, "WEEKDAY_EVENING": 0.20, "WEEKEND_DAY": 0.10},
    "INSTITUTIONAL": {"WEEKDAY_DAY": 1.00, "WEEKDAY_EVENING": 0.40, "WEEKEND_DAY": 0.30},
}

FEE_BRACKETS = [
    {"lower": "0.00", "upper": "2000.00", "base_fee": "75.00", "rate_per_1000": "0.00"},
    {"lower": "2000.00", "upper": "25000.00", "base_fee": "75.00", "rate_per_1000": "18.00"},
    {"lower": "25000.00", "upper": "50000.00", "base_fee": "489.00", "rate_per_1000": "13.00"},
    {"lower": "50000.00", "upper": "100000.00", "base_fee": "814.00", "rate_per_1000": "9.00"},
    {"lower": "100000.00", "upper": "500000.00", "base_fee": "1264.00", "rate_per_1000": "7.00"},
    {"lower": "500000.00", "upper": "1000000.00", "base_fee": "4064.00", "rate_per_1000": "6.00"},
    {"lower": "1000000.00", "upper": None, "base_fee": "7064.00", "rate_per_1000": "4.00"},
]

DOCUMENTS = [
    ("SITE_PLAN", "Dimensioned site plan"), ("FLOOR_PLANS", "Floor plans"), ("ELEVATIONS", "Building elevations"),
    ("FOUNDATION_PLAN", "Foundation plan"), ("STRUCTURAL_CALCULATIONS", "Stamped structural calculations"),
    ("GEOTECHNICAL_REPORT", "Geotechnical report"), ("ENERGY_COMPLIANCE", "Energy code compliance form"),
    ("SURVEY", "Boundary survey"), ("GRADING_DRAINAGE_PLAN", "Grading and drainage plan"),
    ("STORMWATER_PLAN", "Stormwater management plan"), ("PARKING_PLAN", "Parking and circulation plan"),
    ("FIRE_SPRINKLER_PLAN", "Automatic sprinkler system plan"), ("FIRE_ALARM_PLAN", "Fire alarm system plan"),
    ("ELEVATION_CERTIFICATE", "FEMA elevation certificate"),
    ("HISTORIC_IMPACT_ASSESSMENT", "Historic impact assessment"),
    ("HEALTH_DEPARTMENT_CLEARANCE", "Health department clearance"),
    ("TRAFFIC_IMPACT_STUDY", "Traffic impact study"), ("ASBESTOS_SURVEY", "Asbestos and lead survey"),
    ("AIRPORT_FORM_7460", "FAA Form 7460-1 notice of proposed construction"),
    ("COASTAL_CONSISTENCY_CERTIFICATION", "Coastal zone consistency certification"),
]
DOCUMENT_CODES = [d[0] for d in DOCUMENTS]

DISCIPLINES = ["ZONING", "STRUCTURAL", "FIRE", "PUBLIC_WORKS", "HEALTH", "HISTORIC"]
STATUTORY_REVIEW_DAYS = {"NEW_CONSTRUCTION": 60, "ADDITION": 45, "ALTERATION": 30, "CHANGE_OF_USE": 45,
                         "DEMOLITION": 20, "ACCESSORY_STRUCTURE": 20}
APPLICANT_TYPES = ["HOMEOWNER", "CONTRACTOR", "DEVELOPER", "ARCHITECT", "INSTITUTION"]
FIRM_NAMES = [
    "Harbor Ridge Builders LLC", "Cedar Point Construction", "Northgate Development Partners",
    "Larkspur Design Studio", "Meridian Civil Works", "Quarry Hill Contracting", "Saltmarsh Architects",
    "Blue Heron Properties", "Fieldstone Homes", "Ironwood General Contractors", "Pelican Bay Holdings",
    "Winterline Builders", "Alder Creek Associates", "Granite Fork Development", "Seabright Studio Group",
    "Thornbury Engineering", "Marshall & Vane Architects", "Copperfield Construction Co.",
    "Harborview Institutional Trust", "Rosewood Community Foundation",
]
STREETS = ["Cedar", "Mariner", "Quarry", "Birchwood", "Harbor", "Lantern", "Foundry", "Juniper", "Clipper",
           "Sagebrook", "Willowmere", "Tidewater", "Northgate", "Summit", "Parkhill", "Ferrybank"]
SUFFIXES = ["Street", "Avenue", "Lane", "Road", "Terrace", "Way", "Boulevard"]
LOT_TYPES = ["INTERIOR", "CORNER", "FLAG", "THROUGH"]
SCENARIO_WEIGHTS = [
    ("CLEAN", 120), ("SETBACK_ENCROACHMENT", 45), ("FAR_EXCEEDED", 30), ("HEIGHT_EXCEEDED", 30),
    ("COVERAGE_EXCEEDED", 28), ("PARKING_SHORTFALL", 40), ("PROHIBITED_USE", 22),
    ("CONDITIONAL_USE_REQUIRED", 40), ("NONCONFORMING_EXPANSION", 28),
    ("FLOOD_SUBSTANTIAL_IMPROVEMENT", 25), ("EGRESS_DEFICIENT", 35), ("INCOMPLETE_APPLICATION", 32),
    ("HISTORIC_OVERLAY_REVIEW", 25),
]
SCENARIO_WORK_TYPES = {
    "CLEAN": ["NEW_CONSTRUCTION", "ADDITION", "ALTERATION", "CHANGE_OF_USE", "ACCESSORY_STRUCTURE", "DEMOLITION"],
    "SETBACK_ENCROACHMENT": ["NEW_CONSTRUCTION", "ADDITION", "ACCESSORY_STRUCTURE"],
    "FAR_EXCEEDED": ["NEW_CONSTRUCTION", "ADDITION"],
    "HEIGHT_EXCEEDED": ["NEW_CONSTRUCTION", "ADDITION"],
    "COVERAGE_EXCEEDED": ["NEW_CONSTRUCTION", "ADDITION"],
    "PARKING_SHORTFALL": ["NEW_CONSTRUCTION", "ADDITION", "CHANGE_OF_USE"],
    "PROHIBITED_USE": ["NEW_CONSTRUCTION", "CHANGE_OF_USE"],
    "CONDITIONAL_USE_REQUIRED": ["NEW_CONSTRUCTION", "CHANGE_OF_USE"],
    "NONCONFORMING_EXPANSION": ["ADDITION"],
    "FLOOD_SUBSTANTIAL_IMPROVEMENT": ["ALTERATION", "ADDITION"],
    "EGRESS_DEFICIENT": ["NEW_CONSTRUCTION", "ADDITION", "ALTERATION", "CHANGE_OF_USE"],
    "INCOMPLETE_APPLICATION": ["NEW_CONSTRUCTION", "ADDITION", "ALTERATION", "ACCESSORY_STRUCTURE"],
    "HISTORIC_OVERLAY_REVIEW": ["NEW_CONSTRUCTION", "ADDITION", "ALTERATION", "DEMOLITION"],
}
COST_PER_SF = {"RESIDENTIAL": 192.0, "COMMERCIAL": 236.0, "INDUSTRIAL": 141.0, "INSTITUTIONAL": 268.0}


# --------------------------------------------------------------------------- #
# Shared arithmetic (mirrors the service so seeded records are exactly on or   #
# off the line; the service never imports this module)                        #
# --------------------------------------------------------------------------- #
def ada_accessible_required(total_stalls: int) -> int:
    """ADA 2010 Standards for Accessible Design, table 208.2."""
    if total_stalls <= 0:
        return 0
    for upper, required in ADA_TABLE:
        if total_stalls <= upper:
            return required
    if total_stalls <= 1000:
        return math.ceil(total_stalls * 0.02)
    return 20 + math.ceil((total_stalls - 1000) / 100)


def van_accessible_required(accessible: int) -> int:
    """ADA 208.2.4: one in every six accessible spaces, or fraction thereof, is van accessible."""
    return math.ceil(accessible / 6) if accessible > 0 else 0


def occupant_load(area_sf: float, olf: float, basis: str) -> int:
    """IBC 1004.5: floor area divided by the occupant-load factor for the use."""
    area = area_sf * NET_AREA_FACTOR if basis == "NET" else area_sf
    return max(1, math.ceil(round(area / olf, 6)))


def exits_required(load: int, single_exit_max: int) -> int:
    """IBC table 1006.3.4 plus the single-exit allowances of 1006.3.3."""
    if load <= single_exit_max:
        return 1
    if load <= 500:
        return 2
    if load <= 1000:
        return 3
    return 4


def egress_width_factors(sprinklered: bool, voice_alarm: bool) -> tuple:
    """IBC 1005.3.1 and 1005.3.2 capacity factors, in inches per occupant."""
    if sprinklered and voice_alarm:
        return 0.2, 0.15
    return 0.3, 0.2


def min_component_width(load: int) -> float:
    """IBC 1011.2 / 1020.3 absolute minimums regardless of capacity."""
    return 44.0 if load >= 50 else 36.0


def parking_demand_groups(unit_mix: list, nonres: list) -> dict:
    """Base demand per shared-parking group before any reduction."""
    groups: dict[str, float] = {}
    residential = 0.0
    total_units = 0
    for entry in unit_mix:
        bedrooms = min(int(entry["bedrooms"]), 4)
        residential += entry["units"] * PARKING_BY_BEDROOMS[str(bedrooms)]
        total_units += entry["units"]
    if total_units >= 4:
        residential += total_units * 0.15
    if residential > 0:
        groups["RESIDENTIAL"] = residential
    for item in nonres:
        info = USE_INFO[item["use_class"]]
        ratio = info["parking_per_1000_sf"] or 0.0
        groups[info["shared_group"]] = groups.get(info["shared_group"], 0.0) + item["floor_area_sf"] / 1000.0 * ratio
    return groups


def parking_required(unit_mix: list, nonres: list, shared_requested: bool, transit_ft, transit_max_ft: float,
                     transit_pct: float) -> dict:
    groups = parking_demand_groups(unit_mix, nonres)
    base_demand = sum(groups[k] for k in sorted(groups))
    base_total = math.ceil(round(base_demand, 6))
    shared_applied = False
    shared_total = base_total
    period_demand = {}
    if shared_requested and len([k for k in groups if groups[k] > 0]) >= 2:
        for period in SHARED_PERIODS:
            period_demand[period] = round(sum(groups[k] * SHARED_PEAK[k][period] for k in sorted(groups)), 6)
        peak = max(period_demand.values())
        candidate = math.ceil(round(peak, 6))
        if candidate < base_total:
            shared_applied = True
            shared_total = candidate
    transit_reduction = 0
    if transit_ft is not None and transit_ft <= transit_max_ft:
        transit_reduction = int(math.floor(round(shared_total * transit_pct / 100.0, 6)))
    required = max(0, shared_total - transit_reduction)
    if base_demand > 0:
        required = max(required, 1)
    return {"groups": {k: round(groups[k], 3) for k in sorted(groups)}, "base_total": base_total,
            "shared_applied": shared_applied, "shared_total": shared_total, "period_demand": period_demand,
            "transit_reduction": transit_reduction, "required": required}


def bicycle_required(total_units: int, nonres_area: float) -> int:
    spaces = total_units * 0.5 + nonres_area / 1000.0 * 0.2
    if spaces <= 0:
        return 0
    return max(2, math.ceil(round(spaces, 6)))


def loading_required(nonres_area: float) -> int:
    if nonres_area >= 100000:
        return 3
    if nonres_area >= 40000:
        return 2
    if nonres_area >= 10000:
        return 1
    return 0


def daylight_plane_setback(base_side: float, height_ft: float, start_ft: float, slope: float) -> float:
    return round(base_side + max(0.0, height_ft - start_ft) * slope, 2)


# --------------------------------------------------------------------------- #
# Record construction                                                         #
# --------------------------------------------------------------------------- #
def scenario_list(count: int) -> list:
    total = sum(w for _, w in SCENARIO_WEIGHTS)
    out: list[str] = []
    for name, weight in SCENARIO_WEIGHTS:
        out.extend([name] * max(1, round(count * weight / total)))
    while len(out) > count:
        out.pop()
    index = 0
    while len(out) < count:
        out.append(SCENARIO_WEIGHTS[index % len(SCENARIO_WEIGHTS)][0])
        index += 1
    return out


def effective_standards(zone: dict, overlays: list) -> dict:
    """The more restrictive of base zone and every overlay governs."""
    eff = {"max_height_ft": zone["max_height_ft"], "max_stories": zone["max_stories"],
           "max_lot_coverage_pct": zone["max_lot_coverage_pct"], "max_far": zone["max_far"],
           "front_setback_ft": zone["front_setback_ft"], "side_setback_ft": zone["side_setback_ft"],
           "rear_setback_ft": zone["rear_setback_ft"], "street_side_setback_ft": zone["street_side_setback_ft"]}
    for code in overlays:
        ov = OVERLAYS[code]
        for key in ("max_height_ft", "max_stories", "max_lot_coverage_pct", "max_far"):
            if ov.get(key) is not None:
                eff[key] = min(eff[key], ov[key])
        if ov.get("added_front_setback_ft"):
            eff["front_setback_ft"] += ov["added_front_setback_ft"]
    return eff


def required_setbacks(eff: dict, lot_type: str) -> dict:
    """Corner lots take two front setbacks; through lots front on both streets; flag lots have no street front."""
    front = eff["front_setback_ft"]
    side = eff["side_setback_ft"]
    rear = eff["rear_setback_ft"]
    street_side = eff["street_side_setback_ft"]
    if lot_type == "CORNER":
        return {"front_ft": front, "side_ft": side, "rear_ft": rear, "street_side_ft": max(street_side, side)}
    if lot_type == "THROUGH":
        return {"front_ft": front, "side_ft": side, "rear_ft": front, "street_side_ft": 0.0}
    if lot_type == "FLAG":
        return {"front_ft": side, "side_ft": side, "rear_ft": rear, "street_side_ft": 0.0}
    return {"front_ft": front, "side_ft": side, "rear_ft": rear, "street_side_ft": 0.0}


def pick_use(rng: random.Random, zone_code: str, permission: str) -> str | None:
    options = sorted(u for u, p in USE_TABLE[zone_code].items()
                     if p == permission and not USE_INFO[u]["accessory_only"])
    return rng.choice(options) if options else None


def cost_class(use_class: str) -> str:
    info = USE_INFO[use_class]
    if info["residential"]:
        return "RESIDENTIAL"
    if info["shared_group"] in ("INDUSTRIAL",):
        return "INDUSTRIAL"
    if info["shared_group"] in ("INSTITUTIONAL", "ASSEMBLY"):
        return "INSTITUTIONAL"
    return "COMMERCIAL"


def sprinkler_required(groups_areas: dict, max_occupant_loads: dict, stories: int, height_ft: float,
                       total_area: float) -> tuple:
    """IBC 903.2 thresholds by occupancy group, plus 903.2.11.3 for tall Group R buildings."""
    reasons = []
    for group in sorted(groups_areas):
        rule = EGRESS_BY_GROUP[group]["sprinkler"]
        area = groups_areas[group]
        if rule["all"]:
            reasons.append(f"IBC 903.2.8: Group {group} requires an automatic sprinkler system throughout")
            continue
        if rule["fire_area_sf"] is not None and area > rule["fire_area_sf"]:
            reasons.append(f"IBC 903.2: Group {group} fire area {int(area)} sf exceeds {rule['fire_area_sf']} sf")
        if rule["occupant_load"] is not None and max_occupant_loads.get(group, 0) >= rule["occupant_load"]:
            reasons.append(f"IBC 903.2: Group {group} occupant load {max_occupant_loads.get(group, 0)} "
                           f"is at or above {rule['occupant_load']}")
        if rule["stories_above"] is not None and stories > rule["stories_above"]:
            reasons.append(f"IBC 903.2: Group {group} occupies more than {rule['stories_above']} stories")
        if rule["combined_area_sf"] is not None and total_area > rule["combined_area_sf"]:
            reasons.append(f"IBC 903.2: combined Group {group} area {int(total_area)} sf exceeds "
                           f"{rule['combined_area_sf']} sf")
    if height_ft > 55 and any(g.startswith("R-") and g != "R-3" for g in groups_areas):
        reasons.append("IBC 903.2.11.3: Group R building over 55 feet in height")
    return bool(reasons), reasons


def build_application(rng: random.Random, index: int, today: date, scenario: str) -> dict:
    expected: list[str] = []
    work_type = rng.choice(SCENARIO_WORK_TYPES[scenario])

    # ----- zone, overlays and use -----------------------------------------
    zone_row = rng.choice(ZONES)
    zone = {"zone_code": zone_row[0], "min_lot_area_sf": zone_row[2], "min_lot_width_ft": zone_row[3],
            "front_setback_ft": zone_row[4], "side_setback_ft": zone_row[5], "rear_setback_ft": zone_row[6],
            "street_side_setback_ft": zone_row[7], "max_lot_coverage_pct": zone_row[8], "max_far": zone_row[9],
            "max_height_ft": zone_row[10], "max_stories": zone_row[11], "daylight_plane_start_ft": zone_row[12],
            "daylight_plane_slope": zone_row[13]}
    overlays: list[str] = []
    if scenario == "HISTORIC_OVERLAY_REVIEW":
        overlays.append("HISTORIC")
        expected.append("HISTORIC_REVIEW_REQUIRED")
    if scenario == "FLOOD_SUBSTANTIAL_IMPROVEMENT":
        overlays.append("FLOOD")
    elif rng.random() < 0.12:
        overlays.append("FLOOD")
    if rng.random() < 0.08:
        overlays.append("AIRPORT")
    if rng.random() < 0.06:
        overlays.append("COASTAL")

    if scenario == "PROHIBITED_USE":
        banned = sorted(u for u in USE_INFO if u not in USE_TABLE[zone["zone_code"]]
                        and not USE_INFO[u]["accessory_only"])
        use_class = rng.choice(banned)
        expected.append("USE_PROHIBITED")
    elif scenario == "CONDITIONAL_USE_REQUIRED":
        use_class = pick_use(rng, zone["zone_code"], "CONDITIONAL")
        if use_class is None:
            use_class = pick_use(rng, zone["zone_code"], "PERMITTED")
        else:
            expected.append("CONDITIONAL_USE_REQUIRED")
    else:
        use_class = pick_use(rng, zone["zone_code"], "PERMITTED")
    if use_class is None:
        use_class = "OFFICE"
    info = USE_INFO[use_class]

    eff = effective_standards(zone, overlays)

    # ----- the lot ---------------------------------------------------------
    lot_type = rng.choices(LOT_TYPES, weights=[62, 22, 8, 8], k=1)[0]
    width = round(zone["min_lot_width_ft"] * rng.uniform(1.08, 1.55), 1)
    depth = round(zone["min_lot_area_sf"] / zone["min_lot_width_ft"] * rng.uniform(1.15, 1.70), 1)
    pole_area = 0
    if lot_type == "FLAG":
        pole_area = int(round(20 * rng.uniform(60, 140)))
    lot_area = int(round(width * depth)) + pole_area
    net_lot_area = lot_area - pole_area
    req_sb = required_setbacks(eff, lot_type)
    slack = {k: round(rng.uniform(0.5, 4.0), 1) for k in ("front_ft", "side_ft", "rear_ft", "street_side_ft")}
    proposed_sb = {k: round(req_sb[k] + slack[k], 1) for k in req_sb}

    # ----- massing inside the envelope -------------------------------------
    stories = rng.randint(1, eff["max_stories"])
    floor_to_floor = 10.0 if info["residential"] else (16.0 if info["shared_group"] == "INDUSTRIAL" else 13.0)
    height = round(stories * floor_to_floor + (8.0 if info["residential"] and stories <= 2 else 3.0), 1)
    while height > eff["max_height_ft"] and stories > 1:
        stories -= 1
        height = round(stories * floor_to_floor + (8.0 if info["residential"] and stories <= 2 else 3.0), 1)
    height = min(height, eff["max_height_ft"] - 0.5)
    # Daylight plane (sky exposure plane): every foot above the start height
    # buys additional side setback at the published slope.
    needed_side = daylight_plane_setback(req_sb["side_ft"], height, zone["daylight_plane_start_ft"],
                                         zone["daylight_plane_slope"])
    if proposed_sb["side_ft"] < needed_side:
        proposed_sb["side_ft"] = round(needed_side + rng.uniform(0.3, 2.0), 1)
    if lot_type == "CORNER" and proposed_sb["street_side_ft"] < needed_side:
        proposed_sb["street_side_ft"] = round(needed_side + rng.uniform(0.3, 2.0), 1)

    side_total = proposed_sb["side_ft"] * 2 if lot_type != "CORNER" else \
        proposed_sb["side_ft"] + proposed_sb["street_side_ft"]
    buildable_w = max(8.0, width - side_total)
    buildable_d = max(8.0, depth - proposed_sb["front_ft"] - proposed_sb["rear_ft"])
    coverage_cap = eff["max_lot_coverage_pct"] / 100.0 * net_lot_area
    far_cap_area = eff["max_far"] * net_lot_area
    footprint = int(min(buildable_w * buildable_d, coverage_cap, far_cap_area / stories) * rng.uniform(0.62, 0.90))
    footprint = max(footprint, 320)
    gross_floor_area = footprint * stories
    if gross_floor_area > far_cap_area * 0.97:
        footprint = max(320, int(far_cap_area * 0.88 / stories))
        gross_floor_area = footprint * stories

    # ----- floors, units and uses -----------------------------------------
    ground_use = use_class
    if zone["zone_code"] == "MU-1" and info["residential"] and stories >= 2 and rng.random() < 0.9:
        ground_use = rng.choice(["RETAIL_STORE", "OFFICE", "RESTAURANT"])
    floors = []
    for level in range(1, stories + 1):
        floors.append({"level": level, "use_class": ground_use if level == 1 else use_class,
                       "floor_area_sf": footprint})
    residential_area = sum(f["floor_area_sf"] for f in floors if USE_INFO[f["use_class"]]["residential"])
    nonres = [{"use_class": f["use_class"], "floor_area_sf": f["floor_area_sf"]} for f in floors
              if not USE_INFO[f["use_class"]]["residential"]]
    nonres_area = float(sum(f["floor_area_sf"] for f in nonres))

    unit_mix = []
    if use_class == "SINGLE_FAMILY_DWELLING":
        unit_mix = [{"bedrooms": rng.choice([3, 4]), "units": 1}]
    elif use_class == "TWO_FAMILY_DWELLING":
        unit_mix = [{"bedrooms": rng.choice([2, 3]), "units": 2}]
    elif use_class == "ACCESSORY_DWELLING_UNIT":
        unit_mix = [{"bedrooms": rng.choice([0, 1]), "units": 1}]
    elif use_class == "MULTIFAMILY_DWELLING":
        units = max(3, int(residential_area / rng.uniform(850, 1150)))
        remaining = units
        for bedrooms in (0, 1, 2, 3):
            if bedrooms == 3:
                share = remaining
            else:
                share = int(units * rng.uniform(0.15, 0.35))
                share = min(share, remaining - (3 - bedrooms))
            share = max(0, share)
            remaining -= share
            if share:
                unit_mix.append({"bedrooms": bedrooms, "units": share})
        if remaining > 0:
            unit_mix.append({"bedrooms": 2, "units": remaining})
    total_units = sum(u["units"] for u in unit_mix)

    # ----- parking ---------------------------------------------------------
    transit_ft = int(rng.uniform(200, 4000))
    # A genuinely mixed-use site always asks for the shared-parking study.
    shared_requested = bool(nonres and total_units)
    pk = parking_required(unit_mix, nonres, shared_requested, transit_ft, 1320.0, 15.0)
    stalls = pk["required"] + rng.randint(0, 3)
    ada_applies = any(USE_INFO[f["use_class"]]["group"] != "R-3" for f in floors)
    accessible = ada_accessible_required(stalls) if ada_applies else 0
    van = van_accessible_required(accessible)
    bikes_required = bicycle_required(total_units, nonres_area) if ada_applies or total_units >= 3 else 0
    bikes = bikes_required + rng.randint(0, 3)
    berths_required = loading_required(nonres_area)
    berths = berths_required + (1 if rng.random() < 0.25 else 0)

    # ----- egress ----------------------------------------------------------
    sprinklered = False
    groups_areas: dict[str, float] = {}
    max_loads: dict[str, int] = {}
    for floor in floors:
        fuse = USE_INFO[floor["use_class"]]
        groups_areas[fuse["group"]] = groups_areas.get(fuse["group"], 0.0) + floor["floor_area_sf"]
        load = occupant_load(floor["floor_area_sf"], fuse["olf"], fuse["basis"])
        max_loads[fuse["group"]] = max(max_loads.get(fuse["group"], 0), load)
    needs_sprinkler, _ = sprinkler_required(groups_areas, max_loads, stories, height, float(gross_floor_area))
    sprinklered = needs_sprinkler or rng.random() < 0.3
    voice_alarm = sprinklered and rng.random() < 0.9
    f_stair, f_other = egress_width_factors(sprinklered, voice_alarm)
    for floor in floors:
        fuse = USE_INFO[floor["use_class"]]
        rules = EGRESS_BY_GROUP[fuse["group"]]
        load = occupant_load(floor["floor_area_sf"], fuse["olf"], fuse["basis"])
        need_exits = exits_required(load, rules["single_exit_max_occupants"])
        floor["exits_provided"] = need_exits + (1 if rng.random() < 0.35 else 0)
        min_w = min_component_width(load)
        stair_need = max(min_w, load * f_stair) if floor["level"] >= 2 else 0.0
        other_need = max(min_w, load * f_other)
        floor["stairway_width_inches"] = round(stair_need * rng.uniform(1.08, 1.4) + 2, 1) if stair_need else 0.0
        floor["other_egress_width_inches"] = round(other_need * rng.uniform(1.08, 1.4) + 2, 1)
        cp_limit = rules["common_path_sprinklered_ft"] if sprinklered else rules["common_path_ft"]
        de_limit = rules["dead_end_sprinklered_ft"] if sprinklered else rules["dead_end_ft"]
        floor["common_path_of_travel_ft"] = round(cp_limit * rng.uniform(0.25, 0.80), 1)
        floor["dead_end_corridor_ft"] = round(de_limit * rng.uniform(0.0, 0.70), 1)
        floor["occupant_load_declared"] = load

    # ----- valuation and the existing structure ----------------------------
    unit_cost = COST_PER_SF[cost_class(use_class)] * rng.uniform(0.86, 1.18)
    existing = None
    if work_type == "NEW_CONSTRUCTION":
        valuation = gross_floor_area * unit_cost
    elif work_type == "ADDITION":
        ratio = rng.uniform(0.58, 0.82)
        existing_gfa = max(400, int(gross_floor_area * ratio))
        existing = {"year_built": rng.randint(1920, 2015), "gross_floor_area_sf": existing_gfa,
                    "footprint_sf": max(300, int(footprint * rng.uniform(0.6, 0.95))),
                    "height_ft": round(min(height, height * rng.uniform(0.6, 1.0)), 1),
                    "stories": max(1, stories - (1 if stories > 1 and rng.random() < 0.5 else 0)),
                    "front_setback_ft": proposed_sb["front_ft"], "side_setback_ft": proposed_sb["side_ft"],
                    "rear_setback_ft": proposed_sb["rear_ft"],
                    "street_side_setback_ft": proposed_sb["street_side_ft"], "to_be_demolished": False}
        valuation = (gross_floor_area - existing_gfa) * unit_cost
    elif work_type == "ACCESSORY_STRUCTURE":
        accessory_area = max(200, int(footprint * rng.uniform(0.08, 0.2)))
        existing = {"year_built": rng.randint(1920, 2015), "gross_floor_area_sf": gross_floor_area - accessory_area,
                    "footprint_sf": max(300, footprint - accessory_area),
                    "height_ft": height, "stories": stories,
                    "front_setback_ft": proposed_sb["front_ft"], "side_setback_ft": proposed_sb["side_ft"],
                    "rear_setback_ft": proposed_sb["rear_ft"],
                    "street_side_setback_ft": proposed_sb["street_side_ft"], "to_be_demolished": False}
        valuation = accessory_area * unit_cost * 0.55
    elif work_type == "DEMOLITION":
        existing = {"year_built": rng.randint(1920, 2000), "gross_floor_area_sf": gross_floor_area,
                    "footprint_sf": footprint, "height_ft": height, "stories": stories,
                    "front_setback_ft": proposed_sb["front_ft"], "side_setback_ft": proposed_sb["side_ft"],
                    "rear_setback_ft": proposed_sb["rear_ft"],
                    "street_side_setback_ft": proposed_sb["street_side_ft"], "to_be_demolished": True}
        valuation = footprint * rng.uniform(9, 18)
    else:  # ALTERATION, CHANGE_OF_USE
        existing = {"year_built": rng.randint(1920, 2015), "gross_floor_area_sf": gross_floor_area,
                    "footprint_sf": footprint, "height_ft": height, "stories": stories,
                    "front_setback_ft": proposed_sb["front_ft"], "side_setback_ft": proposed_sb["side_ft"],
                    "rear_setback_ft": proposed_sb["rear_ft"],
                    "street_side_setback_ft": proposed_sb["street_side_ft"], "to_be_demolished": False}
        valuation = gross_floor_area * unit_cost * rng.uniform(0.18, 0.45)
    valuation = max(1500.0, valuation)
    if existing is not None:
        existing["market_value"] = str(dec(existing["gross_floor_area_sf"] * unit_cost * rng.uniform(1.4, 2.6)))
        existing["prior_improvements_5yr_value"] = str(dec(valuation * rng.uniform(0.0, 0.12)))

    if work_type == "DEMOLITION":
        floors = []
        footprint = 0
        gross_floor_area = 0
        height = 0.0
        stories = 0
        unit_mix = []
        total_units = 0
        nonres = []
        nonres_area = 0.0
        stalls = accessible = van = bikes = berths = 0
        sprinklered = False
        voice_alarm = False
        proposed_sb = {k: 0.0 for k in proposed_sb}
        pk = {"required": 0}

    # ----- flood -----------------------------------------------------------
    flood = {"in_sfha": "FLOOD" in overlays, "flood_zone": "X", "base_flood_elevation_ft": None,
             "lowest_floor_elevation_proposed_ft": None, "existing_lowest_floor_elevation_ft": None}
    if "FLOOD" in overlays:
        flood["flood_zone"] = rng.choice(["AE", "AE", "AE", "AO", "VE"])
        bfe = round(rng.uniform(7.0, 19.0), 1)
        flood["base_flood_elevation_ft"] = bfe
        flood["existing_lowest_floor_elevation_ft"] = round(bfe + rng.uniform(-2.5, 1.0), 1)
        flood["lowest_floor_elevation_proposed_ft"] = round(bfe + FLOOD_FREEBOARD_FT + rng.uniform(0.3, 3.0), 1)
        if existing is not None:
            existing["market_value"] = str(dec(valuation * rng.uniform(2.6, 6.0)))

    # ----- intake ----------------------------------------------------------
    impervious = int(footprint * rng.uniform(1.25, 2.1)) if footprint else int(rng.uniform(0, 400))
    impervious_increase = impervious if work_type == "NEW_CONSTRUCTION" else int(impervious * rng.uniform(0.0, 0.5))

    record = {
        "application_id": f"APP-2026-{index + 1:05d}",
        "parcel_id": f"PRC-{rng.randint(10000, 99999)}",
        "site_address": f"{rng.randint(100, 4999)} {rng.choice(STREETS)} {rng.choice(SUFFIXES)}",
        "received_date": today.isoformat(),
        "applicant_type": rng.choice(APPLICANT_TYPES),
        "applicant_name": rng.choice(FIRM_NAMES),
        "status": "UNDER_REVIEW",
        "work_type": work_type,
        "primary_use_class": use_class,
        "zone_code": zone["zone_code"],
        "overlays": overlays,
        "site": {"lot_area_sf": lot_area, "lot_width_ft": width, "lot_depth_ft": depth, "lot_type": lot_type,
                 "flag_pole_area_sf": pole_area, "street_frontage_ft": width if lot_type != "FLAG" else 20.0,
                 "distance_to_runway_end_ft": int(rng.uniform(2600, 9000)) if "AIRPORT" in overlays else None,
                 "distance_to_shoreline_ft": round(rng.uniform(70, 400), 1) if "COASTAL" in overlays else None,
                 "transit_stop_distance_ft": transit_ft},
        "existing_structure": existing,
        "proposal": {
            "gross_floor_area_sf": gross_floor_area, "footprint_sf": footprint, "height_ft": height,
            "stories": stories, "front_setback_ft": proposed_sb["front_ft"],
            "side_setback_ft": proposed_sb["side_ft"], "rear_setback_ft": proposed_sb["rear_ft"],
            "street_side_setback_ft": proposed_sb["street_side_ft"],
            "impervious_area_sf": impervious, "impervious_increase_sf": impervious_increase,
            "construction_valuation": str(dec(valuation)), "dwelling_units": unit_mix, "floors": floors,
            "sprinkler_system_proposed": sprinklered, "fire_alarm_voice_evacuation": voice_alarm,
            "parking_stalls_proposed": stalls, "accessible_stalls_proposed": accessible,
            "van_accessible_stalls_proposed": van, "bicycle_spaces_proposed": bikes,
            "loading_berths_proposed": berths, "shared_parking_requested": shared_requested,
        },
        "flood": flood,
        "submitted_documents": [],
        "review_disciplines_cleared": [],
        "rfi_log": [],
        "synthetic_scenario": scenario,
        "synthetic_expected_findings": expected,
    }

    # ----- inject the seeded defect ----------------------------------------
    inject_defect(rng, record, scenario, zone, eff, req_sb, pk, expected)

    # ----- documents, disciplines and the review clock ---------------------
    finish_intake(rng, record, scenario, zone, expected, today)
    record["synthetic_expected_findings"] = sorted(set(expected))
    return record


def refresh_derived(rng: random.Random, record: dict) -> None:
    """Re-derive egress sizing and parking counts after a massing change.

    A seeded massing defect changes floor areas, which changes occupant loads and the
    parking demand. Without this pass the record would also fail egress and parking,
    and the ground truth would no longer name the one defect that was seeded.
    """
    prop = record["proposal"]
    if not prop["floors"]:
        return
    f_stair, f_other = egress_width_factors(prop["sprinkler_system_proposed"],
                                            prop["fire_alarm_voice_evacuation"])
    for floor in prop["floors"]:
        fuse = USE_INFO[floor["use_class"]]
        rules = EGRESS_BY_GROUP[fuse["group"]]
        load = occupant_load(floor["floor_area_sf"], fuse["olf"], fuse["basis"])
        min_w = min_component_width(load)
        floor["exits_provided"] = max(floor["exits_provided"],
                                      exits_required(load, rules["single_exit_max_occupants"]))
        stair_need = max(min_w, load * f_stair) if floor["level"] >= 2 else 0.0
        other_need = max(min_w, load * f_other)
        floor["stairway_width_inches"] = round(stair_need * 1.15 + 2, 1) if stair_need else 0.0
        floor["other_egress_width_inches"] = round(other_need * 1.15 + 2, 1)
        cp_limit = rules["common_path_sprinklered_ft"] if prop["sprinkler_system_proposed"] \
            else rules["common_path_ft"]
        de_limit = rules["dead_end_sprinklered_ft"] if prop["sprinkler_system_proposed"] \
            else rules["dead_end_ft"]
        floor["common_path_of_travel_ft"] = min(floor["common_path_of_travel_ft"], round(cp_limit * 0.7, 1))
        floor["dead_end_corridor_ft"] = min(floor["dead_end_corridor_ft"], round(de_limit * 0.6, 1))
        floor["occupant_load_declared"] = load
    nonres = [{"use_class": f["use_class"], "floor_area_sf": f["floor_area_sf"]} for f in prop["floors"]
              if not USE_INFO[f["use_class"]]["residential"]]
    nonres_area = float(sum(f["floor_area_sf"] for f in nonres))
    total_units = sum(u["units"] for u in prop["dwelling_units"])
    pk = parking_required(prop["dwelling_units"], nonres, prop["shared_parking_requested"],
                          record["site"]["transit_stop_distance_ft"], 1320.0, 15.0)
    prop["parking_stalls_proposed"] = pk["required"] + rng.randint(0, 3)
    ada_applies = any(USE_INFO[f["use_class"]]["group"] != "R-3" for f in prop["floors"])
    prop["accessible_stalls_proposed"] = ada_accessible_required(prop["parking_stalls_proposed"]) \
        if ada_applies else 0
    prop["van_accessible_stalls_proposed"] = van_accessible_required(prop["accessible_stalls_proposed"])
    bikes_required = bicycle_required(total_units, nonres_area) if ada_applies or total_units >= 3 else 0
    prop["bicycle_spaces_proposed"] = bikes_required + rng.randint(0, 3)
    prop["loading_berths_proposed"] = loading_required(nonres_area) + (1 if rng.random() < 0.25 else 0)


def inject_defect(rng: random.Random, record: dict, scenario: str, zone: dict, eff: dict, req_sb: dict,
                  pk: dict, expected: list) -> None:
    prop = record["proposal"]
    site = record["site"]
    net_area = site["lot_area_sf"] - site["flag_pole_area_sf"]
    if scenario == "SETBACK_ENCROACHMENT":
        which = rng.choice(["front", "side", "rear"] + (["street_side"] if site["lot_type"] == "CORNER" else []))
        key = f"{which}_setback_ft"
        required = req_sb[f"{which}_ft"]
        if required <= 0:
            which, key, required = "rear", "rear_setback_ft", req_sb["rear_ft"]
        prop[key] = round(max(0.0, required - rng.uniform(1.5, min(required * 0.7, 9.0) or 1.5)), 1)
        expected.append(f"{which.upper()}_SETBACK_ENCROACHMENT")
        if which == "side":
            dp = daylight_plane_setback(req_sb["side_ft"], prop["height_ft"], zone["daylight_plane_start_ft"],
                                        zone["daylight_plane_slope"])
            if prop["side_setback_ft"] < dp:
                expected.append("DAYLIGHT_PLANE_ENCROACHMENT")
    elif scenario == "FAR_EXCEEDED":
        target = eff["max_far"] * rng.uniform(1.12, 1.55)
        prop["gross_floor_area_sf"] = int(target * net_area)
        stories = max(1, prop["stories"])
        per_floor = max(200, prop["gross_floor_area_sf"] // stories)
        prop["gross_floor_area_sf"] = per_floor * stories
        for floor in prop["floors"]:
            floor["floor_area_sf"] = per_floor
        prop["footprint_sf"] = max(prop["footprint_sf"], per_floor)
        expected.append("FAR_EXCEEDED")
        if prop["footprint_sf"] / net_area * 100.0 > eff["max_lot_coverage_pct"]:
            expected.append("LOT_COVERAGE_EXCEEDED")
        refresh_derived(rng, record)
    elif scenario == "HEIGHT_EXCEEDED":
        prop["height_ft"] = round(eff["max_height_ft"] * rng.uniform(1.10, 1.45), 1)
        expected.append("HEIGHT_EXCEEDED")
        dp = daylight_plane_setback(req_sb["side_ft"], prop["height_ft"], zone["daylight_plane_start_ft"],
                                    zone["daylight_plane_slope"])
        if prop["side_setback_ft"] < dp:
            expected.append("DAYLIGHT_PLANE_ENCROACHMENT")
        runway = record["site"]["distance_to_runway_end_ft"]
        if runway is not None and prop["height_ft"] > runway / AIRPORT_APPROACH_SLOPE:
            expected.append("AIRPORT_HEIGHT_EXCEEDED")
        if rng.random() < 0.5:
            target_stories = max(eff["max_stories"] + 1, prop["stories"] + 1)
            expected.append("STORIES_EXCEEDED")
            # Stack copies of the top floor until the storey count matches the declared height.
            while len(prop["floors"]) < target_stories:
                top = prop["floors"][-1]
                prop["floors"].append({"level": len(prop["floors"]) + 1, "use_class": top["use_class"],
                                       "floor_area_sf": top["floor_area_sf"],
                                       "exits_provided": top["exits_provided"],
                                       "stairway_width_inches": top["stairway_width_inches"],
                                       "other_egress_width_inches": top["other_egress_width_inches"],
                                       "common_path_of_travel_ft": top["common_path_of_travel_ft"],
                                       "dead_end_corridor_ft": top["dead_end_corridor_ft"],
                                       "occupant_load_declared": top["occupant_load_declared"]})
            prop["stories"] = len(prop["floors"])
            prop["gross_floor_area_sf"] = sum(f["floor_area_sf"] for f in prop["floors"])
            if prop["gross_floor_area_sf"] / net_area > eff["max_far"]:
                expected.append("FAR_EXCEEDED")
        refresh_derived(rng, record)
    elif scenario == "COVERAGE_EXCEEDED":
        target = eff["max_lot_coverage_pct"] * rng.uniform(1.10, 1.45) / 100.0
        prop["footprint_sf"] = int(target * net_area)
        prop["floors"][0]["floor_area_sf"] = prop["footprint_sf"]
        prop["gross_floor_area_sf"] = sum(f["floor_area_sf"] for f in prop["floors"])
        expected.append("LOT_COVERAGE_EXCEEDED")
        if prop["gross_floor_area_sf"] / net_area > eff["max_far"]:
            expected.append("FAR_EXCEEDED")
        refresh_derived(rng, record)
    elif scenario == "PARKING_SHORTFALL":
        required = pk["required"]
        if required <= 1:
            prop["parking_stalls_proposed"] = 0
            expected.append("PARKING_SHORTFALL") if required >= 1 else None
        else:
            prop["parking_stalls_proposed"] = max(0, required - max(1, int(required * rng.uniform(0.2, 0.6))))
            expected.append("PARKING_SHORTFALL")
        ada_applies = any(USE_INFO[f["use_class"]]["group"] != "R-3" for f in prop["floors"])
        prop["accessible_stalls_proposed"] = ada_accessible_required(prop["parking_stalls_proposed"]) \
            if ada_applies else 0
        prop["van_accessible_stalls_proposed"] = van_accessible_required(prop["accessible_stalls_proposed"])
        if rng.random() < 0.3 and prop["accessible_stalls_proposed"] > 0:
            prop["accessible_stalls_proposed"] -= 1
            prop["van_accessible_stalls_proposed"] = min(prop["van_accessible_stalls_proposed"],
                                                         prop["accessible_stalls_proposed"])
            expected.append("ACCESSIBLE_PARKING_SHORTFALL")
    elif scenario == "NONCONFORMING_EXPANSION":
        existing = record["existing_structure"]
        existing["year_built"] = rng.randint(1912, ORDINANCE_YEAR - 3)
        deficit = rng.uniform(0.35, 0.65)
        # Pick a yard the district actually requires: a commercial flag lot can have a zero
        # side and front yard, and there is nothing to be nonconforming to.
        which = next((name for name in ("side", "front", "rear", "street_side")
                      if req_sb[f"{name}_ft"] > 1.0), None)
        if which is None:
            record["synthetic_scenario"] = "CLEAN"
            return
        required = req_sb[f"{which}_ft"]
        nonconforming = round(max(0.5, required * (1 - deficit)), 1)
        existing[f"{which}_setback_ft"] = nonconforming
        prop[f"{which}_setback_ft"] = nonconforming
        expected.append(f"{which.upper()}_SETBACK_ENCROACHMENT")
        if which == "side":
            dp = daylight_plane_setback(req_sb["side_ft"], prop["height_ft"], zone["daylight_plane_start_ft"],
                                        zone["daylight_plane_slope"])
            if nonconforming < dp:
                expected.append("DAYLIGHT_PLANE_ENCROACHMENT")
        existing["gross_floor_area_sf"] = max(400, int(prop["gross_floor_area_sf"]
                                                       / rng.uniform(1.35, 1.95)))
        existing["market_value"] = str(dec(existing["gross_floor_area_sf"] * rng.uniform(220, 420)))
        expected.append("NONCONFORMING_EXPANSION_EXCEEDED")
    elif scenario == "FLOOD_SUBSTANTIAL_IMPROVEMENT":
        existing = record["existing_structure"]
        flood = record["flood"]
        valuation = Decimal(prop["construction_valuation"])
        existing["market_value"] = str(dec(valuation / Decimal(str(rng.uniform(0.58, 1.3)))))
        existing["prior_improvements_5yr_value"] = str(dec(valuation * Decimal(str(rng.uniform(0.0, 0.08)))))
        bfe = flood["base_flood_elevation_ft"]
        flood["lowest_floor_elevation_proposed_ft"] = round(bfe + FLOOD_FREEBOARD_FT - rng.uniform(0.6, 4.0), 1)
        expected.append("SUBSTANTIAL_IMPROVEMENT_TRIGGERED")
        expected.append("FLOOD_ELEVATION_DEFICIENT")
    elif scenario == "EGRESS_DEFICIENT":
        floor = rng.choice(prop["floors"])
        fuse = USE_INFO[floor["use_class"]]
        rules = EGRESS_BY_GROUP[fuse["group"]]
        load = occupant_load(floor["floor_area_sf"], fuse["olf"], fuse["basis"])
        need = exits_required(load, rules["single_exit_max_occupants"])
        mode = rng.choice(["EXITS", "WIDTH", "COMMON_PATH", "DEAD_END"])
        if mode == "EXITS" and need > 1:
            floor["exits_provided"] = need - 1
            expected.append("EXITS_INSUFFICIENT")
        else:
            if mode == "EXITS":
                mode = "WIDTH"
            if mode == "WIDTH":
                f_stair, f_other = egress_width_factors(prop["sprinkler_system_proposed"],
                                                        prop["fire_alarm_voice_evacuation"])
                min_w = min_component_width(load)
                other_need = max(min_w, load * f_other)
                floor["other_egress_width_inches"] = round(other_need * rng.uniform(0.45, 0.85), 1)
                expected.append("EGRESS_WIDTH_DEFICIENT")
            elif mode == "COMMON_PATH":
                limit = rules["common_path_sprinklered_ft"] if prop["sprinkler_system_proposed"] \
                    else rules["common_path_ft"]
                floor["common_path_of_travel_ft"] = round(limit * rng.uniform(1.15, 1.8), 1)
                expected.append("COMMON_PATH_EXCEEDED")
            else:
                limit = rules["dead_end_sprinklered_ft"] if prop["sprinkler_system_proposed"] \
                    else rules["dead_end_ft"]
                floor["dead_end_corridor_ft"] = round(limit * rng.uniform(1.2, 2.2), 1)
                expected.append("DEAD_END_EXCEEDED")
    elif scenario == "CLEAN" and record["existing_structure"] is not None and rng.random() < 0.3:
        # A legally nonconforming structure expanded within the threshold keeps its protection.
        existing = record["existing_structure"]
        if req_sb["side_ft"] > 1.0 and record["work_type"] in ("ADDITION", "ALTERATION", "ACCESSORY_STRUCTURE"):
            nonconforming_side = round(max(0.5, req_sb["side_ft"] * rng.uniform(0.45, 0.8)), 1)
            existing["year_built"] = rng.randint(1912, ORDINANCE_YEAR - 3)
            existing["side_setback_ft"] = nonconforming_side
            prop["side_setback_ft"] = nonconforming_side
            existing["gross_floor_area_sf"] = max(400, int(prop["gross_floor_area_sf"] / rng.uniform(1.02, 1.2)))
            existing["market_value"] = str(dec(existing["gross_floor_area_sf"] * rng.uniform(220, 420)))
            record["synthetic_scenario"] = "CLEAN"


def required_document_set(record: dict, sprinkler_needed: bool, max_load: int, parking_need: int) -> list:
    prop = record["proposal"]
    docs = {"SITE_PLAN"}
    work = record["work_type"]
    valuation = float(Decimal(prop["construction_valuation"]))
    if work != "DEMOLITION":
        docs.add("FLOOR_PLANS")
    if work in ("NEW_CONSTRUCTION", "ADDITION", "ACCESSORY_STRUCTURE"):
        docs.update({"ELEVATIONS", "FOUNDATION_PLAN", "SURVEY", "ENERGY_COMPLIANCE"})
    if valuation >= 250000 or prop["stories"] >= 3:
        docs.update({"STRUCTURAL_CALCULATIONS", "GEOTECHNICAL_REPORT"})
    if sprinkler_needed or prop["sprinkler_system_proposed"]:
        docs.add("FIRE_SPRINKLER_PLAN")
    if max_load >= 50:
        docs.add("FIRE_ALARM_PLAN")
    if work == "NEW_CONSTRUCTION" or prop["impervious_increase_sf"] > 2000:
        docs.update({"GRADING_DRAINAGE_PLAN", "STORMWATER_PLAN"})
    if parking_need > 5:
        docs.add("PARKING_PLAN")
    if parking_need >= 50:
        docs.add("TRAFFIC_IMPACT_STUDY")
    if record["flood"]["in_sfha"]:
        docs.add("ELEVATION_CERTIFICATE")
    for code in record["overlays"]:
        for doc in OVERLAYS[code]["required_documents"]:
            if code == "AIRPORT" and prop["height_ft"] < 35:
                continue
            docs.add(doc)
    uses = {f["use_class"] for f in prop["floors"]} | {record["primary_use_class"]}
    if uses & {"RESTAURANT", "BAR_TAVERN", "DAY_CARE", "SCHOOL"}:
        docs.add("HEALTH_DEPARTMENT_CLEARANCE")
    existing = record["existing_structure"]
    if work == "DEMOLITION" and existing is not None and existing["year_built"] < 1990:
        docs.add("ASBESTOS_SURVEY")
    return sorted(docs)


def required_discipline_set(record: dict, sprinkler_needed: bool, max_load: int) -> list:
    prop = record["proposal"]
    out = {"ZONING"}
    if record["work_type"] in ("NEW_CONSTRUCTION", "ADDITION", "ACCESSORY_STRUCTURE") \
            or float(Decimal(prop["construction_valuation"])) >= 250000:
        out.add("STRUCTURAL")
    uses = {f["use_class"] for f in prop["floors"]}
    if sprinkler_needed or prop["sprinkler_system_proposed"] or max_load >= 50 \
            or any(not USE_INFO[u]["residential"] for u in uses):
        out.add("FIRE")
    if record["work_type"] == "NEW_CONSTRUCTION" or prop["impervious_increase_sf"] > 2000 \
            or "COASTAL" in record["overlays"] or record["flood"]["in_sfha"]:
        out.add("PUBLIC_WORKS")
    if (uses | {record["primary_use_class"]}) & {"RESTAURANT", "BAR_TAVERN", "DAY_CARE", "SCHOOL"}:
        out.add("HEALTH")
    if "HISTORIC" in record["overlays"]:
        out.add("HISTORIC")
    return sorted(out)


def finish_intake(rng: random.Random, record: dict, scenario: str, zone: dict, expected: list,
                  today: date) -> None:
    prop = record["proposal"]
    groups_areas: dict[str, float] = {}
    max_loads: dict[str, int] = {}
    max_load = 0
    for floor in prop["floors"]:
        fuse = USE_INFO[floor["use_class"]]
        groups_areas[fuse["group"]] = groups_areas.get(fuse["group"], 0.0) + floor["floor_area_sf"]
        load = occupant_load(floor["floor_area_sf"], fuse["olf"], fuse["basis"])
        max_loads[fuse["group"]] = max(max_loads.get(fuse["group"], 0), load)
        max_load = max(max_load, load)
    sprinkler_needed, _ = sprinkler_required(groups_areas, max_loads, prop["stories"], prop["height_ft"],
                                             float(prop["gross_floor_area_sf"]))
    if sprinkler_needed and not prop["sprinkler_system_proposed"]:
        prop["sprinkler_system_proposed"] = True
        prop["fire_alarm_voice_evacuation"] = True
    nonres = [{"use_class": f["use_class"], "floor_area_sf": f["floor_area_sf"]} for f in prop["floors"]
              if not USE_INFO[f["use_class"]]["residential"]]
    pk = parking_required(prop["dwelling_units"], nonres, prop["shared_parking_requested"],
                          record["site"]["transit_stop_distance_ft"], 1320.0, 15.0)

    docs = required_document_set(record, sprinkler_needed, max_load, pk["required"])
    disciplines = required_discipline_set(record, sprinkler_needed, max_load)
    submitted = list(docs)
    if scenario == "INCOMPLETE_APPLICATION" and docs:
        drop = rng.sample(docs, k=min(len(docs), rng.randint(1, 3)))
        submitted = [d for d in docs if d not in drop]
        expected.append("APPLICATION_INCOMPLETE")
    extra = [d for d in DOCUMENT_CODES if d not in submitted]
    if extra and rng.random() < 0.25:
        submitted.append(rng.choice(extra))
    record["submitted_documents"] = sorted(set(submitted))

    cleared = list(disciplines)
    if scenario == "INCOMPLETE_APPLICATION" and rng.random() < 0.5 and len(cleared) > 1:
        cleared = rng.sample(cleared, k=len(cleared) - 1)
    elif rng.random() < 0.18 and len(cleared) > 1:
        cleared = rng.sample(cleared, k=len(cleared) - 1)
    record["review_disciplines_cleared"] = sorted(cleared)

    statutory = STATUTORY_REVIEW_DAYS[record["work_type"]]
    roll = rng.random()
    if roll < 0.12:
        age = statutory + rng.randint(6, 45)
    elif roll < 0.3:
        age = max(1, statutory - rng.randint(0, 6))
    else:
        age = max(1, int(statutory * rng.uniform(0.08, 0.7)))
    received = today - timedelta(days=age)
    record["received_date"] = received.isoformat()
    rfis = []
    if rng.random() < 0.35 and age > 8:
        issued = received + timedelta(days=rng.randint(3, max(4, age // 2)))
        if rng.random() < 0.7:
            responded = issued + timedelta(days=rng.randint(2, 25))
            if responded > today:
                responded = None
        else:
            responded = None
        rfis.append({"rfi_id": f"RFI-{rng.randint(1000, 9999)}", "issued_date": issued.isoformat(),
                     "responded_date": responded.isoformat() if responded else None,
                     "subject": rng.choice(["Missing dimensioned site plan", "Clarify occupant load calculation",
                                            "Provide stormwater detention sizing", "Confirm property line survey",
                                            "Clarify parking stall dimensions"])})
        record["status"] = "RFI_ISSUED" if responded is None else "RESUBMITTED"
    elif age <= 3:
        record["status"] = "RECEIVED"
    record["rfi_log"] = rfis


# --------------------------------------------------------------------------- #
# Payload assembly                                                            #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    scenarios = scenario_list(count)
    rng.shuffle(scenarios)
    applications = [build_application(rng, i, today, scenarios[i]) for i in range(count)]
    districts = []
    for row in ZONES:
        districts.append({
            "zone_code": row[0], "name": row[1], "min_lot_area_sf": row[2], "min_lot_width_ft": row[3],
            "front_setback_ft": row[4], "side_setback_ft": row[5], "rear_setback_ft": row[6],
            "street_side_setback_ft": row[7], "max_lot_coverage_pct": row[8], "max_far": row[9],
            "max_height_ft": row[10], "max_stories": row[11], "daylight_plane_start_ft": row[12],
            "daylight_plane_slope": row[13], "use_table": dict(sorted(USE_TABLE[row[0]].items())),
        })
    use_classes = [{"use_class": u[0], "name": u[1], "occupancy_group": u[2], "occupant_load_factor": u[3],
                    "occupant_load_basis": u[4], "parking_per_1000_sf": u[5], "shared_parking_group": u[6],
                    "residential": u[7], "accessory_only": u[8]} for u in USES]
    return {
        "jurisdiction": {
            "name": "City of Harbor Ridge", "state": "State of Westmarch",
            "ordinance_effective_year": ORDINANCE_YEAR,
            "building_code_edition": "2021 International Building Code, as locally amended",
            "nonconforming_expansion_threshold_pct": NONCONFORMING_EXPANSION_THRESHOLD_PCT,
            "substantial_improvement_ratio": SUBSTANTIAL_IMPROVEMENT_RATIO,
            "flood_freeboard_ft": FLOOD_FREEBOARD_FT,
            "statutory_review_days": dict(sorted(STATUTORY_REVIEW_DAYS.items())),
            "shot_clock_at_risk_days": 7, "appeal_period_days": 14, "permit_expiration_days": 180,
            "structural_review_valuation": "250000.00", "impervious_review_threshold_sf": 2000,
            "airport_approach_slope_ratio": AIRPORT_APPROACH_SLOPE,
            "review_disciplines": list(DISCIPLINES),
            "as_of_date": today.isoformat(),
        },
        "zoning_districts": districts,
        "overlay_districts": [OVERLAYS[k] for k in sorted(OVERLAYS)],
        "use_classes": use_classes,
        "parking_standards": {
            "residential_stalls_by_bedrooms": dict(PARKING_BY_BEDROOMS),
            "guest_stalls_per_unit": 0.15, "guest_minimum_units": 4,
            "ada_accessible_table_208_2": [{"up_to_total_stalls": t, "accessible_required": r} for t, r in ADA_TABLE],
            "ada_percentage_above_500": 2.0, "ada_van_ratio": 6,
            "bicycle_per_dwelling_unit": 0.5, "bicycle_per_1000_sf_nonresidential": 0.2, "bicycle_minimum": 2,
            "loading_thresholds_sf": [10000, 40000, 100000],
            "transit_proximity_ft": 1320, "transit_reduction_pct": 15.0,
            "shared_parking_periods": list(SHARED_PERIODS),
            "shared_parking_peak_factors": {k: dict(v) for k, v in sorted(SHARED_PEAK.items())},
        },
        "egress_standards": {
            "net_area_factor": NET_AREA_FACTOR,
            "capacity_factor_stairway_in_per_occupant": 0.3,
            "capacity_factor_other_in_per_occupant": 0.2,
            "capacity_factor_stairway_sprinklered_in_per_occupant": 0.2,
            "capacity_factor_other_sprinklered_in_per_occupant": 0.15,
            "minimum_component_width_in": 44.0, "minimum_component_width_small_in": 36.0,
            "small_occupant_load": 50,
            "by_occupancy_group": {k: dict(v) for k, v in sorted(EGRESS_BY_GROUP.items())},
        },
        "fee_schedule": {
            "currency": "USD", "brackets": FEE_BRACKETS, "plan_review_pct": 65.0,
            "impact_fee_per_dwelling_unit": {"school": "2100.00", "park": "1450.00", "transportation": "2800.00"},
            "impact_fee_per_1000_sf_nonresidential": {"transportation": "1200.00", "fire": "180.00"},
            "state_surcharge_pct": 1.0, "state_surcharge_minimum": "5.00",
        },
        "document_catalog": [{"document_code": c, "name": n} for c, n in DOCUMENTS],
        "permit_applications": applications,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, non-negative amounts, coherent floors."""
    zones = {z["zone_code"] for z in body["zoning_districts"]}
    overlays = {o["overlay_code"] for o in body["overlay_districts"]}
    uses = {u["use_class"] for u in body["use_classes"]}
    docs = {d["document_code"] for d in body["document_catalog"]}
    seen = set()
    for app in body["permit_applications"]:
        aid = app["application_id"]
        if aid in seen:
            raise AssertionError(f"duplicate application {aid}")
        seen.add(aid)
        if app["zone_code"] not in zones:
            raise AssertionError(f"{aid}: unknown zone {app['zone_code']}")
        if any(o not in overlays for o in app["overlays"]):
            raise AssertionError(f"{aid}: unknown overlay")
        if app["primary_use_class"] not in uses:
            raise AssertionError(f"{aid}: unknown use class")
        if any(d not in docs for d in app["submitted_documents"]):
            raise AssertionError(f"{aid}: unknown document code")
        prop = app["proposal"]
        if prop["gross_floor_area_sf"] < 0 or prop["footprint_sf"] < 0 or prop["height_ft"] < 0:
            raise AssertionError(f"{aid}: negative massing")
        if Decimal(prop["construction_valuation"]) <= 0:
            raise AssertionError(f"{aid}: non-positive valuation")
        if prop["floors"] and sum(f["floor_area_sf"] for f in prop["floors"]) != prop["gross_floor_area_sf"]:
            raise AssertionError(f"{aid}: floors do not sum to the gross floor area")
        if prop["floors"] and len(prop["floors"]) != prop["stories"]:
            raise AssertionError(f"{aid}: floor count does not match the story count")
        if app["site"]["lot_area_sf"] - app["site"]["flag_pole_area_sf"] <= 0:
            raise AssertionError(f"{aid}: non-positive net lot area")
        if any(u["units"] <= 0 for u in prop["dwelling_units"]):
            raise AssertionError(f"{aid}: non-positive unit count")
        existing = app["existing_structure"]
        if existing is not None and Decimal(existing["market_value"]) <= 0:
            raise AssertionError(f"{aid}: non-positive market value")
        if app["flood"]["in_sfha"] and app["flood"]["base_flood_elevation_ft"] is None:
            raise AssertionError(f"{aid}: SFHA parcel without a base flood elevation")
        for rfi in app["rfi_log"]:
            if rfi["responded_date"] and rfi["responded_date"] < rfi["issued_date"]:
                raise AssertionError(f"{aid}: RFI responded before it was issued")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "permit_applications", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["permit_applications"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor), "as_of_date": anchor.date().isoformat(),
                         "currency": "USD", "length_units": "feet", "area_units": "square feet",
                         "notes": "Synthetic applications for a fictional municipality. Money is carried as "
                                  "decimal strings; lengths in feet, areas in square feet. No real parcel, "
                                  "applicant or permit record is represented."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    findings: dict[str, int] = {}
    valuation = Decimal("0")
    for app in payload["permit_applications"]:
        counts[app["synthetic_scenario"]] = counts.get(app["synthetic_scenario"], 0) + 1
        for code in app["synthetic_expected_findings"]:
            findings[code] = findings.get(code, 0) + 1
        valuation += Decimal(app["proposal"]["construction_valuation"])
    zones: dict[str, int] = {}
    for app in payload["permit_applications"]:
        zones[app["zone_code"]] = zones.get(app["zone_code"], 0) + 1
    return [f"scenarios: {dict(sorted(counts.items()))}",
            f"expected findings: {dict(sorted(findings.items()))}",
            f"zones: {dict(sorted(zones.items()))}; total valuation: {dec(valuation)}"]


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
