#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``drone_missions.json`` for the Drone Delivery Flight Planning service.

Sections
--------
* ``service_area``: the fictional Calder metropolitan service area -- centre
  point, bounding radius, local UTC offset and the civil-twilight window of the
  planning day.
* ``depots``: six launch sites with elevation, landing-pad count, battery-swap
  benches, pad preparation, turnaround and battery-swap times and opening hours.
* ``aircraft``: a 16-airframe fleet of multirotors and hybrid VTOLs with
  maximum take-off mass, empty mass, payload limit, battery capacity in watt
  hours, usable depth of discharge, cruise/climb/hover power draw, cruise speed,
  climb and descent rate, density-altitude service ceiling, steady-wind, gust
  and rain limits, night anti-collision lighting and the maintenance state
  (flight hours flown and flight hours to the next inspection).
* ``airspace``: controlled-airspace grid cells with their UAS-facility-map
  ceilings and the authorisations held, temporary flight restrictions with time
  windows, no-fly polygons (school, correctional facility, stadium),
  noise-sensitive zones with local quiet hours, and obstacle heights
  (masts and tower cranes) along the delivery corridors.
* ``alternates``: emergency/diversion landing sites used for the reserve check.
* ``weather_hourly``: 24 hourly observations for the planning day -- wind speed
  and the direction it blows from, gusts, temperature, precipitation rate,
  visibility and cloud base.
* ``missions``: the 500 delivery missions (the record set). Each has a pickup
  depot, delivery point, payload mass, service-level window, priority
  (MEDICAL / STANDARD / SCHEDULED), the customer's landing-zone description and
  an optional required airframe.

Seeded scenarios (``synthetic_scenario``): CLEAN, PAYLOAD_OVER_LIMIT,
RANGE_EXCEEDED, HEADWIND_MARGINAL, GUST_OVER_LIMIT, NO_FLY_INTERSECT,
TFR_ACTIVE, CONTROLLED_AIRSPACE_NO_AUTH, NIGHT_WITHOUT_LIGHTING,
MAINTENANCE_DUE, NOISE_CURFEW, LANDING_ZONE_UNSUITABLE (ground truth for tests).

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
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "drone_missions.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 39_2026
SCHEMA_VERSION = "1.0.0"

EARTH_RADIUS_KM = 6371.0088
UTC_OFFSET_MINUTES = -360          # fictional metro sits on UTC-06:00 for the planning day
CIVIL_TWILIGHT_BEGIN_UTC_MIN = 720  # 12:00Z == 06:00 local
CIVIL_TWILIGHT_END_UTC_MIN = 1380   # 23:00Z == 17:00 local
GOOD_HOURS = [12, 13, 17, 18, 22]   # daylight, calm, no rain, good visibility

AREA = {"name": "Calder Metropolitan Service Area", "centre_lat": 41.8000, "centre_lon": -92.4000,
        "radius_km": 55.0, "airport": "Calder Regional (fictional, ident CLDX)"}

# depot_id, name, lat, lon, elevation_m, pads, battery benches, turnaround min, swap min, open/close local hour
DEPOTS = [
    ("DEP-01", "Northgate Hub", 41.8650, -92.4400, 265.0, 6, 4, 8, 6, 5, 23),
    ("DEP-02", "Riverside Launch", 41.7700, -92.3200, 240.0, 4, 3, 9, 7, 6, 22),
    ("DEP-03", "Medical Campus Pad", 41.8120, -92.4650, 280.0, 3, 2, 6, 5, 0, 24),
    ("DEP-04", "Eastfield Depot", 41.8250, -92.2800, 255.0, 5, 3, 10, 7, 6, 22),
    ("DEP-05", "Southport Yard", 41.7300, -92.4100, 230.0, 4, 2, 10, 8, 7, 21),
    ("DEP-06", "Westline Annex", 41.8400, -92.5600, 300.0, 3, 2, 11, 8, 7, 21),
]

# Momentum theory: hover induced power scales with (mass)^1.5 for rotorcraft; the
# wing-borne cruise of a hybrid VTOL is less mass-sensitive, so it carries a lower exponent.
MODELS: dict[str, dict[str, Any]] = {
    "SWIFT_Q2": {"model": "Swift Q2", "airframe": "MULTIROTOR", "empty_mass_kg": 4.2, "payload_limit_kg": 2.0,
                 "mtow_kg": 6.5, "battery_capacity_wh": 300.0, "usable_depth_of_discharge": 0.80,
                 "cruise_power_w": 580.0, "climb_power_w": 980.0, "hover_power_w": 820.0,
                 "cruise_speed_mps": 16.0, "climb_rate_mps": 4.0, "descent_rate_mps": 2.5,
                 "service_ceiling_density_m": 2600.0, "max_wind_mps": 10.0, "max_gust_mps": 13.0,
                 "max_precipitation_mm_h": 2.0, "footprint_m": 0.9, "mass_exponent": 1.5},
    "KESTREL_M4": {"model": "Kestrel M4", "airframe": "MULTIROTOR", "empty_mass_kg": 7.5, "payload_limit_kg": 4.5,
                   "mtow_kg": 13.5, "battery_capacity_wh": 700.0, "usable_depth_of_discharge": 0.80,
                   "cruise_power_w": 1150.0, "climb_power_w": 1900.0, "hover_power_w": 1600.0,
                   "cruise_speed_mps": 18.0, "climb_rate_mps": 5.0, "descent_rate_mps": 3.0,
                   "service_ceiling_density_m": 3000.0, "max_wind_mps": 12.0, "max_gust_mps": 16.0,
                   "max_precipitation_mm_h": 4.0, "footprint_m": 1.2, "mass_exponent": 1.5},
    "KESTREL_M6": {"model": "Kestrel M6", "airframe": "MULTIROTOR", "empty_mass_kg": 11.0, "payload_limit_kg": 7.0,
                   "mtow_kg": 19.8, "battery_capacity_wh": 1200.0, "usable_depth_of_discharge": 0.80,
                   "cruise_power_w": 1850.0, "climb_power_w": 3000.0, "hover_power_w": 2600.0,
                   "cruise_speed_mps": 19.0, "climb_rate_mps": 5.0, "descent_rate_mps": 3.0,
                   "service_ceiling_density_m": 3200.0, "max_wind_mps": 13.0, "max_gust_mps": 18.0,
                   "max_precipitation_mm_h": 6.0, "footprint_m": 1.6, "mass_exponent": 1.5},
    "HARRIER_V1": {"model": "Harrier V1", "airframe": "HYBRID_VTOL", "empty_mass_kg": 9.0, "payload_limit_kg": 3.5,
                   "mtow_kg": 14.0, "battery_capacity_wh": 900.0, "usable_depth_of_discharge": 0.82,
                   "cruise_power_w": 900.0, "climb_power_w": 2400.0, "hover_power_w": 2300.0,
                   "cruise_speed_mps": 24.0, "climb_rate_mps": 4.0, "descent_rate_mps": 3.0,
                   "service_ceiling_density_m": 3800.0, "max_wind_mps": 15.0, "max_gust_mps": 20.0,
                   "max_precipitation_mm_h": 5.0, "footprint_m": 2.4, "mass_exponent": 1.3},
    "HARRIER_V2": {"model": "Harrier V2", "airframe": "HYBRID_VTOL", "empty_mass_kg": 12.0, "payload_limit_kg": 5.0,
                   "mtow_kg": 18.5, "battery_capacity_wh": 1500.0, "usable_depth_of_discharge": 0.82,
                   "cruise_power_w": 1100.0, "climb_power_w": 3200.0, "hover_power_w": 3100.0,
                   "cruise_speed_mps": 27.0, "climb_rate_mps": 4.5, "descent_rate_mps": 3.0,
                   "service_ceiling_density_m": 4000.0, "max_wind_mps": 16.0, "max_gust_mps": 22.0,
                   "max_precipitation_mm_h": 8.0, "footprint_m": 2.9, "mass_exponent": 1.3},
}

# aircraft_id, model key, home depot, night anti-collision lighting, inspection interval h, hours flown
FLEET = [
    ("AC-01", "SWIFT_Q2", "DEP-01", True, 50.0, 31.4), ("AC-02", "KESTREL_M4", "DEP-01", True, 100.0, 62.1),
    ("AC-03", "HARRIER_V2", "DEP-01", True, 100.0, 18.7), ("AC-04", "SWIFT_Q2", "DEP-02", True, 50.0, 12.9),
    ("AC-05", "KESTREL_M4", "DEP-02", False, 100.0, 100.4), ("AC-06", "HARRIER_V1", "DEP-02", True, 100.0, 44.2),
    ("AC-07", "KESTREL_M4", "DEP-03", True, 100.0, 71.8), ("AC-08", "HARRIER_V1", "DEP-03", True, 100.0, 33.6),
    ("AC-09", "HARRIER_V2", "DEP-03", True, 100.0, 9.5), ("AC-10", "SWIFT_Q2", "DEP-03", True, 50.0, 22.3),
    ("AC-11", "KESTREL_M6", "DEP-04", True, 100.0, 55.0), ("AC-12", "KESTREL_M4", "DEP-04", False, 100.0, 101.9),
    ("AC-13", "HARRIER_V1", "DEP-04", True, 100.0, 27.4), ("AC-14", "SWIFT_Q2", "DEP-05", False, 50.0, 40.1),
    ("AC-15", "KESTREL_M4", "DEP-05", False, 100.0, 66.3), ("AC-16", "KESTREL_M6", "DEP-06", False, 100.0, 48.8),
]
MAINTENANCE_DUE_AIRCRAFT = ["AC-05", "AC-12"]
UNLIT_DEPOTS = ["DEP-05", "DEP-06"]

# id, name, kind, centre lat, centre lon, half-extent north-south km, half-extent east-west km
NO_FLY = [
    ("NFZ-SCHOOL-01", "Calder Heights School Campus", "SCHOOL", 41.8300, -92.4200, 0.35, 0.35),
    ("NFZ-PRISON-01", "Marwood Correctional Facility", "CORRECTIONAL", 41.7600, -92.3600, 0.45, 0.45),
    ("NFZ-STADIUM-01", "Lakeside Stadium", "STADIUM", 41.7950, -92.4450, 0.55, 0.55),
]
# id, reason, centre lat, centre lon, half NS km, half EW km, start hour UTC, end hour UTC, floor m, ceiling m
TFRS = [
    ("TFR-2026-0481", "Stadium event buffer (14 CFR 99.7 standing stadium restriction)",
     41.7950, -92.4450, 1.60, 1.60, 12, 16, 0.0, 1000.0),
    ("TFR-2026-0482", "VIP movement corridor", 41.8480, -92.3500, 1.10, 1.40, 17, 21, 0.0, 600.0),
    ("TFR-2026-0483", "Industrial fire -- emergency response operations", 41.7820, -92.5100, 1.30, 1.30, 13, 23, 0.0, 900.0),
]
# grid id, centre lat, centre lon, half NS km, half EW km, UAS facility map ceiling AGL m, concurrent ops cap
CONTROLLED = [
    ("CTL-A1", 41.8550, -92.3350, 1.20, 1.50, 0.0, 0),
    ("CTL-A2", 41.8550, -92.3050, 1.20, 1.50, 46.0, 2),
    ("CTL-B1", 41.8300, -92.3350, 1.20, 1.50, 61.0, 3),
    ("CTL-B2", 41.8300, -92.3050, 1.20, 1.50, 91.0, 3),
    ("CTL-C1", 41.8050, -92.3200, 1.20, 1.50, 122.0, 4),
]
AUTHORISED_GRIDS = ["CTL-A2", "CTL-B1", "CTL-B2"]   # LAANC authorisations held for the planning day
# id, name, centre lat, centre lon, half NS km, half EW km, quiet start local minute, quiet end local minute
NOISE = [
    ("NSZ-HOSP-01", "St Albin Hospital quiet zone", 41.8060, -92.4560, 0.60, 0.60, 22 * 60, 8 * 60),
    ("NSZ-RES-01", "Brambleton residential curfew", 41.8420, -92.4850, 0.90, 0.90, 20 * 60, 7 * 60),
    ("NSZ-RESERVE-01", "Kettle Marsh reserve dawn curfew", 41.7700, -92.4750, 1.00, 1.00, 6 * 60, 9 * 60),
]
OBSTACLES = [
    ("OBS-01", "Calder Tower mast", 41.8210, -92.4020, 184.0), ("OBS-02", "Northgate crane", 41.8580, -92.4290, 96.0),
    ("OBS-03", "Riverside stack", 41.7760, -92.3340, 128.0), ("OBS-04", "Eastfield mast", 41.8230, -92.3000, 72.0),
    ("OBS-05", "Southport silo", 41.7380, -92.4040, 58.0), ("OBS-06", "Westline relay mast", 41.8380, -92.5330, 141.0),
    ("OBS-07", "Hillcrest water tower", 41.7940, -92.4760, 64.0), ("OBS-08", "Union Street crane", 41.8080, -92.4180, 88.0),
    ("OBS-09", "Marwood pylon", 41.7650, -92.3740, 52.0), ("OBS-10", "Lakeside floodlights", 41.7980, -92.4500, 47.0),
    ("OBS-11", "Brambleton spire", 41.8440, -92.4900, 61.0), ("OBS-12", "Fairgrounds mast", 41.7520, -92.4520, 110.0),
    ("OBS-13", "Depot Road crane", 41.8690, -92.4510, 79.0), ("OBS-14", "Quarry conveyor", 41.7420, -92.3600, 41.0),
]
ALTERNATES = [
    ("ALT-01", "Greenfield Park clearing", 41.8420, -92.4180, "PARK"), ("ALT-02", "Riverside car park", 41.7820, -92.3380, "PARKING_LOT"),
    ("ALT-03", "Civic Centre roof pad", 41.8070, -92.4330, "ROOFTOP_PAD"), ("ALT-04", "Eastfield sports field", 41.8190, -92.3070, "SPORTS_FIELD"),
    ("ALT-05", "Southport commons", 41.7420, -92.4220, "PARK"), ("ALT-06", "Westline depot apron", 41.8350, -92.5410, "APRON"),
    ("ALT-07", "Rail yard hardstand", 41.7980, -92.3620, "HARDSTAND"), ("ALT-08", "Hospital helipad overflow", 41.8140, -92.4590, "ROOFTOP_PAD"),
    ("ALT-09", "Northfield school field", 41.8740, -92.4100, "SPORTS_FIELD"), ("ALT-10", "Marwood rest area", 41.7560, -92.3920, "HARDSTAND"),
    ("ALT-11", "Lakeview picnic ground", 41.7880, -92.4880, "PARK"), ("ALT-12", "Airport perimeter apron", 41.8460, -92.3230, "APRON"),
    ("ALT-13", "Highmoor ridge clearing", 41.9050, -92.4600, "PARK"), ("ALT-14", "Fallow Lane depot yard", 41.9000, -92.3700, "HARDSTAND"),
    ("ALT-15", "Orchard Row paddock", 41.8800, -92.5200, "PARK"), ("ALT-16", "Kestrel Point lay-by", 41.8700, -92.2600, "HARDSTAND"),
    ("ALT-17", "Sorrel Flats field", 41.7900, -92.2500, "SPORTS_FIELD"), ("ALT-18", "Quarry Road apron", 41.7350, -92.3200, "APRON"),
    ("ALT-19", "Thistle Green common", 41.6950, -92.3900, "PARK"), ("ALT-20", "Dover Mill hardstand", 41.6900, -92.4700, "HARDSTAND"),
    ("ALT-21", "Nettlebed parking deck", 41.7550, -92.5300, "PARKING_LOT"), ("ALT-22", "Linden Reach clearing", 41.8150, -92.6100, "PARK"),
    ("ALT-23", "Harrow Fields pasture", 41.9300, -92.4200, "PARK"), ("ALT-24", "Pembroke Flats apron", 41.9350, -92.5100, "APRON"),
    ("ALT-25", "Granary Siding hardstand", 41.6700, -92.3300, "HARDSTAND"), ("ALT-26", "Juniper Heath clearing", 41.7150, -92.5700, "PARK"),
    ("ALT-27", "Elmcross playing field", 41.9550, -92.3600, "SPORTS_FIELD"), ("ALT-28", "Ingram Bluff apron", 41.6550, -92.5200, "APRON"),
]
LZ_GOOD_SURFACES = ["ASPHALT", "CONCRETE", "GRASS", "GRAVEL", "DECKING"]
LZ_TYPES = ["ROOFTOP_PAD", "DRIVEWAY", "BACK_YARD", "PARKING_LOT", "COURTYARD", "LOADING_DOCK"]
STREETS = ["Alder", "Birch", "Cedar", "Dover", "Elm", "Foxglove", "Granary", "Harrow", "Ingram", "Juniper",
           "Kestrel", "Linden", "Marrow", "Nettle", "Orchard", "Pembroke", "Quarry", "Rowan", "Sorrel", "Thistle"]
SCENARIO_SHARES = [
    ("PAYLOAD_OVER_LIMIT", 0.040), ("RANGE_EXCEEDED", 0.040), ("HEADWIND_MARGINAL", 0.044),
    ("GUST_OVER_LIMIT", 0.036), ("NO_FLY_INTERSECT", 0.036), ("TFR_ACTIVE", 0.032),
    ("CONTROLLED_AIRSPACE_NO_AUTH", 0.036), ("NIGHT_WITHOUT_LIGHTING", 0.032), ("MAINTENANCE_DUE", 0.028),
    ("NOISE_CURFEW", 0.040), ("LANDING_ZONE_UNSUITABLE", 0.044),
]


# --------------------------------------------------------------------------- #
# Geometry helpers                                                            #
# --------------------------------------------------------------------------- #
def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _destination(lat: float, lon: float, bearing_deg: float, distance_km: float) -> tuple[float, float]:
    """Great-circle destination point (spherical earth)."""
    ang = distance_km / EARTH_RADIUS_KM
    br = math.radians(bearing_deg)
    p1, l1 = math.radians(lat), math.radians(lon)
    p2 = math.asin(math.sin(p1) * math.cos(ang) + math.cos(p1) * math.sin(ang) * math.cos(br))
    l2 = l1 + math.atan2(math.sin(br) * math.sin(ang) * math.cos(p1), math.cos(ang) - math.sin(p1) * math.sin(p2))
    return round(math.degrees(p2), 6), round((math.degrees(l2) + 540) % 360 - 180, 6)


def _rect(lat: float, lon: float, half_ns_km: float, half_ew_km: float) -> list[list[float]]:
    dlat = half_ns_km / 110.574
    dlon = half_ew_km / (111.320 * math.cos(math.radians(lat)))
    return [[round(lat - dlat, 6), round(lon - dlon, 6)], [round(lat - dlat, 6), round(lon + dlon, 6)],
            [round(lat + dlat, 6), round(lon + dlon, 6)], [round(lat + dlat, 6), round(lon - dlon, 6)]]


def _inside_rect(lat: float, lon: float, clat: float, clon: float, half_ns: float, half_ew: float,
                 pad_km: float = 0.0) -> bool:
    dlat = (half_ns + pad_km) / 110.574
    dlon = (half_ew + pad_km) / (111.320 * math.cos(math.radians(clat)))
    return abs(lat - clat) <= dlat and abs(lon - clon) <= dlon


def _sample_in_rect(rng: random.Random, clat: float, clon: float, half_ns: float, half_ew: float) -> tuple[float, float]:
    """A point comfortably inside the rectangle (within the inner 55 %)."""
    dlat = (half_ns * 0.55) / 110.574
    dlon = (half_ew * 0.55) / (111.320 * math.cos(math.radians(clat)))
    return round(clat + rng.uniform(-dlat, dlat), 6), round(clon + rng.uniform(-dlon, dlon), 6)


def _restricted(lat: float, lon: float, pad_km: float) -> bool:
    """True when the point sits in (or near) any zone that would block a clean mission."""
    for _, _, _, clat, clon, hns, hew in NO_FLY:
        if _inside_rect(lat, lon, clat, clon, hns, hew, pad_km):
            return True
    for _, _, clat, clon, hns, hew, _, _, _, _ in TFRS:
        if _inside_rect(lat, lon, clat, clon, hns, hew, pad_km):
            return True
    for gid, clat, clon, hns, hew, _, _ in CONTROLLED:
        if gid not in AUTHORISED_GRIDS and _inside_rect(lat, lon, clat, clon, hns, hew, pad_km):
            return True
    for _, _, clat, clon, hns, hew, _, _ in NOISE:
        if _inside_rect(lat, lon, clat, clon, hns, hew, pad_km):
            return True
    for _, _, olat, olon, height in OBSTACLES:
        # Structures that cannot be overflown below 400 ft AGL are routed around laterally.
        if height > 105.0 and _haversine_km(lat, lon, olat, olon) < 0.45 + pad_km:
            return True
    return False


# --------------------------------------------------------------------------- #
# Simplified energy model used only to place missions at meaningful distances  #
# --------------------------------------------------------------------------- #
def _approx_range_km(spec: dict[str, Any], payload_kg: float) -> float:
    """One-way out-and-back range at still air with a 20 % reserve, mirroring the engine's phases."""
    usable = spec["battery_capacity_wh"] * spec["usable_depth_of_discharge"]
    mass_out = (spec["empty_mass_kg"] + payload_kg) / spec["empty_mass_kg"]
    k_out = mass_out ** spec["mass_exponent"]
    k_hover = mass_out ** 1.5
    climb_s = 90.0 / spec["climb_rate_mps"]
    desc_s = 90.0 / spec["descent_rate_mps"]
    overhead = (spec["climb_power_w"] * k_hover * climb_s + spec["climb_power_w"] * climb_s
                + spec["hover_power_w"] * 0.65 * k_hover * desc_s + spec["hover_power_w"] * 0.65 * desc_s
                + spec["hover_power_w"] * k_hover * 60.0 + spec["hover_power_w"] * 20.0) / 3600.0
    reserve = usable * 0.20 + 45.0
    available = usable - reserve - overhead
    hours_per_km = 1000.0 / spec["cruise_speed_mps"] / 3600.0
    per_km = (spec["cruise_power_w"] * k_out + spec["cruise_power_w"]) * hours_per_km
    return max(0.5, available / per_km)


def _depot_best_range(depot_id: str, payload_kg: float) -> float:
    ranges = [_approx_range_km(MODELS[m], min(payload_kg, MODELS[m]["payload_limit_kg"]))
              for _, m, d, _, _, _ in FLEET if d == depot_id and MODELS[m]["payload_limit_kg"] >= payload_kg]
    if not ranges:
        ranges = [_approx_range_km(MODELS[m], MODELS[m]["payload_limit_kg"]) for _, m, d, _, _, _ in FLEET if d == depot_id]
    return max(ranges)


# --------------------------------------------------------------------------- #
# Section builders                                                            #
# --------------------------------------------------------------------------- #
def _build_weather(rng: random.Random, day: date) -> list[dict[str, Any]]:
    """24 hourly observations. A few hours are deliberately hostile (gusts, rain, fog, heat)."""
    rows = []
    for hour in range(24):
        base_wind = 3.4 + 3.2 * math.sin((hour - 4) / 24 * 2 * math.pi) + rng.uniform(-0.6, 0.6)
        wind = max(1.2, base_wind)
        gust = wind * rng.uniform(1.25, 1.55)
        direction = (240 + 28 * math.sin(hour / 24 * 2 * math.pi) + rng.uniform(-10, 10)) % 360
        temp = 9.0 + 11.0 * math.sin((hour - 9) / 24 * 2 * math.pi) + rng.uniform(-0.8, 0.8)
        precip = 0.0
        visibility = rng.choice([9999, 9999, 9999, 8000, 6000])
        cloud_base = rng.choice([900, 1200, 1500, 2400, 3000])
        if hour == 11:                       # radiation fog burning off
            visibility = 1200
            cloud_base = 180
        if hour == 16:                       # a band of heavy rain
            precip = 7.0
            visibility = 4200
            cloud_base = 420
        if hour in (14, 15):                 # strong but legal westerly
            wind = 9.6 if hour == 14 else 9.9
            gust = wind * 1.35
            direction = 252.0 if hour == 14 else 258.0
        if hour in (19, 20):                 # gust front: steady wind legal, gusts well over every limit
            wind = 11.0
            gust = 25.6
            direction = 281.0
        if hour == 21:                       # hot afternoon -- density altitude bites
            temp = 31.4
        rows.append({"hour_utc": hour, "observed_at": iso_utc(datetime.combine(day, time(hour, 0), tzinfo=timezone.utc)),
                     "wind_speed_mps": round(wind, 2), "wind_from_deg": round(direction, 1),
                     "gust_mps": round(gust, 2), "temperature_c": round(temp, 1),
                     "precipitation_mm_h": round(precip, 2), "visibility_m": int(visibility),
                     "cloud_base_m": int(cloud_base)})
    return rows


def _build_airspace() -> dict[str, Any]:
    grids = [{"grid_id": g, "polygon": _rect(la, lo, ns, ew), "ceiling_m_agl": ceil,
              "authorisation_required": True, "authorisation_held": g in AUTHORISED_GRIDS,
              "authorisation_source": "LAANC" if ceil > 0 else "FURTHER_COORDINATION_REQUIRED",
              "max_concurrent_operations": cap}
             for g, la, lo, ns, ew, ceil, cap in CONTROLLED]
    tfrs = [{"tfr_id": t, "reason": reason, "polygon": _rect(la, lo, ns, ew),
             "start_hour_utc": sh, "end_hour_utc": eh, "floor_m_agl": fl, "ceiling_m_agl": ce}
            for t, reason, la, lo, ns, ew, sh, eh, fl, ce in TFRS]
    nfz = [{"zone_id": z, "name": name, "kind": kind, "polygon": _rect(la, lo, ns, ew)}
           for z, name, kind, la, lo, ns, ew in NO_FLY]
    noise = [{"zone_id": z, "name": name, "polygon": _rect(la, lo, ns, ew),
              "quiet_start_local_minute": qs, "quiet_end_local_minute": qe, "max_overflight_db": 55}
             for z, name, la, lo, ns, ew, qs, qe in NOISE]
    obstacles = [{"obstacle_id": o, "name": name, "lat": la, "lon": lo, "height_m_agl": h}
                 for o, name, la, lo, h in OBSTACLES]
    return {"controlled_grids": grids, "temporary_flight_restrictions": tfrs, "no_fly_zones": nfz,
            "noise_zones": noise, "obstacles": obstacles}


def _scenario_plan(count: int, rng: random.Random) -> list[str]:
    plan: list[str] = []
    for name, share in SCENARIO_SHARES:
        plan.extend([name] * max(1, int(round(count * share))))
    plan = plan[:max(0, count - 1)]
    plan.extend(["CLEAN"] * (count - len(plan)))
    rng.shuffle(plan)
    return plan


def _landing_zone(rng: random.Random, suitable: bool) -> dict[str, Any]:
    if suitable:
        return {"zone_type": rng.choice(LZ_TYPES), "clear_diameter_m": round(rng.uniform(6.5, 14.0), 1),
                "surface": rng.choice(LZ_GOOD_SURFACES), "obstruction_clearance_m": round(rng.uniform(3.0, 9.0), 1),
                "slope_pct": round(rng.uniform(0.0, 6.0), 1), "approved": True}
    flaw = rng.choice(["SMALL", "UNAPPROVED", "OBSTRUCTED", "STEEP", "SURFACE"])
    lz = {"zone_type": rng.choice(LZ_TYPES + ["BALCONY"]), "clear_diameter_m": round(rng.uniform(7.0, 12.0), 1),
          "surface": rng.choice(LZ_GOOD_SURFACES), "obstruction_clearance_m": round(rng.uniform(3.0, 8.0), 1),
          "slope_pct": round(rng.uniform(0.0, 5.0), 1), "approved": True}
    if flaw == "SMALL":
        lz["clear_diameter_m"] = round(rng.uniform(1.2, 2.4), 1)
        lz["zone_type"] = "BALCONY"
    elif flaw == "UNAPPROVED":
        lz["approved"] = False
    elif flaw == "OBSTRUCTED":
        lz["obstruction_clearance_m"] = round(rng.uniform(0.3, 1.5), 1)
    elif flaw == "STEEP":
        lz["slope_pct"] = round(rng.uniform(14.0, 26.0), 1)
    else:
        lz["surface"] = rng.choice(["OPEN_WATER", "SLOPED_ROOF"])
    return lz


def _place(rng: random.Random, dlat: float, dlon: float, distance_km: float, bearing: float,
           allow_restricted: bool) -> tuple[float, float]:
    for _ in range(40):
        lat, lon = _destination(dlat, dlon, bearing, distance_km)
        if allow_restricted or not _restricted(lat, lon, 0.35):
            return lat, lon
        bearing = (bearing + rng.uniform(23.0, 47.0)) % 360
    return _destination(dlat, dlon, bearing, distance_km)


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    day = anchor.date()
    day_start = datetime.combine(day, time(0, 0), tzinfo=timezone.utc)
    depots = [{"depot_id": d, "name": n, "lat": la, "lon": lo, "elevation_m": el, "pad_count": pads,
               "battery_swap_benches": benches, "pad_prep_minutes": 6, "turnaround_minutes": turn,
               "battery_swap_minutes": swap, "opens_local_hour": oh, "closes_local_hour": ch}
              for d, n, la, lo, el, pads, benches, turn, swap, oh, ch in DEPOTS]
    depot_by_id = {d["depot_id"]: d for d in depots}
    aircraft = []
    for ac_id, key, depot_id, lit, interval, flown in FLEET:
        spec = dict(MODELS[key])
        due = ac_id in MAINTENANCE_DUE_AIRCRAFT
        hours_to_next = round(interval - flown, 2)
        aircraft.append({"aircraft_id": ac_id, "model_key": key, **spec, "home_depot_id": depot_id,
                         "night_lighting_equipped": lit, "airworthiness_status": "DUE_FOR_INSPECTION" if due else "SERVICEABLE",
                         "inspection_interval_hours": interval, "flight_hours_since_inspection": flown,
                         "flight_hours_to_next_inspection": hours_to_next,
                         "last_inspection": (day - timedelta(days=rng.randint(9, 80))).isoformat()})
    weather = _build_weather(rng, day)
    airspace = _build_airspace()
    alternates = [{"site_id": s, "name": n, "lat": la, "lon": lo, "site_type": t, "clear_diameter_m": round(rng.uniform(12.0, 40.0), 1)}
                  for s, n, la, lo, t in ALTERNATES]

    plan = _scenario_plan(count, rng)
    missions: list[dict[str, Any]] = []
    detour_quota = max(1, count // 20)
    detours_placed = 0
    for i, scenario in enumerate(plan):
        mission_id = f"MSN-{i + 1:05d}"
        priority = rng.choices(["MEDICAL", "STANDARD", "SCHEDULED"], weights=[12, 58, 30], k=1)[0]
        depot_id = rng.choice(["DEP-03", "DEP-03", "DEP-01", "DEP-04"]) if priority == "MEDICAL" \
            else rng.choice([d[0] for d in DEPOTS])
        required_aircraft: str | None = None
        lz_suitable = True
        payload = round(rng.uniform(0.4, 3.2), 2)
        hour = rng.choice(GOOD_HOURS)
        window_hours = rng.choice([2, 2, 3, 4])
        bearing = rng.uniform(0.0, 360.0)
        allow_restricted = False
        distance: float | None = None
        lat = lon = None

        if scenario == "PAYLOAD_OVER_LIMIT":
            payload = round(rng.uniform(7.6, 9.6), 2)
            distance = rng.uniform(1.5, 4.5)
        elif scenario == "RANGE_EXCEEDED":
            payload = round(rng.uniform(0.5, 2.0), 2)
            distance = _depot_best_range(depot_id, payload) * rng.uniform(1.45, 1.85)
        elif scenario == "HEADWIND_MARGINAL":
            hour = rng.choice([14, 15])
            window_hours = 1
            payload = round(rng.uniform(0.6, 2.0), 2)
            bearing = (weather[hour]["wind_from_deg"] + rng.uniform(-14.0, 14.0)) % 360
            distance = _depot_best_range(depot_id, payload) * rng.uniform(0.66, 0.74)
        elif scenario == "GUST_OVER_LIMIT":
            hour = rng.choice([19, 20])
            window_hours = 1
            distance = rng.uniform(2.0, 6.0)
        elif scenario == "NO_FLY_INTERSECT":
            zone = rng.choice(NO_FLY)
            lat, lon = _sample_in_rect(rng, zone[3], zone[4], zone[5], zone[6])
            depot_id = min((d for d in depots), key=lambda d: _haversine_km(d["lat"], d["lon"], lat, lon))["depot_id"]
        elif scenario == "TFR_ACTIVE":
            tfr = rng.choice(TFRS)
            lat, lon = _sample_in_rect(rng, tfr[2], tfr[3], tfr[4], tfr[5])
            hour = rng.randint(tfr[6], max(tfr[6], tfr[7] - 1))
            window_hours = 1
            depot_id = min((d for d in depots), key=lambda d: _haversine_km(d["lat"], d["lon"], lat, lon))["depot_id"]
        elif scenario == "CONTROLLED_AIRSPACE_NO_AUTH":
            grid = rng.choice([g for g in CONTROLLED if g[0] not in AUTHORISED_GRIDS])
            lat, lon = _sample_in_rect(rng, grid[1], grid[2], grid[3], grid[4])
            depot_id = min((d for d in depots), key=lambda d: _haversine_km(d["lat"], d["lon"], lat, lon))["depot_id"]
        elif scenario == "NIGHT_WITHOUT_LIGHTING":
            depot_id = rng.choice(UNLIT_DEPOTS)
            hour = rng.choice([2, 3, 4, 5])
            window_hours = 2
            payload = round(rng.uniform(0.4, 1.8), 2)
            distance = rng.uniform(1.5, 4.0)
        elif scenario == "MAINTENANCE_DUE":
            required_aircraft = rng.choice(MAINTENANCE_DUE_AIRCRAFT)
            depot_id = next(d for a, _, d, _, _, _ in FLEET if a == required_aircraft)
            payload = round(rng.uniform(0.5, 3.0), 2)
            distance = rng.uniform(1.5, 5.0)
        elif scenario == "NOISE_CURFEW":
            zone = NOISE[2]                 # dawn curfew: inside daylight, so night rules do not mask it
            lat, lon = _sample_in_rect(rng, zone[2], zone[3], zone[4], zone[5])
            hour = rng.choice([12, 13])     # 06:00-07:00 local, inside the 06:00-09:00 quiet window
            window_hours = 1
            depot_id = min((d for d in depots), key=lambda d: _haversine_km(d["lat"], d["lon"], lat, lon))["depot_id"]
        elif scenario == "LANDING_ZONE_UNSUITABLE":
            lz_suitable = False
            distance = rng.uniform(1.5, 6.0)
        else:  # CLEAN
            best = _depot_best_range(depot_id, payload)
            distance = best * rng.uniform(0.18, 0.52)
            if detours_placed < detour_quota and rng.random() < 0.35:
                zone = rng.choice(NO_FLY + [(t[0], t[1], "TFR", t[2], t[3], t[4], t[5]) for t in TFRS])
                dep = depot_by_id[depot_id]
                to_zone = _haversine_km(dep["lat"], dep["lon"], zone[3], zone[4])
                beyond = to_zone + max(zone[5], zone[6]) + rng.uniform(1.2, 2.6)
                if beyond <= best * 0.55:
                    bearing = _bearing_deg(dep["lat"], dep["lon"], zone[3], zone[4])
                    distance = beyond
                    detours_placed += 1

        dep = depot_by_id[depot_id]
        if lat is None:
            if distance is None:
                distance = rng.uniform(1.5, 5.0)
            lat, lon = _place(rng, dep["lat"], dep["lon"], distance, bearing, allow_restricted)
        straight_km = _haversine_km(dep["lat"], dep["lon"], lat, lon)
        window_start = day_start + timedelta(hours=hour)
        window_end = min(window_start + timedelta(hours=window_hours), day_start + timedelta(hours=24))
        status = rng.choices(["PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING", "PENDING",
                              "PENDING", "PENDING", "HELD", "CANCELLED"], k=1)[0] if scenario == "CLEAN" else "PENDING"
        missions.append({
            "mission_id": mission_id,
            "status": status,
            "priority": priority,
            "pickup_depot_id": depot_id,
            "delivery_lat": lat,
            "delivery_lon": lon,
            "delivery_label": f"{rng.randint(12, 1480)} {rng.choice(STREETS)} {rng.choice(['Street', 'Avenue', 'Lane', 'Way'])}",
            "customer_ref": f"CUST-{rng.randint(100000, 999999)}",
            "payload_mass_kg": payload,
            "payload_description": rng.choice(["pharmacy order", "diagnostic sample", "spare part", "retail parcel",
                                               "blood product", "field kit", "grocery order", "lab consumable"]),
            "window_start_utc": iso_utc(window_start),
            "window_end_utc": iso_utc(window_end),
            "straight_line_km": round(straight_km, 3),
            "required_aircraft_id": required_aircraft,
            "landing_zone": _landing_zone(rng, lz_suitable),
            "synthetic_scenario": scenario,
        })
    return {"service_area": {**AREA, "utc_offset_minutes": UTC_OFFSET_MINUTES,
                             "planning_day": day.isoformat(),
                             "civil_twilight_begin_utc": iso_utc(day_start + timedelta(minutes=CIVIL_TWILIGHT_BEGIN_UTC_MIN)),
                             "civil_twilight_end_utc": iso_utc(day_start + timedelta(minutes=CIVIL_TWILIGHT_END_UTC_MIN))},
            "depots": depots, "aircraft": aircraft, "airspace": airspace, "alternates": alternates,
            "weather_hourly": weather, "missions": missions}


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, physical bounds, series lengths."""
    depot_ids = {d["depot_id"] for d in body["depots"]}
    if len(depot_ids) != len(body["depots"]):
        raise AssertionError("duplicate depot id")
    ac_ids = set()
    for ac in body["aircraft"]:
        if ac["aircraft_id"] in ac_ids:
            raise AssertionError("duplicate aircraft id")
        ac_ids.add(ac["aircraft_id"])
        if ac["home_depot_id"] not in depot_ids:
            raise AssertionError(f"{ac['aircraft_id']}: unknown home depot")
        if ac["empty_mass_kg"] + ac["payload_limit_kg"] > ac["mtow_kg"] + 1e-9:
            raise AssertionError(f"{ac['aircraft_id']}: payload limit exceeds MTOW")
        if not 0 < ac["usable_depth_of_discharge"] <= 1:
            raise AssertionError(f"{ac['aircraft_id']}: bad depth of discharge")
    if len(body["weather_hourly"]) != 24:
        raise AssertionError("weather must cover 24 hours")
    for row in body["weather_hourly"]:
        if row["gust_mps"] < row["wind_speed_mps"] - 1e-9 or row["wind_speed_mps"] < 0:
            raise AssertionError(f"hour {row['hour_utc']}: gust below steady wind")
    for key in ("controlled_grids", "temporary_flight_restrictions", "no_fly_zones", "noise_zones"):
        for zone in body["airspace"][key]:
            if len(zone["polygon"]) < 3:
                raise AssertionError(f"{key}: polygon needs at least three vertices")
    alt_ids = {a["site_id"] for a in body["alternates"]}
    if len(alt_ids) != len(body["alternates"]):
        raise AssertionError("duplicate alternate site id")
    seen = set()
    for m in body["missions"]:
        if m["mission_id"] in seen:
            raise AssertionError("duplicate mission id")
        seen.add(m["mission_id"])
        if m["pickup_depot_id"] not in depot_ids:
            raise AssertionError(f"{m['mission_id']}: unknown depot")
        if m["required_aircraft_id"] is not None and m["required_aircraft_id"] not in ac_ids:
            raise AssertionError(f"{m['mission_id']}: unknown required aircraft")
        if m["payload_mass_kg"] <= 0 or m["straight_line_km"] < 0:
            raise AssertionError(f"{m['mission_id']}: bad payload or distance")
        if m["window_end_utc"] <= m["window_start_utc"]:
            raise AssertionError(f"{m['mission_id']}: window end must follow window start")
        if m["landing_zone"]["clear_diameter_m"] <= 0:
            raise AssertionError(f"{m['mission_id']}: bad landing zone")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "drone_missions", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["missions"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "planning_day": body["service_area"]["planning_day"],
                         "units": "distances km, masses kg, power W, energy Wh, speed m/s, altitude m AGL unless stated",
                         "notes": "Fully synthetic. Fictional metropolitan area, depots, airframes and airspace; "
                                  "no real aerodrome, facility, person or operator is represented."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    for m in payload["missions"]:
        counts[m["synthetic_scenario"]] = counts.get(m["synthetic_scenario"], 0) + 1
    prio: dict[str, int] = {}
    for m in payload["missions"]:
        prio[m["priority"]] = prio.get(m["priority"], 0) + 1
    dists = sorted(m["straight_line_km"] for m in payload["missions"])
    mid = dists[len(dists) // 2]
    return [f"scenarios: {dict(sorted(counts.items()))}",
            f"priority: {dict(sorted(prio.items()))}  depots: {len(payload['depots'])}  aircraft: {len(payload['aircraft'])}",
            f"straight-line km: median {mid:.2f} max {dists[-1]:.2f}  payload kg max "
            f"{max(m['payload_mass_kg'] for m in payload['missions']):.2f}"]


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
