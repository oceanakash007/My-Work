#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``constellation_ops.json`` for the Satellite Constellation Link
Budgets, Interference Coordination & Pass Scheduling service.

Sections
--------
* ``policy``: the operator's and the regulator's rules -- the link-margin
  floor, the availability targets, the coordination trigger on the increase
  in a victim receiver's noise temperature, the geostationary-arc exclusion
  angle, the power flux-density limit, the Doppler tracking range, the
  antenna slew and setup time, and the rain model's constants.
* ``bands``: 7 frequency bands with their uplink and downlink reference
  frequencies, the ITU-R P.838 rain coefficients at those frequencies, the
  zenith gaseous attenuation, and whether the band is shared with the
  geostationary arc.
* ``modcods``: 16 modulation and coding schemes with the symbol efficiency
  and the required energy per symbol each needs.
* ``spacecraft``: 520 satellites across several constellations, geostationary
  and not, with their transmit power, receive figure of merit, antenna and
  licence conditions.
* ``ground_stations``: 48 stations with their location, figure of merit,
  elevation mask, rain climate, antenna count and availability target.
* ``links``: the 5,000 planned contacts (the record set), each with its band,
  modulation, geometry, losses, rain rate, the interferers visible from that
  station, and the data it is meant to move.

Seeded scenarios (``synthetic_scenario``): CLEAN, LOW_MARGIN,
NEGATIVE_MARGIN, RAIN_FADED, AVAILABILITY_MISS, LOW_ELEVATION, KEYHOLE,
COORDINATION_TRIGGER, INTERFERENCE_DEGRADED, GSO_ARC_INTRUSION,
DOPPLER_EXTREME, NARROW_BANDWIDTH, SHORT_CONTACT, MODCOD_TOO_HIGH,
MODCOD_TOO_LOW, POINTING_SLOP, BAND_UNSUPPORTED, OVER_LICENCE, PFD_BREACH,
ANTENNA_CONTENTION, SPACECRAFT_CLASH (ground truth for tests; the service
never reads these fields).

``synthetic_expected_flags`` is not a label copied from the scenario. Every
flag is derived by running the same link budget over the record's own numbers.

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

DATASET_FILENAME = "constellation_ops.json"
DEFAULT_COUNT = 5000
DEFAULT_SEED = 522026
SCHEMA_VERSION = "1.0.0"

SPACECRAFT_COUNT = 520
GROUND_STATION_COUNT = 48

# --------------------------------------------------------------------------- #
# Physical and policy constants, single-sourced into the dataset              #
# --------------------------------------------------------------------------- #
EARTH_RADIUS_KM = 6378.137
BOLTZMANN_DBW_K_HZ = -228.6
SPEED_OF_LIGHT_KM_S = 299_792.458
GSO_ALTITUDE_KM = 35_786.0

MARGIN_FLOOR_DB = 3.0
COORDINATION_DELTA_T_OVER_T_PCT = 6.0
GSO_ARC_EXCLUSION_DEG = 5.0
# Non-geostationary carriers are quoted per carrier, not per spacecraft.
RAIN_SIZES_LINK_SHARE = 0.5
DOPPLER_TRACKING_KHZ = 700.0
KEYHOLE_ELEVATION_DEG = 88.0
POINTING_LOSS_MAX_DB = 2.0
ANTENNA_SETUP_SECONDS = 180
# Carriers are planned at a constant power density, which is what keeps the
# flux at the surface inside the limit whatever the carrier is worth.
EIRP_REFERENCE_BANDWIDTH_MHZ = 100.0
# The flux limit rises with the arrival angle, because a signal arriving steeply
# interferes with a terrestrial receiver far less than one arriving along the horizon.
# Article 21 writes it as a ramp between five and twenty-five degrees.
PFD_RAMP_LOW_DEG = 5.0
PFD_RAMP_HIGH_DEG = 25.0
PFD_RAMP_DB = 10.0
MODCOD_HEADROOM_WASTED_DB = 12.0
INTERFERENCE_DEGRADATION_DB = 0.5
AVAILABILITY_SEARCH_LOW_PCT = 0.001
AVAILABILITY_SEARCH_HIGH_PCT = 10.0

# band, uplink GHz, downlink GHz, P.838 k, P.838 alpha (at the downlink reference),
# zenith gaseous attenuation dB, shared with the geostationary arc
# band, uplink GHz, downlink GHz, P.838 k, P.838 alpha, zenith gas dB, shares the
# geostationary arc, power flux-density limit dBW/m2, its reference bandwidth Hz
BAND_TABLE = [
    ("L", 1.6, 1.5, 0.0000211, 1.0650, 0.03, False, -148.0, 4_000.0),
    ("S", 2.1, 2.2, 0.0001000, 1.0000, 0.04, False, -148.0, 4_000.0),
    ("X", 8.1, 8.4, 0.0121700, 1.2571, 0.06, False, -144.0, 4_000.0),
    ("KU", 14.25, 12.25, 0.0238600, 1.1825, 0.12, True, -142.0, 4_000.0),
    ("KA", 29.5, 19.7, 0.0916400, 1.0568, 0.35, True, -110.0, 1_000_000.0),
    ("Q", 43.5, 40.5, 0.4274000, 0.8936, 0.90, True, -110.0, 1_000_000.0),
    ("V", 48.2, 47.2, 0.5700000, 0.8552, 1.10, True, -110.0, 1_000_000.0),
]

# name, bits per symbol, required energy per symbol over noise density dB
MODCOD_TABLE = [
    ("QPSK-1/4", 0.49, -2.35), ("QPSK-1/2", 0.99, 1.00), ("QPSK-3/4", 1.49, 4.03),
    ("QPSK-9/10", 1.79, 6.42), ("8PSK-2/3", 1.98, 6.62), ("8PSK-3/4", 2.23, 7.91),
    ("16APSK-2/3", 2.64, 8.97), ("8PSK-9/10", 2.68, 10.98), ("16APSK-3/4", 2.97, 10.21),
    ("16APSK-8/9", 3.52, 12.73), ("32APSK-3/4", 3.70, 12.73), ("32APSK-4/5", 3.95, 13.64),
    ("32APSK-9/10", 4.45, 16.05), ("64APSK-5/6", 4.94, 17.73),
    ("128APSK-3/4", 5.16, 19.57), ("256APSK-3/4", 5.90, 22.00),
]

CONSTELLATIONS = [
    ("AURORA", 550.0, 53.0, False), ("AURORA-POLAR", 570.0, 97.6, False),
    ("MERIDIAN", 1200.0, 87.9, False), ("HALIDE", 780.0, 86.4, False),
    ("TERRAVIEW", 495.0, 97.4, False), ("CASCADE", 8062.0, 45.0, False),
    ("KEYSTONE", GSO_ALTITUDE_KM, 0.0, True), ("ORBITA", GSO_ALTITUDE_KM, 0.0, True),
]
STATION_SITES = [
    ("Svalbard", 78.23, 15.41, 450), ("Tromso", 69.66, 18.94, 120),
    ("Inuvik", 68.32, -133.55, 60), ("Fairbanks", 64.86, -147.85, 180),
    ("Reykjavik", 64.13, -21.90, 40), ("Stockholm", 59.33, 18.07, 30),
    ("Dublin", 53.35, -6.26, 20), ("Redu", 50.00, 5.15, 390),
    ("Vancouver", 49.28, -123.12, 70), ("Prague", 50.08, 14.44, 200),
    ("Madrid", 40.42, -3.70, 650), ("Ankara", 39.93, 32.86, 890),
    ("Beijing", 39.90, 116.41, 44), ("Seoul", 37.57, 126.98, 38),
    ("Fresno", 36.74, -119.78, 94), ("Tokyo", 35.69, 139.69, 40),
    ("Casablanca", 33.57, -7.59, 50), ("Austin", 30.27, -97.74, 149),
    ("Dubai", 25.20, 55.27, 5), ("Taipei", 25.03, 121.57, 10),
    ("Guadalajara", 20.67, -103.35, 1566), ("Mumbai", 19.08, 72.88, 14),
    ("Dakar", 14.72, -17.47, 22), ("Bangkok", 13.76, 100.50, 1),
    ("Lagos", 6.52, 3.38, 41), ("Bogota", 4.71, -74.07, 2640),
    ("Nairobi", -1.29, 36.82, 1795), ("Quito", -0.18, -78.47, 2850),
    ("Jakarta", -6.21, 106.85, 8), ("Lima", -12.05, -77.04, 154),
    ("Darwin", -12.46, 130.84, 30), ("Luanda", -8.84, 13.23, 6),
    ("La Paz", -16.50, -68.15, 3640), ("Antananarivo", -18.88, 47.51, 1280),
    ("Brisbane", -27.47, 153.03, 27), ("Johannesburg", -26.20, 28.05, 1753),
    ("Perth", -31.95, 115.86, 15), ("Santiago", -33.45, -70.67, 570),
    ("Montevideo", -34.90, -56.16, 43), ("Cape Town", -33.92, 18.42, 25),
    ("Wellington", -41.29, 174.78, 31), ("Punta Arenas", -53.16, -70.91, 34),
    ("Stanley", -51.70, -57.85, 23), ("Ushuaia", -54.80, -68.30, 20),
    ("Hobart", -42.88, 147.33, 17), ("Invercargill", -46.41, 168.35, 2),
    ("Troll", -72.01, 2.53, 1270), ("McMurdo", -77.85, 166.67, 24),
]
OPERATORS = ["northwind-space", "meridian-telecom", "halide-earth", "cascade-net",
             "terraview-imaging", "keystone-broadcast"]
SERVICES = ["payload downlink", "telemetry and command", "broadband forward",
            "broadband return", "imagery dump", "gateway feeder", "inter-site relay"]

SCENARIO_WEIGHTS = [
    ("CLEAN", 200), ("LOW_MARGIN", 56), ("NEGATIVE_MARGIN", 52), ("RAIN_FADED", 56),
    ("AVAILABILITY_MISS", 50), ("LOW_ELEVATION", 46), ("KEYHOLE", 34),
    ("COORDINATION_TRIGGER", 54), ("INTERFERENCE_DEGRADED", 48),
    ("GSO_ARC_INTRUSION", 46), ("DOPPLER_EXTREME", 40), ("NARROW_BANDWIDTH", 42),
    ("SHORT_CONTACT", 44), ("MODCOD_TOO_HIGH", 46), ("MODCOD_TOO_LOW", 44),
    ("POINTING_SLOP", 38), ("BAND_UNSUPPORTED", 36), ("OVER_LICENCE", 36),
    ("PFD_BREACH", 38), ("ANTENNA_CONTENTION", 44), ("SPACECRAFT_CLASH", 40),
]


# --------------------------------------------------------------------------- #
# The link budget                                                             #
# --------------------------------------------------------------------------- #
def slant_range_km(altitude_km: float, elevation_deg: float) -> float:
    """Distance to a satellite at a given altitude seen at a given elevation.

    The exact spherical geometry, not the small-angle approximation: at ten degrees
    the difference is hundreds of kilometres and more than a decibel.
    """
    e = math.radians(elevation_deg)
    re = EARTH_RADIUS_KM
    return math.sqrt((re * math.sin(e)) ** 2 + 2.0 * re * altitude_km
                     + altitude_km ** 2) - re * math.sin(e)


def free_space_loss_db(distance_km: float, frequency_ghz: float) -> float:
    """Free-space path loss, in the kilometre and gigahertz form."""
    return 20.0 * math.log10(distance_km) + 20.0 * math.log10(frequency_ghz) + 92.44779


def rain_height_km(latitude_deg: float) -> float:
    """ITU-R P.839-style rain height: five kilometres in the tropics, lower towards
    the poles."""
    magnitude = abs(latitude_deg)
    if magnitude <= 23.0:
        return 5.0
    return max(0.6, 5.0 - 0.075 * (magnitude - 23.0))


def rain_attenuation_db(rain_rate_mm_h: float, k: float, alpha: float,
                        frequency_ghz: float, elevation_deg: float, latitude_deg: float,
                        station_height_km: float) -> tuple[float, float, float]:
    """ITU-R P.618 attenuation exceeded 0.01 per cent of an average year.

    The specific attenuation is the power law of the rain rate; the path through the
    rain is the slant distance up to the rain height; and the horizontal reduction
    factor accounts for a cell that does not cover the whole path.
    """
    if rain_rate_mm_h <= 0:
        return 0.0, 0.0, 0.0
    gamma = k * rain_rate_mm_h ** alpha
    h_rain = rain_height_km(latitude_deg)
    if h_rain <= station_height_km:
        return 0.0, gamma, 0.0
    e = math.radians(max(elevation_deg, 1.0))
    slant = (h_rain - station_height_km) / math.sin(e)
    horizontal = slant * math.cos(e)
    reduction = 1.0 / (1.0 + 0.78 * math.sqrt(horizontal * gamma / frequency_ghz)
                       - 0.38 * (1.0 - math.exp(-2.0 * horizontal)))
    reduction = max(0.05, min(1.0, reduction))
    return gamma * slant * reduction, gamma, slant * reduction


def attenuation_at_percent(a_001: float, percent: float, elevation_deg: float,
                           latitude_deg: float) -> float:
    """Scale the 0.01 per cent attenuation to another exceedance, per ITU-R P.618."""
    if a_001 <= 0 or percent <= 0:
        return 0.0
    if abs(latitude_deg) >= 36.0:
        beta = 0.0
    elif elevation_deg >= 25.0:
        beta = -0.005 * (abs(latitude_deg) - 36.0)
    else:
        beta = (-0.005 * (abs(latitude_deg) - 36.0) + 1.8
                - 4.25 * math.sin(math.radians(elevation_deg)))
    exponent = -(0.655 + 0.033 * math.log(percent) - 0.045 * math.log(a_001)
                 - beta * (1.0 - percent) * math.sin(math.radians(elevation_deg)))
    return a_001 * (percent / 0.01) ** exponent


def availability_percent(margin_db: float, a_001: float, elevation_deg: float,
                         latitude_deg: float) -> float:
    """The share of the year the link closes, found by bisecting the fade distribution.

    The margin buys an outage percentage; the question is which one. The attenuation
    curve is monotone decreasing in the exceedance, so a bisection settles it.
    """
    if a_001 <= 0:
        return 100.0 if margin_db >= 0 else 0.0
    low, high = AVAILABILITY_SEARCH_LOW_PCT, AVAILABILITY_SEARCH_HIGH_PCT
    if attenuation_at_percent(a_001, high, elevation_deg, latitude_deg) > margin_db:
        return 100.0 - high
    if attenuation_at_percent(a_001, low, elevation_deg, latitude_deg) <= margin_db:
        return 100.0 - low
    for _ in range(60):
        middle = math.sqrt(low * high)
        if attenuation_at_percent(a_001, middle, elevation_deg, latitude_deg) > margin_db:
            low = middle
        else:
            high = middle
    return 100.0 - high


def off_axis_gain_dbi(separation_deg: float, peak_gain_dbi: float) -> float:
    """ITU-R S.465 reference sidelobe pattern for an earth-station antenna."""
    if separation_deg < 1.0:
        return peak_gain_dbi
    if separation_deg < 48.0:
        return 32.0 - 25.0 * math.log10(separation_deg)
    return -10.0


def antenna_gain_dbi(diameter_m: float, frequency_ghz: float, efficiency: float) -> float:
    """Aperture gain of a circular reflector."""
    wavelength = SPEED_OF_LIGHT_KM_S * 1000.0 / (frequency_ghz * 1e9)
    area = math.pi * (diameter_m / 2.0) ** 2
    return 10.0 * math.log10(efficiency * 4.0 * math.pi * area / wavelength ** 2)


def victim_receiver(station: dict[str, Any],
                    frequency_ghz: float) -> tuple[float, float]:
    """The receive antenna gain and system noise temperature of the victim.

    The case modelled here is the classic one: a neighbouring space station heard by
    an earth station, with the separation measured at that station and the reference
    pattern of that station's own antenna. The temperature is the station's published
    figure. Deriving it from the aperture and the figure of merit instead -- the obvious
    shortcut -- is wrong twice over: a quoted G/T holds at one frequency, and at another
    band the implied temperature comes out at a fraction of a kelvin.
    """
    return (antenna_gain_dbi(station["antenna_diameter_m"], frequency_ghz,
                             station["antenna_efficiency"]),
            station["system_noise_temperature_k"])


def power_sum_db(values_db: list[float]) -> float | None:
    """Add powers expressed in decibels."""
    if not values_db:
        return None
    return 10.0 * math.log10(sum(10.0 ** (v / 10.0) for v in values_db))


def pfd_limit_db(base_limit: float, elevation_deg: float) -> float:
    """The flux limit at this arrival angle: a ramp between the two published angles."""
    if elevation_deg <= PFD_RAMP_LOW_DEG:
        return base_limit
    if elevation_deg >= PFD_RAMP_HIGH_DEG:
        return base_limit + PFD_RAMP_DB
    span = PFD_RAMP_HIGH_DEG - PFD_RAMP_LOW_DEG
    return base_limit + PFD_RAMP_DB * (elevation_deg - PFD_RAMP_LOW_DEG) / span


def doppler_khz(frequency_ghz: float, radial_velocity_km_s: float) -> float:
    return abs(frequency_ghz * 1e9 * radial_velocity_km_s / SPEED_OF_LIGHT_KM_S) / 1000.0


# --------------------------------------------------------------------------- #
# Catalogue construction                                                      #
# --------------------------------------------------------------------------- #
def build_bands() -> list[dict[str, Any]]:
    out = []
    for (name, up, down, k, alpha, gas, shared, pfd, reference) in BAND_TABLE:
        out.append({
            "band": name, "uplink_ghz": up, "downlink_ghz": down,
            "rain_coefficient_k": k, "rain_coefficient_alpha": alpha,
            "zenith_gaseous_attenuation_db": gas, "shared_with_gso_arc": shared,
            "pfd_limit_dbw_m2": pfd, "pfd_reference_bandwidth_hz": reference,
            "note": f"Rain coefficients from the P.838 tables at {down} GHz; the band "
                    f"{'shares the arc with geostationary systems and is coordinated'
                       if shared else 'is not shared with the geostationary arc'}.",
        })
    return out


def build_modcods() -> list[dict[str, Any]]:
    return [{"modcod": name, "bits_per_symbol": bits, "required_es_n0_db": required,
             "note": f"{bits} bits a symbol for {required} dB of energy per symbol."}
            for name, bits, required in MODCOD_TABLE]


# Transmit power per carrier, by band and orbit. A low-orbit X-band downlink is a
# few tens of watts into a modest horn; a geostationary Ka gateway beam is not.
EIRP_BY_BAND = {
    "L": (8.0, 20.0, 40.0, 52.0), "S": (10.0, 22.0, 42.0, 54.0),
    "X": (12.0, 26.0, 44.0, 56.0), "KU": (22.0, 38.0, 50.0, 62.0),
    "KA": (26.0, 44.0, 54.0, 66.0), "Q": (28.0, 46.0, 55.0, 67.0),
    "V": (28.0, 46.0, 56.0, 68.0),
}


def eirp_for(rng: random.Random, band: str, geostationary: bool) -> float:
    low_leo, high_leo, low_gso, high_gso = EIRP_BY_BAND[band]
    return (rng.uniform(low_gso, high_gso) if geostationary
            else rng.uniform(low_leo, high_leo))


def build_spacecraft(rng: random.Random, bands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for index in range(SPACECRAFT_COUNT):
        constellation, altitude, inclination, geostationary = \
            CONSTELLATIONS[index % len(CONSTELLATIONS)]
        band = rng.choice(bands)
        diameter = round(rng.choice([0.3, 0.5, 0.8, 1.2, 2.4]), 2)
        out.append({
            "spacecraft_id": f"SC-{index + 7001}",
            "name": f"{constellation}-{index + 1:03d}",
            "constellation": constellation,
            "operator": rng.choice(OPERATORS),
            "altitude_km": altitude,
            "inclination_deg": inclination,
            "geostationary": geostationary,
            "primary_band": band["band"],
            "transmit_eirp_dbw": round(eirp_for(rng, band["band"], geostationary), 2),
            "licensed_max_eirp_dbw": 0.0,
            "receive_g_over_t_db_k": round(rng.uniform(-6.0, 18.0), 2),
            "antenna_diameter_m": diameter,
            "beams": rng.choice([1, 2, 4, 8, 16, 48]),
            "launched_year": rng.randint(2019, 2026),
            "note": "Geostationary: fixed in the sky from any station that can see it."
            if geostationary else
            "Non-geostationary: it transits, so every contact is a window.",
        })
        out[-1]["licensed_max_eirp_dbw"] = round(
            out[-1]["transmit_eirp_dbw"] + rng.uniform(0.5, 8.0), 2)
        out[-1]["eirp_reference_bandwidth_mhz"] = EIRP_REFERENCE_BANDWIDTH_MHZ
    return out


def build_ground_stations(rng: random.Random, bands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for index in range(GROUND_STATION_COUNT):
        name, lat, lon, height_m = STATION_SITES[index % len(STATION_SITES)]
        diameter = round(rng.choice([3.7, 5.0, 6.3, 7.3, 9.0, 13.0]), 2)
        supported = sorted(set(rng.sample([b["band"] for b in bands],
                                          k=rng.randint(2, 4))))
        # The rain rate exceeded 0.01 per cent of the year, by climate: the tropics are
        # wet, the poles are not.
        if abs(lat) <= 15.0:
            rain = round(rng.uniform(80.0, 145.0), 1)
        elif abs(lat) <= 35.0:
            rain = round(rng.uniform(35.0, 80.0), 1)
        elif abs(lat) <= 55.0:
            rain = round(rng.uniform(20.0, 42.0), 1)
        else:
            rain = round(rng.uniform(8.0, 22.0), 1)
        out.append({
            "station_id": f"GS-{index + 8001}",
            "name": name,
            "latitude_deg": lat,
            "longitude_deg": lon,
            "height_km": round(height_m / 1000.0, 4),
            "antenna_diameter_m": diameter,
            "antenna_efficiency": round(rng.uniform(0.58, 0.72), 3),
            "transmit_eirp_dbw": round(rng.uniform(55.0, 86.0), 2),
            "system_noise_temperature_k": round(rng.uniform(85.0, 220.0), 1),
            "minimum_elevation_deg": round(rng.choice([5.0, 7.5, 10.0, 12.0]), 1),
            "supported_bands": supported,
            "antennas": rng.choice([1, 2, 2, 3, 4]),
            "rain_rate_001_mm_h": rain,
            "availability_target_pct": round(rng.choice([99.0, 99.5, 99.7, 99.9]), 3),
            "doppler_tracking_khz": DOPPLER_TRACKING_KHZ,
            "note": f"A {diameter} m aperture at {lat:.1f} degrees, where rain exceeds "
                    f"{rain} mm an hour for one hundredth of the year.",
        })
    return out


# --------------------------------------------------------------------------- #
# Contact construction                                                        #
# --------------------------------------------------------------------------- #
def scenario_list(count: int) -> list[str]:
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


def separation_for_gain(rng: random.Random, required_dbi: float,
                        peak_gain_dbi: float) -> float:
    """Invert the reference pattern: at what angle does the antenna give this gain?

    The off-axis angle, not the radiated power, is what decides whether a neighbour is
    a problem, and it is the widest lever there is -- seventy decibels between the
    boresight and the far sidelobes. So a case that is meant to sit at a particular
    noise-temperature rise is placed at the angle that produces it.
    """
    if required_dbi >= peak_gain_dbi:
        return round(rng.uniform(0.2, 0.99), 3)
    if required_dbi <= -10.0:
        return round(rng.uniform(48.0, 150.0), 3)
    return round(min(47.999, max(1.0, 10.0 ** ((32.0 - required_dbi) / 25.0))), 3)


def attach_interferers(rng: random.Random, link: dict[str, Any],
                       spacecraft: dict[str, Any], station: dict[str, Any],
                       band: dict[str, Any], modcod: dict[str, Any],
                       all_spacecraft: list[dict[str, Any]]) -> None:
    """Give a contact the neighbours that can be heard in its receiver.

    The seeded cases are built backwards from the harm they are meant to do. Drawing an
    off-axis power density out of a hat and hoping it lands near the coordination
    trigger does not work: the same density is harmless at Ka band and ruinous at L,
    because the path loss between them differs by twenty-six decibels. So the scenario
    states the harm -- a noise-temperature rise, or a cost in decibels of margin -- and
    the geometry that would cause it is solved for against this contact's own numbers.
    Everybody else gets a plausible neighbour and whatever rise it happens to produce.
    """
    scenario = link["synthetic_scenario"]
    if link["direction"] != "DOWNLINK":
        # The victim of a neighbouring satellite is whoever is receiving from space.
        # On an uplink that is the spacecraft, and judging it needs the space station's
        # own pattern and the other earth stations' geometry, which is a different
        # coordination case and not the one this dataset carries.
        link["interferers"] = []
        return
    same_band = [s for s in all_spacecraft
                 if s["primary_band"] == band["band"]
                 and s["spacecraft_id"] != link["spacecraft_id"]] or all_spacecraft
    engineered = scenario in ("COORDINATION_TRIGGER", "INTERFERENCE_DEGRADED")
    count = (rng.randint(1, 3) if engineered
             else rng.choices([0, 1, 2, 3], weights=[42, 32, 18, 8], k=1)[0])
    if count == 0:
        link["interferers"] = []
        return

    frequency = link["frequency_ghz"]
    peak_gain, system_temperature = victim_receiver(station, frequency)
    per_entry = None
    if engineered:
        clear = evaluate(link, spacecraft, station, band, modcod)
        if scenario == "COORDINATION_TRIGGER":
            # Well past the trigger, which is where a filing actually goes to
            # coordination rather than being noted and waved through.
            rise_pct = rng.uniform(COORDINATION_DELTA_T_OVER_T_PCT * 1.4, 160.0)
            aggregate = BOLTZMANN_DBW_K_HZ + 10.0 * math.log10(rise_pct / 100.0
                                                               * system_temperature)
        else:
            # Stated as the margin it costs, then turned into the carrier-to-
            # interference ratio that costs exactly that, then into a power density.
            cost_db = rng.uniform(INTERFERENCE_DEGRADATION_DB + 0.25, 5.0)
            c_over_i = (clear["es_n0_db"]
                        - 10.0 * math.log10(10.0 ** (cost_db / 10.0) - 1.0))
            carrier = (link["transmit_eirp_dbw"] - clear["free_space_loss_db"]
                       - clear["clear_sky_losses_db"] + peak_gain)
            aggregate = (carrier - c_over_i
                         - 10.0 * math.log10(link["symbol_rate_msps"] * 1e6))
        # Shared equally in power between the neighbours.
        per_entry = aggregate - 10.0 * math.log10(count)

    out = []
    for _ in range(count):
        source = rng.choice(same_band)
        slant = (round(rng.uniform(35_800.0, 42_000.0), 1) if source["geostationary"]
                 else round(rng.uniform(600.0, 9_000.0), 1))
        path = free_space_loss_db(slant, frequency)
        # The most it could put into this receiver is its own power spread over its
        # reference bandwidth, radiated straight at the station.
        peak_density = (source["transmit_eirp_dbw"]
                        - 10.0 * math.log10(source["eirp_reference_bandwidth_mhz"] * 1e6))
        if engineered:
            separation = separation_for_gain(rng, per_entry - peak_density + path,
                                             peak_gain)
            density = min(peak_density,
                          per_entry - off_axis_gain_dbi(separation, peak_gain) + path)
        else:
            separation = round(rng.uniform(4.0, 150.0), 3)
            density = peak_density - rng.uniform(3.0, 52.0)
        out.append({
            "spacecraft_id": source["spacecraft_id"],
            "geostationary": source["geostationary"],
            "topocentric_separation_deg": separation,
            "eirp_density_dbw_hz": round(density, 2),
            "slant_range_km": slant,
        })
    link["interferers"] = out


def build_link(rng: random.Random, index: int, scenario: str, spacecraft: dict[str, Any],
               station: dict[str, Any], band: dict[str, Any], modcods: list[dict[str, Any]],
               anchor: datetime) -> dict[str, Any]:
    direction = rng.choice(["DOWNLINK", "DOWNLINK", "DOWNLINK", "UPLINK"])
    frequency = band["downlink_ghz"] if direction == "DOWNLINK" else band["uplink_ghz"]

    if scenario == "LOW_ELEVATION":
        elevation = round(rng.uniform(1.0, station["minimum_elevation_deg"] - 0.5), 2)
    elif scenario == "KEYHOLE":
        elevation = round(rng.uniform(KEYHOLE_ELEVATION_DEG + 0.2, 89.9), 2)
    elif spacecraft["geostationary"]:
        elevation = round(max(station["minimum_elevation_deg"] + 1.0,
                              90.0 - abs(station["latitude_deg"]) - rng.uniform(0.0, 12.0)),
                          2)
    else:
        elevation = round(rng.triangular(station["minimum_elevation_deg"] + 0.5, 86.0,
                                         28.0), 2)

    bandwidth = (rng.choice([1.0, 5.0, 20.0, 36.0, 72.0]) if spacecraft["geostationary"]
                 else rng.choice([20.0, 36.0, 72.0, 125.0, 250.0, 500.0]))
    rolloff = rng.choice([0.05, 0.10, 0.20])
    if scenario == "NARROW_BANDWIDTH":
        symbol_rate = round(bandwidth / (1.0 + rolloff) * rng.uniform(1.08, 1.6), 4)
    else:
        symbol_rate = round(bandwidth / (1.0 + rolloff) * rng.uniform(0.6, 0.97), 4)

    if scenario == "MODCOD_TOO_HIGH":
        modcod = rng.choice(modcods[-5:])
    elif scenario == "MODCOD_TOO_LOW":
        modcod = rng.choice(modcods[:3])
    else:
        modcod = rng.choice(modcods)

    pointing = (round(rng.uniform(POINTING_LOSS_MAX_DB + 0.3, 5.5), 2)
                if scenario == "POINTING_SLOP" else round(rng.uniform(0.1, 1.4), 2))
    polarisation = round(rng.uniform(0.1, 0.8), 2)
    implementation = round(rng.uniform(0.3, 1.6), 2)

    rain_rate = station["rain_rate_001_mm_h"]
    if scenario in ("RAIN_FADED", "AVAILABILITY_MISS"):
        rain_rate = round(rain_rate * rng.uniform(1.5, 2.6), 1)

    # The quoted figure is for a reference carrier; a narrower one is planned at the
    # same power density, which is both how a payload is operated and what keeps the
    # flux at the surface inside the limit.
    occupied_mhz = symbol_rate * (1.0 + rolloff)
    density_offset = 10.0 * math.log10(max(occupied_mhz, 0.01)
                                       / EIRP_REFERENCE_BANDWIDTH_MHZ)
    eirp = round((spacecraft["transmit_eirp_dbw"] if direction == "DOWNLINK"
                  else station["transmit_eirp_dbw"]) + density_offset, 2)
    if scenario == "NEGATIVE_MARGIN":
        eirp = round(eirp - rng.uniform(14.0, 26.0), 2)
    elif scenario == "LOW_MARGIN":
        eirp = round(eirp - rng.uniform(6.0, 11.0), 2)
    elif scenario == "OVER_LICENCE":
        eirp = round(spacecraft["licensed_max_eirp_dbw"] + density_offset
                     + rng.uniform(0.5, 6.0), 2)
    elif scenario == "PFD_BREACH":
        eirp = round(eirp + rng.uniform(14.0, 26.0), 2)

    if scenario == "DOPPLER_EXTREME":
        radial = round(rng.uniform(6.0, 7.6) * rng.choice([-1.0, 1.0]), 4)
    elif spacecraft["geostationary"]:
        radial = round(rng.uniform(-0.004, 0.004), 5)
    else:
        radial = round(rng.uniform(-5.2, 5.2), 4)

    if scenario == "GSO_ARC_INTRUSION":
        arc_separation = round(rng.uniform(0.2, GSO_ARC_EXCLUSION_DEG - 0.3), 3)
    elif spacecraft["geostationary"]:
        arc_separation = 0.0
    else:
        arc_separation = round(rng.uniform(GSO_ARC_EXCLUSION_DEG + 0.5, 85.0), 3)

    duration = (rng.randint(45, 150) if scenario == "SHORT_CONTACT"
                else rng.randint(240, 1800) if not spacecraft["geostationary"]
                else rng.randint(900, 7200))
    # Contacts are spread over a week: a day's worth of 5,000 contacts would have every
    # station oversubscribed by construction and say nothing about which ones matter.
    start = anchor + timedelta(minutes=rng.randint(0, 7 * 1440), seconds=rng.randint(0, 59))
    deliverable = symbol_rate * modcod["bits_per_symbol"] * duration / 8000.0
    share = (rng.uniform(1.6, 4.5) if scenario == "SHORT_CONTACT"
             else rng.uniform(0.2, 0.9))
    volume = round(max(0.01, deliverable * share), 3)

    return {
        "link_id": f"LNK-{index + 900001}",
        "spacecraft_id": spacecraft["spacecraft_id"],
        "station_id": station["station_id"],
        "service": rng.choice(SERVICES),
        "band": band["band"],
        "direction": direction,
        "frequency_ghz": frequency,
        "modcod": modcod["modcod"],
        "bandwidth_mhz": bandwidth,
        "symbol_rate_msps": symbol_rate,
        "roll_off": rolloff,
        "elevation_deg": elevation,
        "transmit_eirp_dbw": eirp,
        "pointing_loss_db": pointing,
        "polarisation_loss_db": polarisation,
        "implementation_loss_db": implementation,
        "rain_rate_mm_h": rain_rate,
        "radial_velocity_km_s": radial,
        "gso_arc_separation_deg": arc_separation,
        "interferers": [],
        "contact_start_utc": iso_utc(start),
        "contact_duration_s": duration,
        "data_volume_gb": volume,
        "priority": rng.choices([1, 2, 3, 4], weights=[12, 28, 38, 22], k=1)[0],
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": [],
    }


# --------------------------------------------------------------------------- #
# Derived truth: the same budget the service computes                         #
# --------------------------------------------------------------------------- #
def evaluate(link: dict[str, Any], spacecraft: dict[str, Any], station: dict[str, Any],
             band: dict[str, Any], modcod: dict[str, Any]) -> dict[str, Any]:
    """The link budget, clear sky first and rain as an availability question.

    Subtracting the fade exceeded one hundredth of the year from every budget is the
    commonest way to get this wrong: it designs every link for 99.99 per cent, and above
    Ku in the tropics that fade is tens of decibels, so nothing ever closes. The honest
    order is the other way round -- close the link in clear sky, then ask what share of
    the year the margin covers the fade.
    """
    frequency = link["frequency_ghz"]
    elevation = link["elevation_deg"]
    distance = slant_range_km(spacecraft["altitude_km"], max(elevation, 0.1))
    fspl = free_space_loss_db(distance, frequency)
    gas = band["zenith_gaseous_attenuation_db"] / math.sin(math.radians(max(elevation, 1.0)))
    rain_001, gamma, effective_path = rain_attenuation_db(
        link["rain_rate_mm_h"], band["rain_coefficient_k"], band["rain_coefficient_alpha"],
        frequency, elevation, station["latitude_deg"], station["height_km"])

    # A station's figure of merit is not a constant: the aperture gain rises twenty-six
    # decibels between L band and Ka, so G/T is computed at the frequency in use from
    # the aperture and the published system noise temperature. A single quoted figure
    # would contradict the noise temperature at every band but one, and the
    # interference arithmetic would then disagree with the budget it is subtracted from.
    peak_gain, system_temperature = victim_receiver(station, frequency)
    g_over_t = (peak_gain - 10.0 * math.log10(system_temperature)
                if link["direction"] == "DOWNLINK"
                else spacecraft["receive_g_over_t_db_k"])
    clear_losses = link["pointing_loss_db"] + link["polarisation_loss_db"] + gas
    c_over_n0 = (link["transmit_eirp_dbw"] - fspl - clear_losses + g_over_t
                 - BOLTZMANN_DBW_K_HZ)
    symbol_rate_hz = link["symbol_rate_msps"] * 1e6
    es_n0 = c_over_n0 - 10.0 * math.log10(symbol_rate_hz)
    margin = es_n0 - modcod["required_es_n0_db"] - link["implementation_loss_db"]

    # ---- interference ------------------------------------------------------
    densities = []
    worst_separation = None
    for entry in link["interferers"]:
        off_axis = off_axis_gain_dbi(entry["topocentric_separation_deg"], peak_gain)
        path = free_space_loss_db(max(entry["slant_range_km"], 1.0), frequency)
        densities.append(entry["eirp_density_dbw_hz"] + off_axis - path)
        if worst_separation is None \
                or entry["topocentric_separation_deg"] < worst_separation:
            worst_separation = entry["topocentric_separation_deg"]
    aggregate = power_sum_db(densities)

    if aggregate is None:
        delta_t = 0.0
        delta_t_over_t = 0.0
        c_over_i = None
        c_over_n_plus_i = es_n0
    else:
        # The rise in the victim receiver's noise temperature, which is what the
        # coordination trigger is written in terms of. The aggregate is already the
        # power density at the receiver input, so the rise is that over Boltzmann's
        # constant and nothing else.
        delta_t = 10.0 ** ((aggregate - BOLTZMANN_DBW_K_HZ) / 10.0)
        delta_t_over_t = delta_t / system_temperature * 100.0
        carrier = link["transmit_eirp_dbw"] - fspl - clear_losses + peak_gain
        c_over_i = carrier - (aggregate + 10.0 * math.log10(symbol_rate_hz))
        c_over_n_plus_i = -10.0 * math.log10(10.0 ** (-es_n0 / 10.0)
                                             + 10.0 ** (-c_over_i / 10.0))
    margin_with_interference = (c_over_n_plus_i - modcod["required_es_n0_db"]
                                - link["implementation_loss_db"])

    # ---- what the margin buys against the rain -----------------------------
    availability = availability_percent(max(margin_with_interference, 0.0), rain_001,
                                        elevation, station["latitude_deg"])
    target_outage = max(AVAILABILITY_SEARCH_LOW_PCT,
                        100.0 - station["availability_target_pct"])
    rain_at_target = attenuation_at_percent(rain_001, target_outage, elevation,
                                            station["latitude_deg"])
    margin_at_target = margin_with_interference - rain_at_target

    # ---- bandwidth, timing and the regulator -------------------------------
    occupied = link["symbol_rate_msps"] * (1.0 + link["roll_off"])
    bit_rate_mbps = link["symbol_rate_msps"] * modcod["bits_per_symbol"]
    deliverable_gb = bit_rate_mbps * link["contact_duration_s"] / 8000.0
    doppler = doppler_khz(frequency, link["radial_velocity_km_s"])
    spreading = 10.0 * math.log10(4.0 * math.pi * (distance * 1000.0) ** 2)
    pfd = (link["transmit_eirp_dbw"] - spreading
           + 10.0 * math.log10(band["pfd_reference_bandwidth_hz"]
                               / max(occupied * 1e6, 1.0)))
    # The licence is written for a reference carrier, so the comparison is made at that
    # width rather than at whatever width this carrier happens to be.
    reference_eirp = link["transmit_eirp_dbw"] - 10.0 * math.log10(
        max(occupied, 0.01) / spacecraft["eirp_reference_bandwidth_mhz"])

    # ---- what the margin at the target availability would support ----------
    best_supported = None
    for candidate in MODCOD_TABLE:
        headroom = (margin_at_target + modcod["required_es_n0_db"] - candidate[2])
        if headroom >= MARGIN_FLOOR_DB:
            if best_supported is None or candidate[1] > best_supported[1]:
                best_supported = candidate
    return {
        "slant_range_km": distance, "free_space_loss_db": fspl,
        "gaseous_attenuation_db": gas, "rain_attenuation_001_db": rain_001,
        "specific_attenuation_db_km": gamma, "effective_path_km": effective_path,
        "clear_sky_losses_db": clear_losses, "c_over_n0_dbhz": c_over_n0,
        "es_n0_db": es_n0, "margin_db": margin, "peak_gain_dbi": peak_gain,
        "aggregate_interference_dbw_hz": aggregate,
        "victim": "GROUND_STATION" if link["direction"] == "DOWNLINK" else None,
        "system_noise_temperature_k": system_temperature,
        "worst_separation_deg": worst_separation, "delta_t_k": delta_t,
        "delta_t_over_t_pct": delta_t_over_t, "c_over_i_db": c_over_i,
        "es_n0_with_interference_db": c_over_n_plus_i,
        "margin_with_interference_db": margin_with_interference,
        "availability_pct": availability, "target_outage_pct": target_outage,
        "rain_attenuation_at_target_db": rain_at_target,
        "margin_at_target_db": margin_at_target,
        "occupied_bandwidth_mhz": occupied, "bit_rate_mbps": bit_rate_mbps,
        "deliverable_gb": deliverable_gb, "doppler_khz": doppler,
        "pfd_dbw_m2": pfd,
        "pfd_limit_dbw_m2": pfd_limit_db(band["pfd_limit_dbw_m2"], elevation),
        "reference_eirp_dbw": reference_eirp,
        "best_supported_modcod": None if best_supported is None else best_supported[0],
        "best_supported_bits": 0.0 if best_supported is None else best_supported[1],
    }


def derive_flags(link: dict[str, Any], spacecraft: dict[str, Any], station: dict[str, Any],
                 band: dict[str, Any], modcod: dict[str, Any], view: dict[str, Any],
                 antenna_contended: bool, spacecraft_clash: bool) -> list[str]:
    flags: list[str] = []
    if view["margin_with_interference_db"] < 0.0:
        flags.append("LINK_MARGIN_NEGATIVE")
    elif view["margin_with_interference_db"] < MARGIN_FLOOR_DB:
        flags.append("MARGIN_BELOW_POLICY")
    if view["availability_pct"] < station["availability_target_pct"]:
        flags.append("AVAILABILITY_TARGET_MISSED")
    if view["rain_attenuation_at_target_db"] \
            > max(0.0, view["margin_with_interference_db"]) * RAIN_SIZES_LINK_SHARE:
        flags.append("RAIN_FADE_DOMINATES")
    if link["elevation_deg"] < station["minimum_elevation_deg"]:
        flags.append("BELOW_ELEVATION_MASK")
    if link["elevation_deg"] > KEYHOLE_ELEVATION_DEG:
        flags.append("GROUND_STATION_KEYHOLE")
    if view["delta_t_over_t_pct"] > COORDINATION_DELTA_T_OVER_T_PCT:
        flags.append("COORDINATION_REQUIRED")
    if view["margin_db"] - view["margin_with_interference_db"] > INTERFERENCE_DEGRADATION_DB:
        flags.append("INTERFERENCE_DEGRADES_MARGIN")
    if band["shared_with_gso_arc"] and not spacecraft["geostationary"] \
            and link["gso_arc_separation_deg"] < GSO_ARC_EXCLUSION_DEG:
        flags.append("GSO_ARC_EXCLUSION_VIOLATED")
    if view["doppler_khz"] > station["doppler_tracking_khz"]:
        flags.append("DOPPLER_EXCEEDS_TRACKING")
    if view["occupied_bandwidth_mhz"] > link["bandwidth_mhz"]:
        flags.append("BANDWIDTH_INSUFFICIENT")
    if view["deliverable_gb"] < link["data_volume_gb"]:
        flags.append("CONTACT_TOO_SHORT_FOR_VOLUME")
    if view["margin_at_target_db"] < MARGIN_FLOOR_DB \
            and view["best_supported_modcod"] is not None:
        flags.append("MODCOD_TOO_AGGRESSIVE")
    if view["best_supported_bits"] - modcod["bits_per_symbol"] >= 2.0 \
            and view["margin_at_target_db"] - MARGIN_FLOOR_DB > MODCOD_HEADROOM_WASTED_DB:
        flags.append("MODCOD_TOO_CONSERVATIVE")
    if link["pointing_loss_db"] > POINTING_LOSS_MAX_DB:
        flags.append("POINTING_LOSS_EXCESSIVE")
    if link["band"] not in station["supported_bands"]:
        flags.append("BAND_NOT_SUPPORTED_BY_STATION")
    if link["direction"] == "DOWNLINK" \
            and view["reference_eirp_dbw"] > spacecraft["licensed_max_eirp_dbw"]:
        flags.append("EIRP_EXCEEDS_LICENCE")
    if view["pfd_dbw_m2"] > view["pfd_limit_dbw_m2"]:
        flags.append("PFD_LIMIT_EXCEEDED")
    if antenna_contended:
        flags.append("STATION_ANTENNAS_OVERSUBSCRIBED")
    if spacecraft_clash:
        flags.append("SPACECRAFT_DOUBLE_BOOKED")
    return sorted(set(flags))


def overlapping(a: dict[str, Any], b: dict[str, Any]) -> bool:
    a_start = datetime.fromisoformat(a["contact_start_utc"].replace("Z", "+00:00"))
    b_start = datetime.fromisoformat(b["contact_start_utc"].replace("Z", "+00:00"))
    a_end = a_start + timedelta(seconds=a["contact_duration_s"])
    b_end = b_start + timedelta(seconds=b["contact_duration_s"])
    return a_start < b_end and b_start < a_end


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    band_rows = build_bands()
    modcod_rows = build_modcods()
    spacecraft_rows = build_spacecraft(rng, band_rows)
    station_rows = build_ground_stations(rng, band_rows)
    bands = {b["band"]: b for b in band_rows}
    modcods = {m["modcod"]: m for m in modcod_rows}
    spacecraft = {s["spacecraft_id"]: s for s in spacecraft_rows}
    stations = {s["station_id"]: s for s in station_rows}

    shared_bands = [b for b in band_rows if b["shared_with_gso_arc"]]
    non_gso = [s for s in spacecraft_rows if not s["geostationary"]]
    single_antenna = [s for s in station_rows if s["antennas"] <= 2]

    scenarios = scenario_list(count)
    rng.shuffle(scenarios)
    links = []
    for index, scenario in enumerate(scenarios):
        if scenario == "GSO_ARC_INTRUSION":
            craft = rng.choice(non_gso)
            band = rng.choice(shared_bands)
        elif scenario == "DOPPLER_EXTREME":
            craft = rng.choice(non_gso)
            band = rng.choice([b for b in band_rows if b["downlink_ghz"] >= 12.0])
        else:
            craft = rng.choice(spacecraft_rows)
            band = bands[craft["primary_band"]]
        if scenario in ("ANTENNA_CONTENTION", "SPACECRAFT_CLASH"):
            narrow = [s for s in single_antenna if band["band"] in s["supported_bands"]]
            station = rng.choice(narrow or single_antenna or station_rows)
        elif scenario == "BAND_UNSUPPORTED":
            candidates = [s for s in station_rows if band["band"] not in s["supported_bands"]]
            station = rng.choice(candidates or station_rows)
        else:
            candidates = [s for s in station_rows if band["band"] in s["supported_bands"]]
            station = rng.choice(candidates or station_rows)
        links.append(build_link(rng, index, scenario, craft, station, band, modcod_rows,
                                anchor))

    # The contention scenarios are made true of the data by piling contacts onto one
    # station, and one spacecraft onto two stations, at the same moment.
    contention = [x for x in links if x["synthetic_scenario"] == "ANTENNA_CONTENTION"]
    if contention:
        anchor_link = contention[0]
        for other in contention:
            other["station_id"] = anchor_link["station_id"]
            other["contact_start_utc"] = anchor_link["contact_start_utc"]
            other["contact_duration_s"] = anchor_link["contact_duration_s"]
    clash = [x for x in links if x["synthetic_scenario"] == "SPACECRAFT_CLASH"]
    for first, second in zip(clash[0::2], clash[1::2]):
        second["spacecraft_id"] = first["spacecraft_id"]
        second["contact_start_utc"] = first["contact_start_utc"]
        second["contact_duration_s"] = first["contact_duration_s"]
        others = [s for s in station_rows
                  if s["station_id"] != first["station_id"]
                  and second["band"] in s["supported_bands"]]
        second["station_id"] = (others[0]["station_id"] if others
                                else first["station_id"])

    # The neighbours are attached last, because solving for a power density needs the
    # station the contact ended up at rather than the one it was drawn with.
    for link in links:
        attach_interferers(rng, link, spacecraft[link["spacecraft_id"]],
                           stations[link["station_id"]], bands[link["band"]],
                           modcods[link["modcod"]], spacecraft_rows)

    # ---- who is competing for what -----------------------------------------
    by_station: dict[str, list[dict[str, Any]]] = {}
    by_spacecraft: dict[str, list[dict[str, Any]]] = {}
    for link in links:
        by_station.setdefault(link["station_id"], []).append(link)
        by_spacecraft.setdefault(link["spacecraft_id"], []).append(link)
    contended: set[str] = set()
    for station_id, owned in by_station.items():
        limit = stations[station_id]["antennas"]
        for link in owned:
            concurrent = sum(1 for other in owned if overlapping(link, other))
            if concurrent > limit:
                contended.add(link["link_id"])
    clashing: set[str] = set()
    for craft_id, owned in by_spacecraft.items():
        for link in owned:
            for other in owned:
                if other["link_id"] != link["link_id"] \
                        and other["station_id"] != link["station_id"] \
                        and overlapping(link, other):
                    clashing.add(link["link_id"])
                    break

    for link in links:
        link["synthetic_expected_flags"] = derive_flags(
            link, spacecraft[link["spacecraft_id"]], stations[link["station_id"]],
            bands[link["band"]], modcods[link["modcod"]],
            evaluate(link, spacecraft[link["spacecraft_id"]], stations[link["station_id"]],
                     bands[link["band"]], modcods[link["modcod"]]),
            link["link_id"] in contended, link["link_id"] in clashing)

    policy = {
        "name": "Northwind Space network operations",
        "standard": "ITU-R P.618 (rain attenuation), P.838 (specific attenuation), "
                    "P.839 (rain height), P.676 (gaseous absorption), S.465 (reference "
                    "earth-station pattern), S.738 and Appendix 8 (the increase in noise "
                    "temperature that triggers coordination), Radio Regulations Article "
                    "21 (power flux-density limits), DVB-S2X modulation and coding.",
        "as_of_utc": iso_utc(anchor),
        "earth_radius_km": EARTH_RADIUS_KM,
        "boltzmann_dbw_k_hz": BOLTZMANN_DBW_K_HZ,
        "speed_of_light_km_s": SPEED_OF_LIGHT_KM_S,
        "geostationary_altitude_km": GSO_ALTITUDE_KM,
        "margin_floor_db": MARGIN_FLOOR_DB,
        "coordination_delta_t_over_t_pct": COORDINATION_DELTA_T_OVER_T_PCT,
        "gso_arc_exclusion_deg": GSO_ARC_EXCLUSION_DEG,
        "rain_sizes_link_share": RAIN_SIZES_LINK_SHARE,
        "doppler_tracking_khz": DOPPLER_TRACKING_KHZ,
        "keyhole_elevation_deg": KEYHOLE_ELEVATION_DEG,
        "pointing_loss_max_db": POINTING_LOSS_MAX_DB,
        "antenna_setup_seconds": ANTENNA_SETUP_SECONDS,
        "eirp_reference_bandwidth_mhz": EIRP_REFERENCE_BANDWIDTH_MHZ,
        "pfd_ramp_low_deg": PFD_RAMP_LOW_DEG,
        "pfd_ramp_high_deg": PFD_RAMP_HIGH_DEG,
        "pfd_ramp_db": PFD_RAMP_DB,
        "modcod_headroom_wasted_db": MODCOD_HEADROOM_WASTED_DB,
        "interference_degradation_db": INTERFERENCE_DEGRADATION_DB,
        "availability_search_low_pct": AVAILABILITY_SEARCH_LOW_PCT,
        "availability_search_high_pct": AVAILABILITY_SEARCH_HIGH_PCT,
        "notes": "Synthetic network. The propagation and antenna models are the real "
                 "recommendations; the constellations, the stations and the contacts are "
                 "invented.",
    }

    return {
        "policy": policy,
        "bands": band_rows,
        "modcods": modcod_rows,
        "spacecraft": spacecraft_rows,
        "ground_stations": station_rows,
        "links": links,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, physical plausibility."""
    bands = {b["band"]: b for b in body["bands"]}
    modcods = {m["modcod"]: m for m in body["modcods"]}
    spacecraft = {s["spacecraft_id"]: s for s in body["spacecraft"]}
    stations = {s["station_id"]: s for s in body["ground_stations"]}
    if len(spacecraft) != len(body["spacecraft"]):
        raise AssertionError("duplicate spacecraft_id")
    if len(stations) != len(body["ground_stations"]):
        raise AssertionError("duplicate station_id")
    for craft in body["spacecraft"]:
        if craft["altitude_km"] <= 0:
            raise AssertionError(f"{craft['spacecraft_id']}: an altitude at or below ground")
        if craft["eirp_reference_bandwidth_mhz"] <= 0:
            raise AssertionError(f"{craft['spacecraft_id']}: no reference bandwidth")
        if craft["licensed_max_eirp_dbw"] < craft["transmit_eirp_dbw"] - 1e-9:
            raise AssertionError(f"{craft['spacecraft_id']}: licensed below its own power")
        if craft["geostationary"] and abs(craft["altitude_km"] - GSO_ALTITUDE_KM) > 1.0:
            raise AssertionError(f"{craft['spacecraft_id']}: geostationary at the wrong "
                                 "altitude")
    for station in body["ground_stations"]:
        if not -90.0 <= station["latitude_deg"] <= 90.0:
            raise AssertionError(f"{station['station_id']}: an impossible latitude")
        if not station["supported_bands"]:
            raise AssertionError(f"{station['station_id']}: no supported bands")
        if station["antennas"] <= 0:
            raise AssertionError(f"{station['station_id']}: no antennas")
        if station["rain_rate_001_mm_h"] <= 0:
            raise AssertionError(f"{station['station_id']}: a non-positive rain rate")
    seen = set()
    for link in body["links"]:
        lid = link["link_id"]
        if lid in seen:
            raise AssertionError(f"duplicate link_id {lid}")
        seen.add(lid)
        if link["spacecraft_id"] not in spacecraft:
            raise AssertionError(f"{lid}: unknown spacecraft")
        if link["station_id"] not in stations:
            raise AssertionError(f"{lid}: unknown ground station")
        if link["band"] not in bands:
            raise AssertionError(f"{lid}: unknown band")
        if link["modcod"] not in modcods:
            raise AssertionError(f"{lid}: unknown modulation and coding")
        if not 0.0 < link["elevation_deg"] <= 90.0:
            raise AssertionError(f"{lid}: an impossible elevation")
        if link["symbol_rate_msps"] <= 0 or link["bandwidth_mhz"] <= 0:
            raise AssertionError(f"{lid}: a non-positive rate or bandwidth")
        if link["contact_duration_s"] <= 0:
            raise AssertionError(f"{lid}: a contact of no length")
        if link["data_volume_gb"] <= 0:
            raise AssertionError(f"{lid}: no data to move")
        expected = (bands[link["band"]]["downlink_ghz"] if link["direction"] == "DOWNLINK"
                    else bands[link["band"]]["uplink_ghz"])
        if abs(link["frequency_ghz"] - expected) > 1e-9:
            raise AssertionError(f"{lid}: the frequency does not match the band and "
                                 "direction")
        for entry in link["interferers"]:
            if entry["spacecraft_id"] not in spacecraft:
                raise AssertionError(f"{lid}: unknown interfering spacecraft")
            if not -140.0 <= entry["eirp_density_dbw_hz"] <= 10.0:
                raise AssertionError(f"{lid}: an implausible interfering power density")
            if not 0.0 < entry["topocentric_separation_deg"] <= 180.0:
                raise AssertionError(f"{lid}: an impossible separation angle")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "constellation_ops", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["links"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Synthetic constellation. The propagation, antenna and "
                                  "modulation models are the real recommendations; the "
                                  "network is invented."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    links = payload["links"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for link in links:
        scenarios[link["synthetic_scenario"]] = scenarios.get(link["synthetic_scenario"], 0) + 1
        for flag in link["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    interferers = sum(len(x["interferers"]) for x in links)
    volume = sum(x["data_volume_gb"] for x in links)
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"expected flags: {dict(sorted(flags.items()))}",
            f"{len(links)} contacts over {len(payload['spacecraft'])} spacecraft and "
            f"{len(payload['ground_stations'])} stations; {interferers:,} interference "
            f"entries; {volume:,.0f} GB planned"]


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
