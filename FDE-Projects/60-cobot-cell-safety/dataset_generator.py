"""
dataset_generator.py -- Collaborative Robot Cell Safety
=======================================================

Builds a validation campaign across 120 collaborative robot cells: 6,500 motion
segments on 26 real cobot models, each assessed against the biomechanical contact
limits for the body region it can reach, the protective separation distance its
sensing can hold, and the performance level its safety function actually achieves.

A collaborative application is not a robot. It is a robot, a tool, a workpiece, a
task and a person, and the question the standards ask is never "is this robot
safe" but "at what speed does this motion stop being safe for this part of this
body". That question has an exact answer: the contact model gives a maximum speed
per body region, the separation model gives a maximum speed per measured distance,
and the slower of the two is the speed the cell may run at.

Scenarios seeded into the campaign
----------------------------------
CLEAN                 a segment inside every limit
FORCE_QS              a clamping contact over the quasi-static force limit
PRESSURE_QS           a clamping contact over the quasi-static pressure limit
FORCE_TRANSIENT       a free impact over the transient force limit
PRESSURE_TRANSIENT    a free impact over the transient pressure limit
SPEED                 a speed above what the body region can take
PROHIBITED            a contact reachable at the head, face or neck
SEPARATION            a measured separation under the protective distance
STOPPING_TIME         a measured stopping time longer than declared
PL_SHORT              a safety function below the performance level required
CATEGORY              an architecture that cannot reach the level claimed
CCF                   a common cause failure score under sixty-five
MTTFD_CAP             a channel life declared above the hundred-year cap
DC_SHORT              diagnostic coverage too low for the architecture
PAYLOAD               a payload over the model's rating
REACH                 a task point outside the model's reach
SHARP_EDGE            a sharp geometry in the contact path
CLAMPING              a clamping geometry assessed only as a free impact
MEASURED              a validation measurement the model does not predict
HAND_GUIDING          hand guiding without an enabling device
UNRATED_SPEED         a reduced speed that is not safety rated
RESTART               an automatic restart after a protective stop
REPEATABILITY         a pose repeatability worse than the published figure

Every record carries ``synthetic_scenario`` and ``synthetic_expected_flags``. The
expected flags are derived by running the published formulae over each record's
own numbers -- never copied from the scenario label.
"""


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

DATASET_FILENAME = "cobot_cell_safety.json"
DEFAULT_COUNT = 6500
DEFAULT_SEED = 602026
SCHEMA_VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
CELL_COUNT = 120
# A transient contact -- a free impact the body can recoil from -- is allowed
# twice the quasi-static limit, and only for contacts shorter than half a second.
TRANSIENT_MULTIPLIER = 2.0
TRANSIENT_CONTACT_SECONDS = 0.5
# The walking speed the separation formula assumes for a person approaching the
# hazard, in millimetres a second.
HUMAN_APPROACH_SPEED_MM_S = 1600.0
# The mean time to dangerous failure of a single channel is capped before it is
# used, however good the component data is.
MTTFD_CAP_YEARS = 100.0
MTTFD_LOW_YEARS = 3.0
MTTFD_MEDIUM_YEARS = 10.0
MTTFD_HIGH_YEARS = 30.0
CCF_MINIMUM_SCORE = 65
MEASUREMENT_TOLERANCE = 0.20
REPEATABILITY_TOLERANCE = 1.25
STOPPING_TIME_TOLERANCE = 1.10
MAXIMUM_SPEED_ZONES = 6

# --------------------------------------------------------------------------- #
# Reference data                                                              #
# --------------------------------------------------------------------------- #
# The biomechanical limits of ISO/TS 15066 Annex A: twenty-nine specific body
# areas, each with the greatest pressure and force a quasi-static contact may
# apply, the effective spring constant of the tissue over the bone beneath it,
# and the effective mass of the body region.
# body region, specific area, maximum quasi-static pressure in newtons per square
# centimetre, maximum quasi-static force in newtons, spring constant in newtons
# per millimetre, effective mass in kilograms, whether contact is permitted at all
BODY_AREAS = [
    ("SKULL_AND_FOREHEAD", "Middle of forehead", 130, 130, 150, 4.4, False),
    ("SKULL_AND_FOREHEAD", "Temple", 110, 130, 150, 4.4, False),
    ("FACE", "Masticatory muscle", 110, 65, 75, 4.4, False),
    ("NECK", "Neck muscle", 140, 150, 50, 1.2, False),
    ("NECK", "Seventh neck muscle", 210, 150, 50, 1.2, False),
    ("BACK_AND_SHOULDERS", "Shoulder joint", 160, 210, 35, 40.0, True),
    ("BACK_AND_SHOULDERS", "Fifth lumbar vertebra", 210, 210, 35, 40.0, True),
    ("CHEST", "Sternum", 120, 140, 25, 40.0, True),
    ("CHEST", "Pectoral muscle", 170, 140, 25, 40.0, True),
    ("ABDOMEN", "Abdominal muscle", 140, 110, 10, 40.0, True),
    ("PELVIS", "Pelvic bone", 210, 180, 25, 40.0, True),
    ("UPPER_ARMS_AND_ELBOW_JOINTS", "Deltoid muscle", 190, 150, 30, 3.0, True),
    ("UPPER_ARMS_AND_ELBOW_JOINTS", "Humerus", 220, 150, 30, 3.0, True),
    ("LOWER_ARMS_AND_WRIST_JOINTS", "Radial bone", 190, 160, 40, 2.0, True),
    ("LOWER_ARMS_AND_WRIST_JOINTS", "Forearm muscle", 180, 160, 40, 2.0, True),
    ("LOWER_ARMS_AND_WRIST_JOINTS", "Arm nerve", 180, 160, 40, 2.0, True),
    ("HANDS_AND_FINGERS", "Forefinger pad, dominant", 300, 140, 75, 0.6, True),
    ("HANDS_AND_FINGERS", "Forefinger pad, non-dominant", 270, 140, 75, 0.6, True),
    ("HANDS_AND_FINGERS", "Forefinger end joint, dominant", 280, 140, 75, 0.6,
     True),
    ("HANDS_AND_FINGERS", "Forefinger end joint, non-dominant", 220, 140, 75, 0.6,
     True),
    ("HANDS_AND_FINGERS", "Thenar eminence", 200, 140, 75, 0.6, True),
    ("HANDS_AND_FINGERS", "Palm, dominant", 260, 140, 75, 0.6, True),
    ("HANDS_AND_FINGERS", "Palm, non-dominant", 260, 140, 75, 0.6, True),
    ("HANDS_AND_FINGERS", "Back of the hand, dominant", 200, 140, 75, 0.6, True),
    ("HANDS_AND_FINGERS", "Back of the hand, non-dominant", 190, 140, 75, 0.6,
     True),
    ("THIGHS_AND_KNEES", "Thigh muscle", 250, 220, 50, 75.0, True),
    ("THIGHS_AND_KNEES", "Kneecap", 220, 220, 50, 75.0, True),
    ("LOWER_LEGS", "Middle of shin", 220, 130, 60, 75.0, True),
    ("LOWER_LEGS", "Calf muscle", 210, 130, 60, 75.0, True),
]

# Published specifications of collaborative robots in current production.
# model, maker, reach in millimetres, rated payload in kilograms, robot mass in
# kilograms, pose repeatability to ISO 9283 in millimetres, maximum tool centre
# point speed in millimetres a second, axes, category 1 stopping time in seconds,
# category 1 stopping distance in millimetres
ROBOT_MODELS = [
    ("UR3e", "Universal Robots", 500, 3.0, 11.2, 0.03, 1000, 6, 0.40, 200),
    ("UR5e", "Universal Robots", 850, 5.0, 20.6, 0.03, 1000, 6, 0.42, 250),
    ("UR10e", "Universal Robots", 1300, 12.5, 33.5, 0.05, 1000, 6, 0.50, 350),
    ("UR16e", "Universal Robots", 900, 16.0, 33.1, 0.05, 1000, 6, 0.48, 320),
    ("UR20", "Universal Robots", 1750, 20.0, 64.0, 0.05, 2000, 6, 0.55, 520),
    ("UR30", "Universal Robots", 1300, 30.0, 63.5, 0.10, 1000, 6, 0.52, 400),
    ("Panda", "Franka Emika", 855, 3.0, 18.0, 0.10, 2000, 7, 0.35, 230),
    ("LBR iiwa 7 R800", "KUKA", 800, 7.0, 23.9, 0.10, 2000, 7, 0.38, 260),
    ("LBR iiwa 14 R820", "KUKA", 820, 14.0, 29.9, 0.10, 2000, 7, 0.42, 300),
    ("GoFa CRB 15000-5", "ABB", 950, 5.0, 27.0, 0.02, 2200, 6, 0.40, 300),
    ("GoFa CRB 15000-10", "ABB", 1270, 10.0, 53.0, 0.02, 2200, 6, 0.46, 380),
    ("GoFa CRB 15000-12", "ABB", 1270, 12.0, 54.0, 0.02, 2200, 6, 0.48, 400),
    ("SWIFTI CRB 1100-4", "ABB", 580, 4.0, 21.0, 0.01, 5000, 6, 0.30, 420),
    ("CRX-10iA", "FANUC", 1249, 10.0, 39.0, 0.04, 1000, 6, 0.45, 290),
    ("CRX-20iA/L", "FANUC", 1889, 20.0, 75.0, 0.05, 1000, 6, 0.55, 430),
    ("CRX-25iA", "FANUC", 1889, 25.0, 115.0, 0.05, 1000, 6, 0.58, 460),
    ("CR-35iB", "FANUC", 1813, 35.0, 990.0, 0.03, 750, 6, 0.60, 380),
    ("M0609", "Doosan Robotics", 900, 6.0, 27.0, 0.03, 1000, 6, 0.40, 250),
    ("M1013", "Doosan Robotics", 1300, 10.0, 33.0, 0.05, 1000, 6, 0.46, 320),
    ("H2017", "Doosan Robotics", 1700, 20.0, 78.0, 0.10, 1000, 6, 0.54, 420),
    ("TM5-900", "Techman Robot", 900, 4.0, 22.6, 0.05, 1400, 6, 0.40, 280),
    ("TM12", "Techman Robot", 1300, 12.0, 33.3, 0.10, 1300, 6, 0.48, 340),
    ("TM16", "Techman Robot", 1100, 16.0, 32.8, 0.10, 1300, 6, 0.46, 330),
    ("i5", "AUBO Robotics", 886, 5.0, 24.0, 0.02, 2800, 6, 0.38, 410),
    ("KR810", "Kassow Robots", 850, 10.0, 23.5, 0.10, 2500, 7, 0.36, 380),
    ("HC10DTP", "Yaskawa", 1200, 10.0, 47.0, 0.10, 1000, 6, 0.50, 330),
]

# The four collaborative operations of ISO/TS 15066 clause 5.
COLLABORATIVE_MODES = [
    ("SAFETY_RATED_MONITORED_STOP",
     "The robot holds position while the operator is in the collaborative "
     "workspace; motion resumes only when the operator has left."),
    ("HAND_GUIDING",
     "The operator moves the robot directly through a hand-guiding device, which "
     "must carry an enabling device and an emergency stop."),
    ("SPEED_AND_SEPARATION_MONITORING",
     "The robot and the operator may move at the same time, provided the "
     "protective separation distance is maintained at every instant."),
    ("POWER_AND_FORCE_LIMITING",
     "Contact is permitted, provided neither the force nor the pressure it "
     "applies exceeds what the body region can take."),
]

# ISO 13849-1 performance levels and the bands of average probability of a
# dangerous failure per hour they correspond to.
PERFORMANCE_LEVELS = [
    ("a", 1e-5, 1e-4), ("b", 3e-6, 1e-5), ("c", 1e-6, 3e-6),
    ("d", 1e-7, 1e-6), ("e", 1e-8, 1e-7),
]
PERFORMANCE_LEVEL_ORDER = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}

# The designated architectures, and the highest level each can reach.
CATEGORIES = [
    ("B", "A single channel; a fault leads to the loss of the safety function.",
     "d", False),
    ("1", "A single channel built from well-tried components and principles.",
     "c", False),
    ("2", "A single channel whose safety function is checked at intervals.", "d",
     True),
    ("3", "Two channels; a single fault does not lose the safety function.", "e",
     True),
    ("4", "Two channels with fault accumulation detected.", "e", True),
]

# The simplified method of ISO 13849-1: the level that follows from the
# architecture, the channel lifetime band and the diagnostic coverage band.
# A combination that is not listed is not a permitted design.
PL_LOOKUP = [
    ("B", "LOW", "NONE", "a"), ("B", "MEDIUM", "NONE", "b"),
    ("1", "HIGH", "NONE", "c"),
    ("2", "LOW", "LOW", "a"), ("2", "MEDIUM", "LOW", "b"),
    ("2", "HIGH", "LOW", "c"),
    ("2", "LOW", "MEDIUM", "b"), ("2", "MEDIUM", "MEDIUM", "c"),
    ("2", "HIGH", "MEDIUM", "d"),
    ("3", "LOW", "LOW", "b"), ("3", "MEDIUM", "LOW", "c"),
    ("3", "HIGH", "LOW", "d"),
    ("3", "LOW", "MEDIUM", "c"), ("3", "MEDIUM", "MEDIUM", "d"),
    ("3", "HIGH", "MEDIUM", "d"),
    ("4", "HIGH", "HIGH", "e"),
]

# The risk graph of ISO 13849-1 Annex A: severity, frequency of exposure and the
# possibility of avoiding the harm give the level a safety function must reach.
RISK_GRAPH = [
    ("S1", "F1", "P1", "a"), ("S1", "F1", "P2", "b"),
    ("S1", "F2", "P1", "b"), ("S1", "F2", "P2", "c"),
    ("S2", "F1", "P1", "c"), ("S2", "F1", "P2", "d"),
    ("S2", "F2", "P1", "d"), ("S2", "F2", "P2", "e"),
]

MTTFD_BANDS = [("LOW", 3.0, 10.0), ("MEDIUM", 10.0, 30.0),
               ("HIGH", 30.0, 100.0)]
DC_BANDS = [("NONE", 0.0, 60.0), ("LOW", 60.0, 90.0), ("MEDIUM", 90.0, 99.0),
            ("HIGH", 99.0, 100.0)]

# The intrusion distance of ISO 13855, by what the sensing system can resolve.
DETECTION_RESOLUTIONS = [
    ("FINGER", 14.0, 0.0), ("HAND", 30.0, 128.0), ("ARM", 70.0, 850.0),
    ("BODY", 200.0, 850.0), ("APPROACH_PLANE", 400.0, 1200.0),
]

CELL_FIRST = ["Aldgate", "Birchwood", "Cransley", "Deepdene", "Eastgarth",
              "Foxholes", "Glenridge", "Havercroft", "Innsworth", "Jesmond",
              "Kingsmead", "Lythcote", "Monksilver", "Newbarrow", "Oakvale",
              "Pinfold", "Quarrydene", "Ravensholt", "Stapleford", "Tilbrook"]
CELL_PROCESS = ["ASSEMBLY", "MACHINE_TENDING", "PALLETISING", "SCREWDRIVING",
                "INSPECTION", "DISPENSING", "POLISHING", "PACKAGING"]

SCENARIO_WEIGHTS = [
    ("CLEAN", 1700), ("FORCE_QS", 250), ("PRESSURE_QS", 250),
    ("FORCE_TRANSIENT", 240), ("PRESSURE_TRANSIENT", 240), ("SPEED", 280),
    ("PROHIBITED", 230), ("SEPARATION", 300), ("STOPPING_TIME", 220),
    ("PL_SHORT", 280), ("CATEGORY", 220), ("CCF", 230), ("MTTFD_CAP", 210),
    ("DC_SHORT", 220), ("PAYLOAD", 230), ("REACH", 220), ("SHARP_EDGE", 230),
    ("CLAMPING", 230), ("MEASURED", 240), ("HAND_GUIDING", 220),
    ("UNRATED_SPEED", 230), ("RESTART", 210), ("REPEATABILITY", 220),
]

EXPECTED_FLAG_CODES = (
    "QUASI_STATIC_FORCE_EXCEEDED", "QUASI_STATIC_PRESSURE_EXCEEDED",
    "TRANSIENT_FORCE_EXCEEDED", "TRANSIENT_PRESSURE_EXCEEDED",
    "SPEED_ABOVE_BIOMECHANICAL_LIMIT", "CONTACT_WITH_PROHIBITED_REGION",
    "SEPARATION_DISTANCE_INSUFFICIENT", "STOPPING_TIME_EXCEEDS_DECLARED",
    "PERFORMANCE_LEVEL_BELOW_REQUIRED", "ARCHITECTURE_CANNOT_REACH_LEVEL",
    "CCF_SCORE_BELOW_MINIMUM", "MTTFD_ABOVE_CAP",
    "DIAGNOSTIC_COVERAGE_INSUFFICIENT", "PAYLOAD_EXCEEDS_RATING",
    "REACH_EXCEEDED", "SHARP_EDGE_IN_CONTACT_PATH",
    "CLAMPING_ASSESSED_AS_TRANSIENT", "MEASUREMENT_DISAGREES_WITH_MODEL",
    "HAND_GUIDING_WITHOUT_ENABLING_DEVICE", "SPEED_LIMIT_NOT_SAFETY_RATED",
    "RESTART_NOT_PREVENTED", "REPEATABILITY_OUT_OF_SPECIFICATION",
)


# --------------------------------------------------------------------------- #
# The contact and separation models (identical to the service's)              #
# --------------------------------------------------------------------------- #
def effective_mass_kg(robot_moving_mass_kg: float, payload_kg: float,
                      body_mass_kg: float) -> float:
    """The reduced mass of the two-body model in ISO/TS 15066 Annex A.

    A collision is not the robot hitting the person: it is two masses meeting,
    and what matters is the mass they share. The robot side counts half the
    moving mass plus the whole payload, because only part of the arm is behind
    the tool at the moment of contact; the body side is the effective mass of the
    region, which for a finger is six hundred grams and for a thigh is
    seventy-five kilograms. The reduced mass is dominated by whichever is
    smaller, which is why a light robot is not automatically a safe one and a
    finger is the hardest case in the table.
    """
    robot_side = robot_moving_mass_kg / 2.0 + payload_kg
    if robot_side <= 0.0 or body_mass_kg <= 0.0:
        return 0.0
    return 1.0 / (1.0 / body_mass_kg + 1.0 / robot_side)


def contact_force_n(speed_mm_s: float, reduced_mass_kg: float,
                    spring_n_per_mm: float) -> float:
    """The force a free impact applies, from the spring-mass model.

    The energy of the impact goes into compressing the tissue, and the tissue is
    modelled as a spring. Equating the two gives a force proportional to the
    speed and to the square root of the mass and the stiffness -- not to the
    speed squared, which is the energy. Halving the speed halves the force and
    quarters the energy, and the limits in the table are on both.
    """
    speed = speed_mm_s / 1000.0
    stiffness = spring_n_per_mm * 1000.0
    return speed * math.sqrt(max(0.0, reduced_mass_kg) * stiffness)


def transferred_energy_j(speed_mm_s: float, reduced_mass_kg: float) -> float:
    speed = speed_mm_s / 1000.0
    return 0.5 * reduced_mass_kg * speed * speed


def maximum_energy_j(force_limit_n: float, spring_n_per_mm: float) -> float:
    stiffness = spring_n_per_mm * 1000.0
    if stiffness <= 0.0:
        return 0.0
    return force_limit_n * force_limit_n / (2.0 * stiffness)


def maximum_speed_mm_s(force_limit_n: float, reduced_mass_kg: float,
                       spring_n_per_mm: float) -> float:
    """The fastest this robot may approach this body region.

    The inverse of the force model, and the number a cell is actually designed
    to: every other speed in the application has to be below it.
    """
    stiffness = spring_n_per_mm * 1000.0
    product = max(0.0, reduced_mass_kg) * stiffness
    if product <= 0.0:
        return 0.0
    return force_limit_n / math.sqrt(product) * 1000.0


def contact_pressure_n_cm2(force_n: float, contact_area_cm2: float) -> float:
    if contact_area_cm2 <= 0.0:
        return 0.0
    return force_n / contact_area_cm2


def protective_separation_mm(human_speed_mm_s: float, robot_speed_mm_s: float,
                             reaction_time_s: float, stopping_time_s: float,
                             intrusion_mm: float, operator_uncertainty_mm: float,
                             robot_uncertainty_mm: float) -> float:
    """The distance speed and separation monitoring has to hold.

    Six terms, and every one of them is somebody moving or somebody not knowing
    exactly where anybody is. The operator keeps walking for the whole of the
    system's reaction time and the robot's stopping time; the robot keeps moving
    for the reaction time and then decelerates through the stopping time; the
    sensing system cannot see a limb until it is a certain depth into the field;
    and neither position is known exactly. Leave any term out and the distance
    comes out short in a way that only shows up when somebody is hurt.
    """
    operator = human_speed_mm_s * (reaction_time_s + stopping_time_s)
    robot_before_stop = robot_speed_mm_s * reaction_time_s
    robot_stopping = robot_speed_mm_s * stopping_time_s / 2.0
    return (operator + robot_before_stop + robot_stopping + intrusion_mm
            + operator_uncertainty_mm + robot_uncertainty_mm)


def maximum_speed_for_separation_mm_s(separation_mm: float,
                                      human_speed_mm_s: float,
                                      reaction_time_s: float,
                                      stopping_time_s: float,
                                      intrusion_mm: float,
                                      operator_uncertainty_mm: float,
                                      robot_uncertainty_mm: float) -> float:
    """The fastest the robot may move at a given measured separation.

    The exact inverse of the distance formula. It is the useful direction: a cell
    does not choose a separation and ask what speed it allows, it measures a
    separation every cycle and has to know, at once, what speed that permits.
    """
    fixed = (human_speed_mm_s * (reaction_time_s + stopping_time_s)
             + intrusion_mm + operator_uncertainty_mm + robot_uncertainty_mm)
    divisor = reaction_time_s + stopping_time_s / 2.0
    if divisor <= 0.0:
        return 0.0
    return max(0.0, (separation_mm - fixed) / divisor)


def band_for(value: float, bands: list[tuple[str, float, float]]) -> str:
    for name, low, high in bands:
        if low <= value < high:
            return name
    if value >= bands[-1][1]:
        return bands[-1][0]
    return bands[0][0]


def mttfd_band(years: float) -> str | None:
    """The channel lifetime band, which is undefined below three years."""
    if years < MTTFD_LOW_YEARS:
        return None
    if years < MTTFD_MEDIUM_YEARS:
        return "LOW"
    if years < MTTFD_HIGH_YEARS:
        return "MEDIUM"
    return "HIGH"


def dc_band(percent: float) -> str:
    if percent < 60.0:
        return "NONE"
    if percent < 90.0:
        return "LOW"
    if percent < 99.0:
        return "MEDIUM"
    return "HIGH"


def achieved_level(category: str, lifetime_band: str | None,
                   coverage_band: str) -> str | None:
    """The level the simplified method gives, or nothing where it gives none.

    The method is a table and not a formula, and the gaps in the table are the
    point: an architecture with no diagnostics and a short-lived channel is not a
    design that reaches a lower level, it is a design the method refuses to score
    at all.
    """
    if lifetime_band is None:
        return None
    for row_category, row_lifetime, row_coverage, level in PL_LOOKUP:
        if (row_category, row_lifetime, row_coverage) \
                == (category, lifetime_band, coverage_band):
            return level
    return None


def required_level(severity: str, frequency: str, avoidance: str) -> str:
    for row_severity, row_frequency, row_avoidance, level in RISK_GRAPH:
        if (row_severity, row_frequency, row_avoidance) \
                == (severity, frequency, avoidance):
            return level
    return "e"


# --------------------------------------------------------------------------- #
# Reference section builders                                                  #
# --------------------------------------------------------------------------- #
def build_body_areas() -> list[dict[str, Any]]:
    out = []
    for index, (region, area, pressure, force, spring, mass,
                permitted) in enumerate(BODY_AREAS):
        out.append({
            "body_area_id": f"BA-{index + 1:02d}",
            "body_region": region, "specific_area": area,
            "quasi_static_pressure_n_cm2": pressure,
            "quasi_static_force_n": force,
            "spring_constant_n_per_mm": spring,
            "effective_mass_kg": mass,
            "contact_permitted": permitted,
            "note": f"{area}: up to {pressure} newtons a square centimetre and "
                    f"{force} newtons in a clamping contact, on tissue of "
                    f"{spring} newtons a millimetre over an effective "
                    f"{mass} kilograms."
                    + ("" if permitted
                       else " Contact with this region is not permitted in a "
                            "power and force limited application at all."),
        })
    return out


def build_robot_models() -> list[dict[str, Any]]:
    out = []
    for (model, maker, reach, payload, mass, repeatability, speed, axes,
         stopping_time, stopping_distance) in ROBOT_MODELS:
        out.append({
            "model": model, "manufacturer": maker, "reach_mm": reach,
            "rated_payload_kg": payload, "mass_kg": mass,
            "repeatability_mm": repeatability,
            "maximum_tcp_speed_mm_s": speed, "axes": axes,
            "category_1_stopping_time_s": stopping_time,
            "category_1_stopping_distance_mm": stopping_distance,
            "note": f"{maker} {model}: {reach} mm reach, {payload} kg payload, "
                    f"{mass} kg, repeatability {repeatability} mm to ISO 9283, "
                    f"category 1 stop in {stopping_time} s.",
        })
    return out


def build_modes() -> list[dict[str, Any]]:
    return [{"mode": name, "note": note} for name, note in COLLABORATIVE_MODES]


def build_performance_levels() -> list[dict[str, Any]]:
    return [{"level": level, "pfhd_from": low, "pfhd_to": high,
             "note": f"Performance level {level}: between {low:.0e} and "
                     f"{high:.0e} dangerous failures an hour."}
            for level, low, high in PERFORMANCE_LEVELS]


def build_categories() -> list[dict[str, Any]]:
    return [{"category": name, "architecture": note,
             "highest_level": highest, "diagnostics_required": diagnostics,
             "note": f"Category {name}: {note} It cannot be scored above "
                     f"performance level {highest}."}
            for name, note, highest, diagnostics in CATEGORIES]


def build_pl_lookup() -> list[dict[str, Any]]:
    return [{"category": category, "mttfd_band": lifetime,
             "dc_band": coverage, "level": level,
             "note": f"Category {category} with a {lifetime.lower()} channel "
                     f"lifetime and {coverage.lower()} diagnostic coverage "
                     f"reaches performance level {level}."}
            for category, lifetime, coverage, level in PL_LOOKUP]


def build_risk_graph() -> list[dict[str, Any]]:
    meaning = {"S1": "a reversible injury", "S2": "an irreversible injury",
               "F1": "seldom or briefly exposed", "F2": "frequently exposed",
               "P1": "the harm can usually be avoided",
               "P2": "the harm can scarcely be avoided"}
    return [{"severity": severity, "frequency": frequency,
             "avoidance": avoidance, "required_level": level,
             "note": f"{meaning[severity]}, {meaning[frequency]}, "
                     f"{meaning[avoidance]}: performance level {level} is "
                     "required."}
            for severity, frequency, avoidance, level in RISK_GRAPH]


def build_bands() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lifetimes = [{"band": name, "years_from": low, "years_to": high,
                  "note": f"A channel lifetime of {low} to {high} years is "
                          f"{name.lower()}."}
                 for name, low, high in MTTFD_BANDS]
    coverage = [{"band": name, "percent_from": low, "percent_to": high,
                 "note": f"Diagnostic coverage of {low} to {high} per cent is "
                         f"{name.lower()}."}
                for name, low, high in DC_BANDS]
    return lifetimes, coverage


def build_resolutions() -> list[dict[str, Any]]:
    return [{"detection_resolution": name, "resolution_mm": resolution,
             "intrusion_distance_mm": intrusion,
             "note": f"{name.replace('_', ' ').title()} detection at "
                     f"{resolution} mm resolution carries an intrusion distance "
                     f"of {intrusion} mm."}
            for name, resolution, intrusion in DETECTION_RESOLUTIONS]


def build_cells(rng: random.Random,
                models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for index in range(CELL_COUNT):
        first = CELL_FIRST[index % len(CELL_FIRST)]
        process = CELL_PROCESS[(index // len(CELL_FIRST)) % len(CELL_PROCESS)]
        model = rng.choice(models)
        resolution = rng.choice(DETECTION_RESOLUTIONS)
        out.append({
            "cell_id": f"CELL-{index + 500:04d}",
            "name": f"{first} {process.title().replace('_', ' ')} "
                    f"{index + 1:03d}",
            "process": process,
            "robot_model": model["model"],
            "detection_resolution": resolution[0],
            "intrusion_distance_mm": resolution[2],
            "sensor_reaction_time_s": round(rng.uniform(0.05, 0.28), 3),
            "operator_uncertainty_mm": round(rng.uniform(20.0, 120.0), 1),
            "robot_uncertainty_mm": round(rng.uniform(5.0, 45.0), 1),
            "human_approach_speed_mm_s": HUMAN_APPROACH_SPEED_MM_S,
            "speed_zone_budget": rng.randint(2, MAXIMUM_SPEED_ZONES),
            "note": f"{first}: {process.lower().replace('_', ' ')} on a "
                    f"{model['manufacturer']} {model['model']}, "
                    f"{resolution[0].lower().replace('_', ' ')} detection.",
        })
    return out


# --------------------------------------------------------------------------- #
# The record set: one row per motion segment                                  #
# --------------------------------------------------------------------------- #
AREA_WEIGHTS = {"HANDS_AND_FINGERS": 30, "LOWER_ARMS_AND_WRIST_JOINTS": 18,
                "UPPER_ARMS_AND_ELBOW_JOINTS": 12, "CHEST": 8, "ABDOMEN": 7,
                "BACK_AND_SHOULDERS": 7, "PELVIS": 6, "THIGHS_AND_KNEES": 6,
                "LOWER_LEGS": 4, "SKULL_AND_FOREHEAD": 1, "FACE": 1, "NECK": 1}
MODE_WEIGHTS = {"POWER_AND_FORCE_LIMITING": 52,
                "SPEED_AND_SEPARATION_MONITORING": 28,
                "SAFETY_RATED_MONITORED_STOP": 12, "HAND_GUIDING": 8}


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


def pick_area(rng: random.Random, areas: list[dict[str, Any]],
              scenario: str) -> dict[str, Any]:
    if scenario == "PROHIBITED":
        pool = [area for area in areas if not area["contact_permitted"]]
        return rng.choice(pool)
    if scenario == "FORCE_TRANSIENT":
        # A transient contact only breaches the *force* limit where the body
        # region is heavy enough that the speed it takes is a speed a cobot can
        # actually reach. On a hand the force limit is unreachable and the
        # pressure limit binds instead, which is why hands are a pressure
        # problem and torsos are a force problem.
        heavy = [area for area in areas if area["contact_permitted"]
                 and area["effective_mass_kg"] >= 30.0]
        if heavy:
            return rng.choice(heavy)
    pool = [area for area in areas if area["contact_permitted"]]
    weights = [AREA_WEIGHTS[area["body_region"]] for area in pool]
    return rng.choices(pool, weights=weights, k=1)[0]


def pick_safety_function(rng: random.Random,
                         scenario: str) -> dict[str, Any]:
    """Choose an architecture, a channel lifetime and a coverage.

    The combination is chosen to land where the scenario needs it rather than at
    random, because the simplified method has holes in it: most random triples do
    not score at all, and a file full of unscoreable designs says nothing about
    the ones that are merely inadequate.
    """
    severity = rng.choices(["S1", "S2"], weights=[35, 65], k=1)[0]
    frequency = rng.choices(["F1", "F2"], weights=[30, 70], k=1)[0]
    avoidance = rng.choices(["P1", "P2"], weights=[62, 38], k=1)[0]
    needed = required_level(severity, frequency, avoidance)
    order = PERFORMANCE_LEVEL_ORDER
    highest = {name: level for name, _, level, _ in CATEGORIES}

    if scenario == "CATEGORY":
        options = [row for row in PL_LOOKUP
                   if order[highest[row[0]]] < order[needed]]
        if not options:
            severity, frequency, avoidance = "S2", "F2", "P2"
            needed = "e"
            options = [row for row in PL_LOOKUP
                       if order[highest[row[0]]] < order[needed]]
    elif scenario == "PL_SHORT":
        options = [row for row in PL_LOOKUP if order[row[3]] < order[needed]]
        if not options:
            severity, frequency, avoidance = "S2", "F2", "P2"
            needed = "e"
            options = [row for row in PL_LOOKUP if order[row[3]] < order[needed]]
    else:
        options = [row for row in PL_LOOKUP if order[row[3]] >= order[needed]]
        if not options:
            severity, frequency, avoidance = "S1", "F1", "P1"
            needed = "a"
            options = [row for row in PL_LOOKUP if order[row[3]] >= order[needed]]
    category, lifetime, coverage, _ = rng.choice(options)

    bounds = {name: (low, high) for name, low, high in MTTFD_BANDS}
    low, high = bounds[lifetime]
    years = round(rng.uniform(low + 0.5, high - 0.5), 2)
    coverage_bounds = {name: (floor, ceiling) for name, floor, ceiling in DC_BANDS}
    floor, ceiling = coverage_bounds[coverage]
    percent = round(rng.uniform(floor + 0.5, min(ceiling, 99.9) - 0.1), 2)
    score = rng.randint(65, 100)

    if scenario == "MTTFD_CAP":
        years = round(rng.uniform(MTTFD_CAP_YEARS + 20.0, 600.0), 2)
    elif scenario == "CCF" and category in ("2", "3", "4"):
        score = rng.randint(25, CCF_MINIMUM_SCORE - 1)
    elif scenario == "CCF":
        category, lifetime, coverage = "3", "HIGH", "MEDIUM"
        years = round(rng.uniform(30.5, 99.0), 2)
        percent = round(rng.uniform(90.5, 98.9), 2)
        score = rng.randint(25, CCF_MINIMUM_SCORE - 1)
    elif scenario == "DC_SHORT":
        if category == "4":
            percent = round(rng.uniform(90.5, 98.9), 2)
        else:
            category = rng.choice(["2", "3"])
            percent = round(rng.uniform(5.0, 59.0), 2)
    return {"category": category, "mttfd_years": years,
            "diagnostic_coverage_pct": percent, "ccf_score": score,
            "severity": severity, "frequency": frequency,
            "avoidance": avoidance}


def build_operations(rng: random.Random, cells: list[dict[str, Any]],
                     models: list[dict[str, Any]], areas: list[dict[str, Any]],
                     count: int, anchor: datetime) -> list[dict[str, Any]]:
    """One row per motion segment, shaped by the scenario it carries."""
    by_model = {model["model"]: model for model in models}
    queue = scenario_queue(count, rng)
    cursor = 0
    base, extra = divmod(count, len(cells))
    out: list[dict[str, Any]] = []
    index = 0
    day = anchor.date()

    for position, cell in enumerate(cells):
        wanted = base + (1 if position < extra else 0)
        model = by_model[cell["robot_model"]]
        for segment in range(wanted):
            scenario = queue[cursor % len(queue)]
            cursor += 1
            area = pick_area(rng, areas, scenario)

            if scenario in ("FORCE_QS", "PRESSURE_QS", "CLAMPING"):
                mode = "POWER_AND_FORCE_LIMITING"
            elif scenario in ("FORCE_TRANSIENT", "PRESSURE_TRANSIENT", "SPEED",
                              "PROHIBITED", "SHARP_EDGE", "MEASURED"):
                mode = "POWER_AND_FORCE_LIMITING"
            elif scenario in ("SEPARATION", "STOPPING_TIME"):
                mode = "SPEED_AND_SEPARATION_MONITORING"
            elif scenario == "HAND_GUIDING":
                mode = "HAND_GUIDING"
            elif scenario == "RESTART":
                mode = rng.choice(["SAFETY_RATED_MONITORED_STOP",
                                   "SPEED_AND_SEPARATION_MONITORING"])
            elif scenario == "UNRATED_SPEED":
                mode = rng.choice(["POWER_AND_FORCE_LIMITING",
                                   "SPEED_AND_SEPARATION_MONITORING",
                                   "HAND_GUIDING"])
            else:
                mode = rng.choices(list(MODE_WEIGHTS),
                                   weights=list(MODE_WEIGHTS.values()), k=1)[0]

            quasi_static = scenario in ("FORCE_QS", "PRESSURE_QS") \
                or (scenario not in ("FORCE_TRANSIENT", "PRESSURE_TRANSIENT",
                                     "CLAMPING") and rng.random() < 0.22)
            contact_type = "QUASI_STATIC" if quasi_static else "TRANSIENT"
            clamping = contact_type == "QUASI_STATIC"
            if scenario == "CLAMPING":
                clamping = True
                contact_type = "TRANSIENT"

            moving_mass = round(model["mass_kg"] * rng.uniform(0.45, 0.85), 2)
            payload = round(model["rated_payload_kg"] * rng.uniform(0.08, 0.9), 2)
            if scenario == "PAYLOAD":
                payload = round(model["rated_payload_kg"]
                                * rng.uniform(1.12, 1.6), 2)
            reduced = effective_mass_kg(moving_mass, payload,
                                        area["effective_mass_kg"])
            multiplier = (1.0 if contact_type == "QUASI_STATIC"
                          else TRANSIENT_MULTIPLIER)
            force_limit = area["quasi_static_force_n"] * multiplier
            pressure_limit = area["quasi_static_pressure_n_cm2"] * multiplier

            if scenario in ("FORCE_QS", "FORCE_TRANSIENT"):
                target_force = force_limit * rng.uniform(1.2, 1.8)
                area_cm2 = round(target_force / pressure_limit
                                 * rng.uniform(1.25, 2.6), 3)
            elif scenario in ("PRESSURE_QS", "PRESSURE_TRANSIENT"):
                target_force = force_limit * rng.uniform(0.55, 0.85)
                area_cm2 = round(target_force / (pressure_limit
                                                 * rng.uniform(1.2, 2.2)), 3)
            else:
                target_force = force_limit * rng.uniform(0.25, 0.8)
                area_cm2 = round(max(0.6, target_force / pressure_limit
                                     * rng.uniform(1.3, 3.5)), 3)
            speed = (target_force / math.sqrt(max(1e-9, reduced)
                                              * area["spring_constant_n_per_mm"]
                                              * 1000.0) * 1000.0)
            speed = round(min(speed, model["maximum_tcp_speed_mm_s"]), 2)

            limit_speed = maximum_speed_mm_s(force_limit, reduced,
                                             area["spring_constant_n_per_mm"])
            configured = round(min(model["maximum_tcp_speed_mm_s"],
                                   max(speed, limit_speed
                                       * rng.uniform(0.75, 0.97))), 2)
            if scenario == "SPEED":
                configured = round(min(model["maximum_tcp_speed_mm_s"],
                                       limit_speed * rng.uniform(1.15, 1.9)), 2)
                if configured <= limit_speed:
                    configured = round(limit_speed * 1.3, 2)

            geometry = rng.choices(["ROUNDED", "FLAT", "EDGE"],
                                   weights=[55, 35, 10], k=1)[0]
            if scenario == "SHARP_EDGE":
                geometry = "SHARP"

            stopping_time = model["category_1_stopping_time_s"]
            measured_stopping = round(stopping_time * rng.uniform(0.82, 1.05), 4)
            if scenario == "STOPPING_TIME":
                measured_stopping = round(stopping_time * rng.uniform(1.18, 1.6),
                                          4)
            required_gap = protective_separation_mm(
                cell["human_approach_speed_mm_s"], speed,
                cell["sensor_reaction_time_s"], stopping_time,
                cell["intrusion_distance_mm"], cell["operator_uncertainty_mm"],
                cell["robot_uncertainty_mm"])
            measured_separation = round(required_gap * rng.uniform(1.08, 2.1), 1)
            if scenario == "SEPARATION":
                measured_separation = round(required_gap * rng.uniform(0.5, 0.93),
                                            1)

            computed_force = contact_force_n(speed, reduced,
                                             area["spring_constant_n_per_mm"])
            performed = rng.random() < 0.55 or scenario == "MEASURED"
            factor = rng.uniform(0.9, 1.1)
            if scenario == "MEASURED":
                factor = rng.choice([rng.uniform(1.3, 1.9),
                                     rng.uniform(0.35, 0.62)])
            measured_force = (round(computed_force * factor, 3)
                              if performed else None)
            measured_pressure = (round(computed_force * factor / area_cm2, 3)
                                 if performed else None)

            repeatability = round(model["repeatability_mm"]
                                  * rng.uniform(0.55, 1.1), 4)
            if scenario == "REPEATABILITY":
                repeatability = round(model["repeatability_mm"]
                                      * rng.uniform(1.35, 2.6), 4)
            radius = round(model["reach_mm"] * rng.uniform(0.3, 0.94), 1)
            if scenario == "REACH":
                radius = round(model["reach_mm"] * rng.uniform(1.05, 1.4), 1)

            safety = pick_safety_function(rng, scenario)
            out.append({
                "operation_id": f"OP-{index + 300001}",
                "cell_id": cell["cell_id"],
                "segment_index": segment,
                "assessed_on": (day - timedelta(days=rng.randrange(180)))
                .isoformat(),
                "robot_model": model["model"],
                "collaborative_mode": mode,
                "body_area_id": area["body_area_id"],
                "contact_type": contact_type,
                "clamping_geometry": clamping,
                "surface_geometry": geometry,
                "segment_distance_mm": round(rng.uniform(80.0, 1200.0), 1),
                "tcp_speed_mm_s": speed,
                "configured_speed_limit_mm_s": configured,
                "speed_limit_safety_rated": scenario != "UNRATED_SPEED",
                "moving_mass_kg": moving_mass,
                "payload_kg": payload,
                "contact_area_cm2": area_cm2,
                "task_point_radius_mm": radius,
                "measured_separation_mm": measured_separation,
                "measured_stopping_time_s": measured_stopping,
                "measured_repeatability_mm": repeatability,
                "measurement_performed": performed,
                "measured_force_n": measured_force,
                "measured_pressure_n_cm2": measured_pressure,
                "enabling_device_fitted": scenario != "HAND_GUIDING",
                "automatic_restart": scenario == "RESTART",
                "safety_function_category": safety["category"],
                "mttfd_years": safety["mttfd_years"],
                "diagnostic_coverage_pct": safety["diagnostic_coverage_pct"],
                "ccf_score": safety["ccf_score"],
                "severity": safety["severity"],
                "frequency": safety["frequency"],
                "avoidance": safety["avoidance"],
                "synthetic_scenario": scenario,
                "synthetic_expected_flags": [],
            })
            index += 1
    return out


# --------------------------------------------------------------------------- #
# Derived truth: the same assessment the service makes                        #
# --------------------------------------------------------------------------- #
def assess(record: dict[str, Any], cell: dict[str, Any], model: dict[str, Any],
           area: dict[str, Any]) -> dict[str, Any]:
    """Everything that follows from one segment's own numbers."""
    reduced = effective_mass_kg(record["moving_mass_kg"], record["payload_kg"],
                                area["effective_mass_kg"])
    multiplier = (1.0 if record["contact_type"] == "QUASI_STATIC"
                  else TRANSIENT_MULTIPLIER)
    force_limit = area["quasi_static_force_n"] * multiplier
    pressure_limit = area["quasi_static_pressure_n_cm2"] * multiplier
    spring = area["spring_constant_n_per_mm"]
    force = contact_force_n(record["tcp_speed_mm_s"], reduced, spring)
    pressure = contact_pressure_n_cm2(force, record["contact_area_cm2"])
    energy = transferred_energy_j(record["tcp_speed_mm_s"], reduced)
    energy_limit = maximum_energy_j(force_limit, spring)
    speed_limit = maximum_speed_mm_s(force_limit, reduced, spring)
    pressure_speed_limit = maximum_speed_mm_s(
        pressure_limit * record["contact_area_cm2"], reduced, spring)

    stopping_time = model["category_1_stopping_time_s"]
    required_gap = protective_separation_mm(
        cell["human_approach_speed_mm_s"], record["tcp_speed_mm_s"],
        cell["sensor_reaction_time_s"], stopping_time,
        cell["intrusion_distance_mm"], cell["operator_uncertainty_mm"],
        cell["robot_uncertainty_mm"])
    separation_speed_limit = maximum_speed_for_separation_mm_s(
        record["measured_separation_mm"], cell["human_approach_speed_mm_s"],
        cell["sensor_reaction_time_s"], stopping_time,
        cell["intrusion_distance_mm"], cell["operator_uncertainty_mm"],
        cell["robot_uncertainty_mm"])

    capped = min(record["mttfd_years"], MTTFD_CAP_YEARS)
    lifetime = mttfd_band(capped)
    coverage = dc_band(record["diagnostic_coverage_pct"])
    achieved = achieved_level(record["safety_function_category"], lifetime,
                              coverage)
    needed = required_level(record["severity"], record["frequency"],
                            record["avoidance"])
    highest = {name: level for name, _, level, _ in CATEGORIES}[
        record["safety_function_category"]]

    # The speed this segment may actually run at is the slowest limit that
    # applies to it, which depends on the collaborative operation in force.
    governing = []
    if record["collaborative_mode"] == "POWER_AND_FORCE_LIMITING":
        governing.append(("CONTACT_FORCE", speed_limit))
        governing.append(("CONTACT_PRESSURE", pressure_speed_limit))
    if record["collaborative_mode"] == "SPEED_AND_SEPARATION_MONITORING":
        governing.append(("SEPARATION", separation_speed_limit))
    governing.append(("ROBOT_MAXIMUM",
                      float(model["maximum_tcp_speed_mm_s"])))
    binding, permitted = min(governing, key=lambda row: (row[1], row[0]))

    return {
        "reduced_mass_kg": reduced,
        "transient": record["contact_type"] == "TRANSIENT",
        "force_limit_n": force_limit,
        "pressure_limit_n_cm2": pressure_limit,
        "contact_force_n": force,
        "contact_pressure_n_cm2": pressure,
        "transferred_energy_j": energy,
        "energy_limit_j": energy_limit,
        "force_speed_limit_mm_s": speed_limit,
        "pressure_speed_limit_mm_s": pressure_speed_limit,
        "required_separation_mm": required_gap,
        "separation_speed_limit_mm_s": separation_speed_limit,
        "declared_stopping_time_s": stopping_time,
        "capped_mttfd_years": capped,
        "mttfd_band": lifetime,
        "dc_band": coverage,
        "achieved_level": achieved,
        "required_level": needed,
        "highest_level_for_category": highest,
        "permitted_speed_mm_s": permitted,
        "binding_limit": binding,
        "contact_permitted": area["contact_permitted"],
        "rated_payload_kg": model["rated_payload_kg"],
        "reach_mm": model["reach_mm"],
        "published_repeatability_mm": model["repeatability_mm"],
    }


def derive_flags(record: dict[str, Any], view: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    mode = record["collaborative_mode"]
    order = PERFORMANCE_LEVEL_ORDER
    if mode == "POWER_AND_FORCE_LIMITING":
        if not view["contact_permitted"]:
            flags.append("CONTACT_WITH_PROHIBITED_REGION")
        if record["surface_geometry"] == "SHARP":
            flags.append("SHARP_EDGE_IN_CONTACT_PATH")
        if record["clamping_geometry"] and record["contact_type"] == "TRANSIENT":
            flags.append("CLAMPING_ASSESSED_AS_TRANSIENT")
        over_force = view["contact_force_n"] > view["force_limit_n"] + 1e-9
        over_pressure = (view["contact_pressure_n_cm2"]
                         > view["pressure_limit_n_cm2"] + 1e-9)
        if view["transient"]:
            if over_force:
                flags.append("TRANSIENT_FORCE_EXCEEDED")
            if over_pressure:
                flags.append("TRANSIENT_PRESSURE_EXCEEDED")
        else:
            if over_force:
                flags.append("QUASI_STATIC_FORCE_EXCEEDED")
            if over_pressure:
                flags.append("QUASI_STATIC_PRESSURE_EXCEEDED")
        if record["configured_speed_limit_mm_s"] \
                > view["force_speed_limit_mm_s"] + 1e-9:
            flags.append("SPEED_ABOVE_BIOMECHANICAL_LIMIT")
        if record["measurement_performed"] and view["contact_force_n"] > 1e-9 \
                and abs(record["measured_force_n"] - view["contact_force_n"]) \
                / view["contact_force_n"] > MEASUREMENT_TOLERANCE:
            flags.append("MEASUREMENT_DISAGREES_WITH_MODEL")
    if mode == "SPEED_AND_SEPARATION_MONITORING" \
            and record["measured_separation_mm"] \
            < view["required_separation_mm"] - 1e-9:
        flags.append("SEPARATION_DISTANCE_INSUFFICIENT")
    if mode == "HAND_GUIDING" and not record["enabling_device_fitted"]:
        flags.append("HAND_GUIDING_WITHOUT_ENABLING_DEVICE")
    if mode in ("SAFETY_RATED_MONITORED_STOP",
                "SPEED_AND_SEPARATION_MONITORING") \
            and record["automatic_restart"]:
        flags.append("RESTART_NOT_PREVENTED")
    if mode in ("POWER_AND_FORCE_LIMITING", "SPEED_AND_SEPARATION_MONITORING",
                "HAND_GUIDING") and not record["speed_limit_safety_rated"]:
        flags.append("SPEED_LIMIT_NOT_SAFETY_RATED")
    if record["measured_stopping_time_s"] \
            > view["declared_stopping_time_s"] * STOPPING_TIME_TOLERANCE + 1e-12:
        flags.append("STOPPING_TIME_EXCEEDS_DECLARED")
    if record["measured_repeatability_mm"] \
            > view["published_repeatability_mm"] * REPEATABILITY_TOLERANCE + 1e-12:
        flags.append("REPEATABILITY_OUT_OF_SPECIFICATION")
    if record["payload_kg"] > view["rated_payload_kg"] + 1e-9:
        flags.append("PAYLOAD_EXCEEDS_RATING")
    if record["task_point_radius_mm"] > view["reach_mm"] + 1e-9:
        flags.append("REACH_EXCEEDED")
    if record["mttfd_years"] > MTTFD_CAP_YEARS + 1e-9:
        flags.append("MTTFD_ABOVE_CAP")
    if record["safety_function_category"] in ("2", "3", "4") \
            and record["ccf_score"] < CCF_MINIMUM_SCORE:
        flags.append("CCF_SCORE_BELOW_MINIMUM")
    if (record["safety_function_category"] in ("2", "3")
            and view["dc_band"] == "NONE") \
            or (record["safety_function_category"] == "4"
                and view["dc_band"] != "HIGH"):
        flags.append("DIAGNOSTIC_COVERAGE_INSUFFICIENT")
    if order[view["highest_level_for_category"]] < order[view["required_level"]]:
        flags.append("ARCHITECTURE_CANNOT_REACH_LEVEL")
    if view["achieved_level"] is None \
            or order[view["achieved_level"]] < order[view["required_level"]]:
        flags.append("PERFORMANCE_LEVEL_BELOW_REQUIRED")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    area_rows = build_body_areas()
    model_rows = build_robot_models()
    mode_rows = build_modes()
    level_rows = build_performance_levels()
    category_rows = build_categories()
    lookup_rows = build_pl_lookup()
    graph_rows = build_risk_graph()
    lifetime_rows, coverage_rows = build_bands()
    resolution_rows = build_resolutions()
    cell_rows = build_cells(rng, model_rows)
    operation_rows = build_operations(rng, cell_rows, model_rows, area_rows,
                                      count, anchor)

    cells = {cell["cell_id"]: cell for cell in cell_rows}
    models = {model["model"]: model for model in model_rows}
    areas = {area["body_area_id"]: area for area in area_rows}
    for record in operation_rows:
        view = assess(record, cells[record["cell_id"]],
                      models[record["robot_model"]],
                      areas[record["body_area_id"]])
        record["synthetic_expected_flags"] = derive_flags(record, view)

    policy = {
        "name": "Collaborative robot application safety: contact limits, "
                "separation monitoring and performance levels",
        "standard": "ISO/TS 15066 for the biomechanical limits of twenty-nine "
                    "body areas, the reduced-mass contact model and the "
                    "protective separation distance; ISO 10218-1 and -2 for the "
                    "collaborative operations and the stop categories; "
                    "ISO 13849-1 for the performance level from the simplified "
                    "method and the risk graph; ISO 13855 for the intrusion "
                    "distance; ISO 9283 for pose repeatability.",
        "as_of_utc": iso_utc(anchor),
        "transient_multiplier": TRANSIENT_MULTIPLIER,
        "transient_contact_seconds": TRANSIENT_CONTACT_SECONDS,
        "human_approach_speed_mm_s": HUMAN_APPROACH_SPEED_MM_S,
        "mttfd_cap_years": MTTFD_CAP_YEARS,
        "ccf_minimum_score": CCF_MINIMUM_SCORE,
        "measurement_tolerance": MEASUREMENT_TOLERANCE,
        "repeatability_tolerance": REPEATABILITY_TOLERANCE,
        "stopping_time_tolerance": STOPPING_TIME_TOLERANCE,
        "maximum_speed_zones": MAXIMUM_SPEED_ZONES,
        "notes": "The biomechanical limit table, the collaborative operations, "
                 "the performance level bands, the simplified method, the risk "
                 "graph, the intrusion distances and the robot specifications "
                 "are published material. The cells, the tasks, the safety "
                 "function parameters and every measurement are invented.",
    }

    return {
        "policy": policy,
        "body_areas": area_rows,
        "robot_models": model_rows,
        "collaborative_modes": mode_rows,
        "performance_levels": level_rows,
        "categories": category_rows,
        "pl_lookup": lookup_rows,
        "risk_graph": graph_rows,
        "mttfd_bands": lifetime_rows,
        "dc_bands": coverage_rows,
        "detection_resolutions": resolution_rows,
        "cells": cell_rows,
        "operations": operation_rows,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, a usable table."""
    areas = {area["body_area_id"]: area for area in body["body_areas"]}
    models = {model["model"]: model for model in body["robot_models"]}
    cells = {cell["cell_id"]: cell for cell in body["cells"]}
    modes = {row["mode"] for row in body["collaborative_modes"]}
    categories = {row["category"] for row in body["categories"]}
    resolutions = {row["detection_resolution"]
                   for row in body["detection_resolutions"]}
    if len(areas) != len(body["body_areas"]):
        raise AssertionError("duplicate body area")
    if len(models) != len(body["robot_models"]):
        raise AssertionError("duplicate robot model")
    if len(cells) != len(body["cells"]):
        raise AssertionError("duplicate cell")
    if len(areas) != 29:
        raise AssertionError("the biomechanical table is not the published one")
    for area in body["body_areas"]:
        if area["quasi_static_force_n"] <= 0 \
                or area["quasi_static_pressure_n_cm2"] <= 0:
            raise AssertionError(f"{area['body_area_id']}: a limit of nothing")
        if area["spring_constant_n_per_mm"] <= 0 \
                or area["effective_mass_kg"] <= 0:
            raise AssertionError(f"{area['body_area_id']}: an impossible body")
    prohibited = {area["body_region"] for area in body["body_areas"]
                  if not area["contact_permitted"]}
    if prohibited != {"SKULL_AND_FOREHEAD", "FACE", "NECK"}:
        raise AssertionError("the prohibited regions are not the published ones")
    for model in body["robot_models"]:
        if model["reach_mm"] <= 0 or model["rated_payload_kg"] <= 0 \
                or model["mass_kg"] <= 0:
            raise AssertionError(f"{model['model']}: an impossible robot")
        if model["category_1_stopping_time_s"] <= 0:
            raise AssertionError(f"{model['model']}: it never stops")
    for row in body["pl_lookup"]:
        if row["category"] not in categories:
            raise AssertionError(f"{row['category']}: unknown category")
        if row["level"] not in PERFORMANCE_LEVEL_ORDER:
            raise AssertionError(f"{row['level']}: unknown level")
        highest = {c["category"]: c["highest_level"] for c in body["categories"]}
        if PERFORMANCE_LEVEL_ORDER[row["level"]] \
                > PERFORMANCE_LEVEL_ORDER[highest[row["category"]]]:
            raise AssertionError(f"{row['category']}: the table scores it above "
                                 "its own ceiling")
    if len(body["risk_graph"]) != 8:
        raise AssertionError("the risk graph is not the published one")
    for cell in body["cells"]:
        if cell["robot_model"] not in models:
            raise AssertionError(f"{cell['cell_id']}: unknown robot model")
        if cell["detection_resolution"] not in resolutions:
            raise AssertionError(f"{cell['cell_id']}: unknown detection")
        if cell["sensor_reaction_time_s"] <= 0:
            raise AssertionError(f"{cell['cell_id']}: an instant sensor")
        if not 1 <= cell["speed_zone_budget"] <= MAXIMUM_SPEED_ZONES:
            raise AssertionError(f"{cell['cell_id']}: an impossible zone budget")
    seen = set()
    for record in body["operations"]:
        identifier = record["operation_id"]
        if identifier in seen:
            raise AssertionError(f"duplicate operation {identifier}")
        seen.add(identifier)
        if record["cell_id"] not in cells:
            raise AssertionError(f"{identifier}: unknown cell")
        if record["robot_model"] != cells[record["cell_id"]]["robot_model"]:
            raise AssertionError(f"{identifier}: a robot the cell does not have")
        if record["body_area_id"] not in areas:
            raise AssertionError(f"{identifier}: unknown body area")
        if record["collaborative_mode"] not in modes:
            raise AssertionError(f"{identifier}: unknown collaborative mode")
        if record["contact_type"] not in ("TRANSIENT", "QUASI_STATIC"):
            raise AssertionError(f"{identifier}: unknown contact type")
        if record["safety_function_category"] not in categories:
            raise AssertionError(f"{identifier}: unknown category")
        if record["tcp_speed_mm_s"] <= 0 or record["contact_area_cm2"] <= 0:
            raise AssertionError(f"{identifier}: an impossible contact")
        if record["moving_mass_kg"] > models[record["robot_model"]]["mass_kg"]:
            raise AssertionError(f"{identifier}: more moving mass than robot")
        if record["measurement_performed"] and record["measured_force_n"] is None:
            raise AssertionError(f"{identifier}: a measurement with no reading")
        for flag in record["synthetic_expected_flags"]:
            if flag not in EXPECTED_FLAG_CODES:
                raise AssertionError(f"{identifier}: {flag} is not declared")
    fired = {flag for record in body["operations"]
             for flag in record["synthetic_expected_flags"]}
    unreachable = sorted(set(EXPECTED_FLAG_CODES) - fired)
    if unreachable:
        raise AssertionError(f"findings that never fire: {unreachable}")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "cobot_cell_safety",
                         "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["operations"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Speeds are millimetres a second, distances "
                                  "millimetres, forces newtons, pressures "
                                  "newtons a square centimetre and masses "
                                  "kilograms. Published limits and robot "
                                  "specifications; invented cells and tasks."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    rows = payload["operations"]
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
        f"  {len(rows):,} motion segments across {len(payload['cells'])} cells on "
        f"{len(payload['robot_models'])} robot models, against "
        f"{len(payload['body_areas'])} body areas",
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
