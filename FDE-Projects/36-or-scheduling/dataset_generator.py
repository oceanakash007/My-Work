#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``surgical_cases.json`` for the Operating Room Scheduling & Turnover
service.

Sections
--------
* ``rooms``: 10 operating rooms with equipment capabilities (ROBOT, C_ARM,
  LAMINAR_FLOW, HYBRID, BYPASS) and staffed-hours windows per weekday.
* ``blocks``: the block schedule -- one block per room and weekday, owned by a
  service line, with start/end minutes and the release rule (hours before the
  block starts at which unused time is released to other service lines).
* ``turnover_crews``: environmental-services crews with shift windows; a crew
  handles one turnover at a time.
* ``case_class_timing``: setup and turnover minutes by case class, plus the
  terminal-clean extra minutes by wound class.
* ``anaesthesia_credentials``: anaesthesia type -> required credential.
* ``procedures``: 33 CPT-style procedures with service line, case class, 24
  historical duration samples each (log-normal), required equipment and
  instrument trays, anaesthesia type, wound class, expected PACU minutes and
  ICU probability.
* ``surgeons``: 33 surgeons with service line, block ownership, weekly
  availability, an overall duration multiplier and per-procedure history
  (case counts and log-scale offsets) for credibility-weighted fitting.
* ``anaesthesiologists``: 14 anaesthesiologists with credentials, weekdays and
  shift windows (no CARDIAC cover on Wednesday, no PEDIATRIC cover on Tuesday
  or Thursday).
* ``nursing_teams``: 12 scrub/circulator teams with service-line credentials
  and shift windows.
* ``instrument_trays``: 14 tray sets with instance counts, sterilisation
  turnaround minutes and out-of-service dates.
* ``pacu``: post-anaesthesia care unit bays by hour, reduced-capacity dates.
* ``icu``: intensive-care beds available for new post-operative admissions by
  date.
* ``cases``: 500 surgical case requests (the record set) with priority,
  requested date, the surgeon's own duration estimate, patient age and ASA
  physical status, isolation needs, equipment and tray needs, ICU need, PACU
  minutes and hard deadlines.

Seeded scenarios (``synthetic_scenario``): CLEAN_ELECTIVE, BLOCK_OVERRUN_RISK,
EQUIPMENT_CONFLICT, TRAY_UNAVAILABLE, PACU_BOTTLENECK, ICU_REQUIRED_NO_BED,
SURGEON_DOUBLE_BOOKED, EMERGENT_BUMP, DEADLINE_AT_RISK,
INFECTED_CASE_SEQUENCING, ANAESTHESIA_UNAVAILABLE (ground truth for tests).

Deterministic for a given seed and anchor. Standard library only. All people,
rooms and patients are fictional; patient references are pseudonymous.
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

DATASET_FILENAME = "surgical_cases.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 36_2026
SCHEMA_VERSION = "1.0.0"

HORIZON_WEEKDAYS = 10          # two working weeks of schedulable dates
DURATION_SAMPLES = 24          # historical cases stored per procedure
CREDIBILITY_CASES = 12         # k in w = n / (n + k); must match the service default
Z90 = 1.2815515655446004       # Phi^-1(0.90)

CAPABILITIES = ["BYPASS", "C_ARM", "HYBRID", "LAMINAR_FLOW", "ROBOT"]
WOUND_CLASSES = ["CLEAN", "CLEAN_CONTAMINATED", "CONTAMINATED", "DIRTY_INFECTED"]
WOUND_RANK = {name: index + 1 for index, name in enumerate(WOUND_CLASSES)}
PRIORITIES = ["EMERGENT", "URGENT_24H", "ELECTIVE"]

# room_id, capabilities, staffed start minute, staffed end minute (minutes from local midnight)
ROOMS = [
    ("OR-01", ["C_ARM", "LAMINAR_FLOW"], 420, 1020),
    ("OR-02", ["C_ARM", "LAMINAR_FLOW"], 420, 1020),
    ("OR-03", ["C_ARM", "ROBOT"], 420, 1140),
    ("OR-04", ["ROBOT"], 420, 1020),
    ("OR-05", ["C_ARM"], 420, 1020),
    ("OR-06", [], 420, 930),
    ("OR-07", ["BYPASS", "C_ARM", "HYBRID"], 420, 1140),
    ("OR-08", ["BYPASS", "LAMINAR_FLOW"], 420, 1140),
    ("OR-09", ["C_ARM"], 420, 1320),
    ("OR-10", [], 420, 1020),
]

# Owning service line for each room's Monday..Friday block.
BLOCK_GRID = {
    "OR-01": ["ORTHOPAEDICS", "ORTHOPAEDICS", "ORTHOPAEDICS", "GENERAL_SURGERY", "ORTHOPAEDICS"],
    "OR-02": ["ORTHOPAEDICS", "VASCULAR", "ORTHOPAEDICS", "ORTHOPAEDICS", "VASCULAR"],
    "OR-03": ["UROLOGY", "GENERAL_SURGERY", "UROLOGY", "GYNAECOLOGY", "UROLOGY"],
    "OR-04": ["UROLOGY", "UROLOGY", "GYNAECOLOGY", "UROLOGY", "GYNAECOLOGY"],
    "OR-05": ["NEUROSURGERY", "NEUROSURGERY", "ENT", "NEUROSURGERY", "ENT"],
    "OR-06": ["ENT", "OPHTHALMOLOGY", "PLASTICS", "OPHTHALMOLOGY", "PLASTICS"],
    "OR-07": ["CARDIOTHORACIC", "CARDIOTHORACIC", "VASCULAR", "CARDIOTHORACIC", "CARDIOTHORACIC"],
    "OR-08": ["CARDIOTHORACIC", "ORTHOPAEDICS", "CARDIOTHORACIC", "CARDIOTHORACIC", "ORTHOPAEDICS"],
    "OR-09": ["GENERAL_SURGERY", "GENERAL_SURGERY", "GENERAL_SURGERY", "GENERAL_SURGERY", "GENERAL_SURGERY"],
    "OR-10": ["GENERAL_SURGERY", "GYNAECOLOGY", "GENERAL_SURGERY", "PLASTICS", "GENERAL_SURGERY"],
}
RELEASE_HOURS = {"CARDIOTHORACIC": 72, "NEUROSURGERY": 72, "ORTHOPAEDICS": 48, "VASCULAR": 48,
                 "UROLOGY": 48, "GYNAECOLOGY": 48, "ENT": 24, "OPHTHALMOLOGY": 24,
                 "PLASTICS": 24, "GENERAL_SURGERY": 24}

CASE_CLASS_TIMING = {
    "MINOR": {"setup_minutes": 10, "turnover_minutes": 20},
    "INTERMEDIATE": {"setup_minutes": 15, "turnover_minutes": 25},
    "MAJOR": {"setup_minutes": 20, "turnover_minutes": 35},
    "COMPLEX": {"setup_minutes": 30, "turnover_minutes": 45},
}
TERMINAL_CLEAN_EXTRA = {"CLEAN": 0, "CLEAN_CONTAMINATED": 0, "CONTAMINATED": 10, "DIRTY_INFECTED": 25}
ANAESTHESIA_CREDENTIALS = {"GENERAL": "GENERAL", "REGIONAL": "REGIONAL", "MAC": "GENERAL",
                           "LOCAL": "NONE", "GENERAL_CARDIAC": "CARDIAC", "GENERAL_PEDIATRIC": "PEDIATRIC"}

# tray_id, name, instances, sterilisation turnaround minutes
TRAYS = [
    ("TRY-01", "Major orthopaedic implant set", 3, 180), ("TRY-02", "Total joint instrument set", 2, 210),
    ("TRY-03", "Spinal fusion set", 2, 200), ("TRY-04", "Craniotomy set", 2, 190),
    ("TRY-05", "Robotic instrument set", 1, 240), ("TRY-06", "Cardiac bypass set", 2, 240),
    ("TRY-07", "Vascular set", 2, 150), ("TRY-08", "Laparoscopy set", 4, 120),
    ("TRY-09", "General laparotomy set", 4, 150), ("TRY-10", "ENT microset", 3, 120),
    ("TRY-11", "Phaco cataract set", 4, 90), ("TRY-12", "Plastics microsurgery set", 2, 180),
    ("TRY-13", "Hysteroscopy set", 3, 110), ("TRY-14", "Cystoscopy set", 3, 100),
]
TRAY_OUT_OF_SERVICE = {"TRY-05": [2, 7], "TRY-06": [5], "TRY-03": [8], "TRY-12": [4]}

PROCEDURES = [
    {"code": "27447", "name": "Total knee arthroplasty", "service_line": "ORTHOPAEDICS", "case_class": "MAJOR",
     "p50_minutes": 105, "log_sigma": 0.22, "equipment": ["LAMINAR_FLOW"], "trays": ["TRY-02"],
     "anaesthesia_type": "REGIONAL", "wound_class": "CLEAN", "pacu_minutes": 120, "icu_probability": 0.02,
     "max_wait_days": None},
    {"code": "27130", "name": "Total hip arthroplasty", "service_line": "ORTHOPAEDICS", "case_class": "MAJOR",
     "p50_minutes": 115, "log_sigma": 0.24, "equipment": ["LAMINAR_FLOW"], "trays": ["TRY-02"],
     "anaesthesia_type": "REGIONAL", "wound_class": "CLEAN", "pacu_minutes": 120, "icu_probability": 0.03,
     "max_wait_days": None},
    {"code": "27236", "name": "Femoral neck fracture fixation", "service_line": "ORTHOPAEDICS", "case_class": "MAJOR",
     "p50_minutes": 95, "log_sigma": 0.30, "equipment": ["C_ARM"], "trays": ["TRY-01"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 120, "icu_probability": 0.05,
     "max_wait_days": 2},
    {"code": "29881", "name": "Knee arthroscopy with meniscectomy", "service_line": "ORTHOPAEDICS",
     "case_class": "MINOR", "p50_minutes": 45, "log_sigma": 0.26, "equipment": [], "trays": ["TRY-01"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 60, "icu_probability": 0.0,
     "max_wait_days": None},
    {"code": "22612", "name": "Lumbar spinal fusion single level", "service_line": "ORTHOPAEDICS",
     "case_class": "COMPLEX", "p50_minutes": 210, "log_sigma": 0.28, "equipment": ["C_ARM"], "trays": ["TRY-03"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 150, "icu_probability": 0.08,
     "max_wait_days": None},
    {"code": "44205", "name": "Laparoscopic right colectomy", "service_line": "GENERAL_SURGERY",
     "case_class": "MAJOR", "p50_minutes": 150, "log_sigma": 0.27, "equipment": [], "trays": ["TRY-08", "TRY-09"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 120,
     "icu_probability": 0.04, "max_wait_days": 28},
    {"code": "47562", "name": "Laparoscopic cholecystectomy", "service_line": "GENERAL_SURGERY",
     "case_class": "INTERMEDIATE", "p50_minutes": 70, "log_sigma": 0.30, "equipment": [], "trays": ["TRY-08"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 75,
     "icu_probability": 0.0, "max_wait_days": None},
    {"code": "49505", "name": "Open inguinal hernia repair", "service_line": "GENERAL_SURGERY",
     "case_class": "INTERMEDIATE", "p50_minutes": 60, "log_sigma": 0.24, "equipment": [], "trays": ["TRY-09"],
     "anaesthesia_type": "REGIONAL", "wound_class": "CLEAN", "pacu_minutes": 60, "icu_probability": 0.0,
     "max_wait_days": None},
    {"code": "44143", "name": "Open colectomy with colostomy", "service_line": "GENERAL_SURGERY",
     "case_class": "COMPLEX", "p50_minutes": 195, "log_sigma": 0.32, "equipment": [], "trays": ["TRY-09"],
     "anaesthesia_type": "GENERAL", "wound_class": "CONTAMINATED", "pacu_minutes": 150, "icu_probability": 0.10,
     "max_wait_days": 28},
    {"code": "49020", "name": "Drainage of intra-abdominal abscess", "service_line": "GENERAL_SURGERY",
     "case_class": "MAJOR", "p50_minutes": 90, "log_sigma": 0.38, "equipment": [], "trays": ["TRY-09"],
     "anaesthesia_type": "GENERAL", "wound_class": "DIRTY_INFECTED", "pacu_minutes": 120, "icu_probability": 0.12,
     "max_wait_days": 1},
    {"code": "33533", "name": "Coronary artery bypass single graft", "service_line": "CARDIOTHORACIC",
     "case_class": "COMPLEX", "p50_minutes": 285, "log_sigma": 0.24, "equipment": ["BYPASS"], "trays": ["TRY-06"],
     "anaesthesia_type": "GENERAL_CARDIAC", "wound_class": "CLEAN", "pacu_minutes": 0, "icu_probability": 0.95,
     "max_wait_days": 42},
    {"code": "33430", "name": "Mitral valve replacement", "service_line": "CARDIOTHORACIC", "case_class": "COMPLEX",
     "p50_minutes": 315, "log_sigma": 0.26, "equipment": ["BYPASS"], "trays": ["TRY-06"],
     "anaesthesia_type": "GENERAL_CARDIAC", "wound_class": "CLEAN", "pacu_minutes": 0, "icu_probability": 0.95,
     "max_wait_days": 42},
    {"code": "32663", "name": "Thoracoscopic lobectomy", "service_line": "CARDIOTHORACIC", "case_class": "COMPLEX",
     "p50_minutes": 200, "log_sigma": 0.30, "equipment": ["C_ARM"], "trays": ["TRY-06"],
     "anaesthesia_type": "GENERAL_CARDIAC", "wound_class": "CLEAN", "pacu_minutes": 150, "icu_probability": 0.35,
     "max_wait_days": 28},
    {"code": "61510", "name": "Craniotomy for supratentorial tumour", "service_line": "NEUROSURGERY",
     "case_class": "COMPLEX", "p50_minutes": 300, "log_sigma": 0.33, "equipment": ["C_ARM"], "trays": ["TRY-04"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 0, "icu_probability": 0.85,
     "max_wait_days": 14},
    {"code": "63030", "name": "Lumbar microdiscectomy", "service_line": "NEUROSURGERY", "case_class": "MAJOR",
     "p50_minutes": 110, "log_sigma": 0.28, "equipment": ["C_ARM"], "trays": ["TRY-04"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 120, "icu_probability": 0.03,
     "max_wait_days": None},
    {"code": "62223", "name": "Ventriculoperitoneal shunt", "service_line": "NEUROSURGERY", "case_class": "MAJOR",
     "p50_minutes": 85, "log_sigma": 0.32, "equipment": ["C_ARM"], "trays": ["TRY-04"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 120, "icu_probability": 0.15,
     "max_wait_days": 7},
    {"code": "55866", "name": "Robotic radical prostatectomy", "service_line": "UROLOGY", "case_class": "COMPLEX",
     "p50_minutes": 205, "log_sigma": 0.25, "equipment": ["ROBOT"], "trays": ["TRY-05"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 120,
     "icu_probability": 0.05, "max_wait_days": 28},
    {"code": "52332", "name": "Cystoscopy with ureteral stent", "service_line": "UROLOGY", "case_class": "MINOR",
     "p50_minutes": 35, "log_sigma": 0.30, "equipment": ["C_ARM"], "trays": ["TRY-14"],
     "anaesthesia_type": "MAC", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 45, "icu_probability": 0.0,
     "max_wait_days": 7},
    {"code": "50590", "name": "Extracorporeal shock wave lithotripsy", "service_line": "UROLOGY",
     "case_class": "MINOR", "p50_minutes": 50, "log_sigma": 0.24, "equipment": ["C_ARM"], "trays": ["TRY-14"],
     "anaesthesia_type": "MAC", "wound_class": "CLEAN", "pacu_minutes": 45, "icu_probability": 0.0,
     "max_wait_days": None},
    {"code": "58571", "name": "Laparoscopic hysterectomy", "service_line": "GYNAECOLOGY", "case_class": "MAJOR",
     "p50_minutes": 140, "log_sigma": 0.28, "equipment": [], "trays": ["TRY-08", "TRY-13"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 105,
     "icu_probability": 0.02, "max_wait_days": 28},
    {"code": "58558", "name": "Hysteroscopy with dilatation and curettage", "service_line": "GYNAECOLOGY",
     "case_class": "MINOR", "p50_minutes": 30, "log_sigma": 0.32, "equipment": [], "trays": ["TRY-13"],
     "anaesthesia_type": "MAC", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 45, "icu_probability": 0.0,
     "max_wait_days": None},
    {"code": "59510", "name": "Caesarean section", "service_line": "GYNAECOLOGY", "case_class": "MAJOR",
     "p50_minutes": 55, "log_sigma": 0.26, "equipment": [], "trays": ["TRY-13"],
     "anaesthesia_type": "REGIONAL", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 90,
     "icu_probability": 0.01, "max_wait_days": 1},
    {"code": "35301", "name": "Carotid endarterectomy", "service_line": "VASCULAR", "case_class": "MAJOR",
     "p50_minutes": 145, "log_sigma": 0.25, "equipment": ["C_ARM"], "trays": ["TRY-07"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 120, "icu_probability": 0.20,
     "max_wait_days": 14},
    {"code": "34800", "name": "Endovascular aortic aneurysm repair", "service_line": "VASCULAR",
     "case_class": "COMPLEX", "p50_minutes": 190, "log_sigma": 0.30, "equipment": ["C_ARM", "HYBRID"],
     "trays": ["TRY-07"], "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 120,
     "icu_probability": 0.30, "max_wait_days": 14},
    {"code": "35556", "name": "Femoral-popliteal bypass graft", "service_line": "VASCULAR", "case_class": "COMPLEX",
     "p50_minutes": 215, "log_sigma": 0.30, "equipment": ["C_ARM"], "trays": ["TRY-07"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 150, "icu_probability": 0.15,
     "max_wait_days": 28},
    {"code": "42820", "name": "Tonsillectomy and adenoidectomy", "service_line": "ENT", "case_class": "MINOR",
     "p50_minutes": 35, "log_sigma": 0.28, "equipment": [], "trays": ["TRY-10"],
     "anaesthesia_type": "GENERAL_PEDIATRIC", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 60,
     "icu_probability": 0.0, "max_wait_days": None},
    {"code": "31255", "name": "Endoscopic ethmoidectomy", "service_line": "ENT", "case_class": "INTERMEDIATE",
     "p50_minutes": 80, "log_sigma": 0.30, "equipment": [], "trays": ["TRY-10"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN_CONTAMINATED", "pacu_minutes": 60,
     "icu_probability": 0.0, "max_wait_days": None},
    {"code": "69436", "name": "Tympanostomy tube insertion", "service_line": "ENT", "case_class": "MINOR",
     "p50_minutes": 20, "log_sigma": 0.30, "equipment": [], "trays": ["TRY-10"],
     "anaesthesia_type": "GENERAL_PEDIATRIC", "wound_class": "CLEAN", "pacu_minutes": 45, "icu_probability": 0.0,
     "max_wait_days": None},
    {"code": "66984", "name": "Cataract extraction with intraocular lens", "service_line": "OPHTHALMOLOGY",
     "case_class": "MINOR", "p50_minutes": 25, "log_sigma": 0.22, "equipment": [], "trays": ["TRY-11"],
     "anaesthesia_type": "LOCAL", "wound_class": "CLEAN", "pacu_minutes": 0, "icu_probability": 0.0,
     "max_wait_days": None},
    {"code": "67108", "name": "Retinal detachment repair", "service_line": "OPHTHALMOLOGY",
     "case_class": "INTERMEDIATE", "p50_minutes": 85, "log_sigma": 0.28, "equipment": [], "trays": ["TRY-11"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 60, "icu_probability": 0.0,
     "max_wait_days": 7},
    {"code": "15757", "name": "Free flap breast reconstruction", "service_line": "PLASTICS", "case_class": "COMPLEX",
     "p50_minutes": 330, "log_sigma": 0.34, "equipment": [], "trays": ["TRY-12"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 150, "icu_probability": 0.25,
     "max_wait_days": 28},
    {"code": "14301", "name": "Local flap closure", "service_line": "PLASTICS", "case_class": "INTERMEDIATE",
     "p50_minutes": 75, "log_sigma": 0.30, "equipment": [], "trays": ["TRY-12"],
     "anaesthesia_type": "GENERAL", "wound_class": "CLEAN", "pacu_minutes": 60, "icu_probability": 0.0,
     "max_wait_days": None},
    {"code": "15240", "name": "Split-thickness skin graft", "service_line": "PLASTICS", "case_class": "INTERMEDIATE",
     "p50_minutes": 65, "log_sigma": 0.32, "equipment": [], "trays": ["TRY-12"],
     "anaesthesia_type": "GENERAL", "wound_class": "CONTAMINATED", "pacu_minutes": 60, "icu_probability": 0.0,
     "max_wait_days": 7},
]

SURGEON_COUNTS = {"CARDIOTHORACIC": 3, "ENT": 3, "GENERAL_SURGERY": 5, "GYNAECOLOGY": 3, "NEUROSURGERY": 3,
                  "OPHTHALMOLOGY": 2, "ORTHOPAEDICS": 5, "PLASTICS": 3, "UROLOGY": 3, "VASCULAR": 3}
MULTIPLIER_CYCLE = [0.88, 1.00, 1.22, 1.06, 0.94]
SURNAMES = ["Alvarez", "Brennan", "Castillo", "Dalgaard", "Eriksen", "Fontaine", "Gupta", "Haugen", "Ibarra",
            "Jakobsen", "Kaur", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Pereira", "Quintana", "Rasmussen",
            "Sorensen", "Takahashi", "Ueda", "Vasquez", "Wojcik", "Xiang", "Yilmaz", "Zahar", "Ashford",
            "Berglund", "Cheng", "Duval", "Esposito", "Falk", "Granados"]
GIVEN_NAMES = ["Amara", "Bjorn", "Celia", "Dmitri", "Elena", "Farid", "Greta", "Hiroshi", "Ingrid", "Jamal",
               "Kiran", "Lucia", "Mateo", "Noor", "Oskar", "Priya"]

ANAESTHESIOLOGISTS = [
    ("ANS-01", ["GENERAL", "MAC", "REGIONAL"], [0, 1, 2, 3, 4], 400, 960),
    ("ANS-02", ["GENERAL", "MAC", "REGIONAL"], [0, 1, 2, 3, 4], 400, 960),
    ("ANS-03", ["GENERAL", "REGIONAL"], [0, 1, 2, 3, 4], 400, 960),
    ("ANS-04", ["GENERAL", "MAC"], [0, 1, 2, 3, 4], 420, 1020),
    ("ANS-05", ["GENERAL", "REGIONAL"], [0, 1, 2, 3, 4], 420, 1020),
    ("ANS-06", ["GENERAL", "MAC", "REGIONAL"], [0, 1, 2, 3, 4], 420, 1020),
    ("ANS-07", ["GENERAL"], [0, 2, 4], 420, 1140),
    ("ANS-08", ["GENERAL", "REGIONAL"], [1, 3], 420, 1140),
    ("ANS-09", ["GENERAL", "MAC"], [0, 1, 2, 3, 4], 480, 1140),
    ("ANS-10", ["GENERAL", "REGIONAL"], [0, 1, 2, 3, 4], 540, 1320),
    ("ANS-11", ["CARDIAC", "GENERAL"], [0, 1, 3, 4], 400, 1140),
    ("ANS-12", ["CARDIAC", "GENERAL"], [0, 1, 3, 4], 400, 1140),
    ("ANS-13", ["GENERAL", "PEDIATRIC"], [0, 2, 4], 420, 1020),
    ("ANS-14", ["GENERAL", "PEDIATRIC"], [0, 2, 4], 420, 1020),
]

NURSING_TEAMS = [
    ("NT-01", ["ORTHOPAEDICS", "PLASTICS", "GENERAL_SURGERY", "VASCULAR"], [0, 1, 2, 3, 4], 400, 960),
    ("NT-02", ["ORTHOPAEDICS", "NEUROSURGERY", "GENERAL_SURGERY", "ENT"], [0, 1, 2, 3, 4], 400, 960),
    ("NT-03", ["CARDIOTHORACIC", "VASCULAR", "GENERAL_SURGERY"], [0, 1, 2, 3, 4], 400, 1140),
    ("NT-04", ["CARDIOTHORACIC", "VASCULAR", "NEUROSURGERY"], [0, 1, 2, 3, 4], 400, 1140),
    ("NT-05", ["UROLOGY", "GYNAECOLOGY", "GENERAL_SURGERY"], [0, 1, 2, 3, 4], 420, 1020),
    ("NT-06", ["UROLOGY", "GYNAECOLOGY", "PLASTICS"], [0, 1, 2, 3, 4], 420, 1020),
    ("NT-07", ["ENT", "OPHTHALMOLOGY", "PLASTICS"], [0, 1, 2, 3, 4], 420, 1020),
    ("NT-08", ["ENT", "OPHTHALMOLOGY", "GYNAECOLOGY"], [0, 1, 2, 3, 4], 420, 1020),
    ("NT-09", ["NEUROSURGERY", "ORTHOPAEDICS", "UROLOGY"], [0, 1, 2, 3, 4], 420, 1140),
    ("NT-10", ["GENERAL_SURGERY", "ORTHOPAEDICS", "GYNAECOLOGY"], [0, 1, 2, 3, 4], 480, 1140),
    ("NT-11", ["GENERAL_SURGERY", "VASCULAR", "UROLOGY"], [0, 1, 2, 3, 4], 540, 1320),
    ("NT-12", ["GENERAL_SURGERY", "ORTHOPAEDICS", "ENT", "PLASTICS"], [0, 1, 2, 3, 4], 540, 1320),
]

TURNOVER_CREWS = [("TC-01", 400, 960), ("TC-02", 400, 960), ("TC-03", 420, 1020),
                  ("TC-04", 480, 1080), ("TC-05", 540, 1140), ("TC-06", 600, 1320)]

PACU_BAYS_BY_HOUR = [0, 0, 0, 0, 0, 0, 4, 8, 12, 16, 18, 18, 18, 18, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0]
PACU_REDUCED_FACTOR = 0.2
PACU_REDUCED_DAY_INDEXES = [3, 6]
PACU_LONG_STAY_MINUTES = 180
ICU_ZERO_DAY_INDEX = 1
ISOLATION_TYPES = ["CONTACT", "DROPLET", "AIRBORNE"]

SCENARIO_WEIGHTS = {"BLOCK_OVERRUN_RISK": 28, "EQUIPMENT_CONFLICT": 22, "TRAY_UNAVAILABLE": 24,
                    "PACU_BOTTLENECK": 26, "ICU_REQUIRED_NO_BED": 20, "SURGEON_DOUBLE_BOOKED": 30,
                    "EMERGENT_BUMP": 24, "DEADLINE_AT_RISK": 28, "INFECTED_CASE_SEQUENCING": 26,
                    "ANAESTHESIA_UNAVAILABLE": 22}
IMPOSSIBLE_EQUIPMENT_PAIRS = [["BYPASS", "ROBOT"], ["LAMINAR_FLOW", "ROBOT"], ["HYBRID", "LAMINAR_FLOW"]]
OVERRUN_COMBOS = [("15757", "PLASTICS", [2, 4]), ("61510", "NEUROSURGERY", [0, 1, 3])]


# --------------------------------------------------------------------------- #
# Duration fitting (mirrors the service so seeded scenarios are checkable)    #
# --------------------------------------------------------------------------- #
def fit_lognormal(samples: list[int], offset: float, log_sd: float, cases: int) -> tuple[float, float]:
    """Credibility-weighted log-normal fit: mu = mu_proc + w*offset, var blended by w = n/(n+k)."""
    logs = [math.log(max(s, 1)) for s in samples]
    mu_p = sum(logs) / len(logs)
    var_p = sum((x - mu_p) ** 2 for x in logs) / max(len(logs) - 1, 1)
    weight = cases / (cases + CREDIBILITY_CASES)
    mu = mu_p + weight * offset
    var = (1 - weight) * var_p + weight * (log_sd ** 2)
    return mu, math.sqrt(max(var, 1e-6))


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def horizon_dates(anchor: datetime) -> list[date]:
    day = anchor.date() + timedelta(days=1)
    while day.weekday() != 0:
        day += timedelta(days=1)
    dates: list[date] = []
    while len(dates) < HORIZON_WEEKDAYS:
        if day.weekday() < 5:
            dates.append(day)
        day += timedelta(days=1)
    return dates


def scenario_plan(count: int) -> dict[str, int]:
    total = sum(SCENARIO_WEIGHTS.values()) + 250
    plan = {name: max(1, round(count * weight / total)) for name, weight in SCENARIO_WEIGHTS.items()}
    clean = count - sum(plan.values())
    while clean < 1:
        biggest = max(plan, key=lambda k: plan[k])
        plan[biggest] -= 1
        clean += 1
    plan["CLEAN_ELECTIVE"] = clean
    return plan


class Ctx:
    """Everything the case builder needs to keep seeded scenarios self-consistent."""

    def __init__(self, rng: random.Random, anchor: datetime) -> None:
        self.rng = rng
        self.anchor = anchor
        self.dates = horizon_dates(anchor)
        self.rooms = [{"room_id": rid, "capabilities": caps, "staffed_start_minute": ss,
                       "staffed_end_minute": se, "weekdays_staffed": [0, 1, 2, 3, 4]}
                      for rid, caps, ss, se in ROOMS]
        self.blocks: list[dict[str, Any]] = []
        for index, (rid, _caps, ss, se) in enumerate(ROOMS):
            for weekday in range(5):
                line = BLOCK_GRID[rid][weekday]
                start = ss + 30
                end = min(se - 60, start + 660)
                self.blocks.append({"block_id": f"BLK-{index + 1:02d}{weekday + 1}", "room_id": rid,
                                    "weekday": weekday, "service_line": line, "start_minute": start,
                                    "end_minute": end, "release_hours": RELEASE_HOURS[line]})
        self.procedures = {p["code"]: p for p in PROCEDURES}
        self.samples: dict[str, list[int]] = {}
        for proc in PROCEDURES:
            draws = [max(5, int(round(proc["p50_minutes"] * math.exp(rng.gauss(0.0, proc["log_sigma"])))))
                     for _ in range(DURATION_SAMPLES)]
            self.samples[proc["code"]] = draws
        self.trays = {tid: {"tray_id": tid, "name": name, "instances": inst, "sterilisation_minutes": steril,
                            "out_of_service_dates": [self.dates[i].isoformat()
                                                     for i in TRAY_OUT_OF_SERVICE.get(tid, [])]}
                      for tid, name, inst, steril in TRAYS}
        self.line_block_minutes: dict[tuple[str, int], int] = {}
        for block in self.blocks:
            key = (block["service_line"], block["weekday"])
            span = block["end_minute"] - block["start_minute"]
            self.line_block_minutes[key] = max(self.line_block_minutes.get(key, 0), span)
        self.surgeons: list[dict[str, Any]] = []
        self.by_line: dict[str, list[dict[str, Any]]] = {}
        self._build_surgeons()
        self.anaes_by_weekday: dict[int, set[str]] = {}
        for weekday in range(5):
            creds: set[str] = {"NONE"}
            for _aid, credentials, weekdays, _s, _e in ANAESTHESIOLOGISTS:
                if weekday in weekdays:
                    creds.update(credentials)
            self.anaes_by_weekday[weekday] = creds
        self.pacu_reduced = {self.dates[i].isoformat() for i in PACU_REDUCED_DAY_INDEXES}
        self.icu_beds = {d.isoformat(): rng.randint(2, 6) for d in self.dates}
        self.icu_beds[self.dates[ICU_ZERO_DAY_INDEX].isoformat()] = 0
        self.surgeon_load: dict[tuple[str, str], int] = {}
        self.reserved_pairs: set[tuple[str, str]] = set()
        self.pacu_demand: dict[str, int] = {}

    def _build_surgeons(self) -> None:
        rng = self.rng
        line_weekdays: dict[str, list[int]] = {}
        for block in self.blocks:
            line_weekdays.setdefault(block["service_line"], [])
            if block["weekday"] not in line_weekdays[block["service_line"]]:
                line_weekdays[block["service_line"]].append(block["weekday"])
        index = 0
        for line in sorted(SURGEON_COUNTS):
            procs = [p for p in PROCEDURES if p["service_line"] == line]
            weekdays_available = sorted(line_weekdays.get(line, [0]))
            for slot in range(SURGEON_COUNTS[line]):
                multiplier = MULTIPLIER_CYCLE[slot % len(MULTIPLIER_CYCLE)]
                take = min(len(weekdays_available), 2 if slot % 2 == 0 else 3)
                offsetted = weekdays_available[slot % len(weekdays_available):] + \
                    weekdays_available[:slot % len(weekdays_available)]
                weekdays = sorted(offsetted[:take])
                minutes = [0, 0, 0, 0, 0]
                for weekday in weekdays:
                    minutes[weekday] = self.line_block_minutes.get((line, weekday), 480)
                owned = [b["block_id"] for b in self.blocks
                         if b["service_line"] == line and b["weekday"] in weekdays]
                history = []
                for proc in procs:
                    cases = rng.choice([4, 8, 14, 22, 30, 45, 60, 75, 90])
                    history.append({"procedure_code": proc["code"], "cases": cases,
                                    "log_mean_offset": round(math.log(multiplier) + rng.gauss(0.0, 0.05), 4),
                                    "log_sd": round(proc["log_sigma"] * rng.uniform(0.75, 1.25), 4)})
                surgeon = {"surgeon_id": f"SUR-{index + 1:04d}",
                           "name": f"Dr {GIVEN_NAMES[index % len(GIVEN_NAMES)]} {SURNAMES[index % len(SURNAMES)]}",
                           "service_line": line, "duration_multiplier": round(multiplier, 3),
                           "available_weekdays": weekdays, "block_minutes_by_weekday": minutes,
                           "owned_block_ids": owned, "procedure_history": history}
                self.surgeons.append(surgeon)
                self.by_line.setdefault(line, []).append(surgeon)
                index += 1

    # -- helpers ----------------------------------------------------------- #
    def history_for(self, surgeon: dict[str, Any], code: str) -> dict[str, Any]:
        for entry in surgeon["procedure_history"]:
            if entry["procedure_code"] == code:
                return entry
        return {"cases": 0, "log_mean_offset": 0.0, "log_sd": self.procedures[code]["log_sigma"]}

    def fit(self, surgeon: dict[str, Any], code: str) -> tuple[float, float]:
        entry = self.history_for(surgeon, code)
        return fit_lognormal(self.samples[code], entry["log_mean_offset"], entry["log_sd"], entry["cases"])

    def timing(self, proc: dict[str, Any], wound: str) -> tuple[int, int]:
        timing = CASE_CLASS_TIMING[proc["case_class"]]
        return timing["setup_minutes"], timing["turnover_minutes"] + TERMINAL_CLEAN_EXTRA[wound]

    def overrun_probability(self, surgeon: dict[str, Any], proc: dict[str, Any], weekday: int, wound: str) -> float:
        span = self.line_block_minutes.get((proc["service_line"], weekday))
        if span is None:
            return 1.0
        setup, turnover = self.timing(proc, wound)
        room_for_procedure = span - setup - turnover
        if room_for_procedure <= 1:
            return 1.0
        mu, sigma = self.fit(surgeon, proc["code"])
        return 1.0 - normal_cdf((math.log(room_for_procedure) - mu) / sigma)

    def capable_rooms(self, equipment: list[str]) -> list[str]:
        need = set(equipment)
        return [r["room_id"] for r in self.rooms if need.issubset(set(r["capabilities"]))]

    def in_room_minutes(self, surgeon: dict[str, Any], proc: dict[str, Any], wound: str) -> int:
        mu, _sigma = self.fit(surgeon, proc["code"])
        setup, _turnover = self.timing(proc, wound)
        return setup + int(round(math.exp(mu)))

    def load_fits(self, surgeon: dict[str, Any], proc: dict[str, Any], day: date, wound: str) -> bool:
        key = (surgeon["surgeon_id"], day.isoformat())
        if key in self.reserved_pairs:
            return False
        capacity = surgeon["block_minutes_by_weekday"][day.weekday()]
        if capacity <= 0:
            return False
        _setup, turnover = self.timing(proc, wound)
        need = self.in_room_minutes(surgeon, proc, wound) + turnover
        return self.surgeon_load.get(key, 0) + need <= capacity

    def record_load(self, surgeon_id: str, day: date, minutes: int) -> None:
        key = (surgeon_id, day.isoformat())
        self.surgeon_load[key] = self.surgeon_load.get(key, 0) + minutes


def _make_case(ctx: Ctx, index: int, scenario: str, surgeon: dict[str, Any], proc: dict[str, Any],
               day: date, priority: str, overrides: dict[str, Any]) -> dict[str, Any]:
    rng = ctx.rng
    wound = overrides.get("wound_class", proc["wound_class"])
    setup, turnover = ctx.timing(proc, wound)
    mu, _sigma = ctx.fit(surgeon, proc["code"])
    p50 = math.exp(mu)
    age = overrides.get("patient_age", rng.randint(18, 88))
    asa = overrides.get("asa_physical_status", rng.choices([1, 2, 3, 4, 5], weights=[12, 38, 33, 15, 2])[0])
    requires_icu = overrides.get("requires_icu_bed", rng.random() < proc["icu_probability"])
    pacu = overrides.get("expected_pacu_minutes", proc["pacu_minutes"])
    if requires_icu and "expected_pacu_minutes" not in overrides:
        pacu = 0
    isolation = overrides.get("isolation_required", wound == "DIRTY_INFECTED" and rng.random() < 0.6)
    created = day - timedelta(days=overrides.get("wait_days", rng.randint(3, 70)))
    deadline = overrides.get("deadline_date")
    case = {
        "case_id": f"CASE-{index + 1:05d}",
        "patient_ref": f"PT-{index + 1:06d}",
        "procedure_code": proc["code"],
        "procedure_name": proc["name"],
        "service_line": proc["service_line"],
        "case_class": proc["case_class"],
        "surgeon_id": surgeon["surgeon_id"],
        "priority": priority,
        "status": "UNSCHEDULED",
        "requested_date": day.isoformat(),
        "created_date": created.isoformat(),
        "deadline_date": deadline.isoformat() if isinstance(deadline, date) else None,
        "surgeon_estimate_minutes": max(10, int(round(p50 * rng.uniform(0.78, 1.0)))),
        "patient_age": age,
        "asa_physical_status": asa,
        "body_mass_index": round(rng.uniform(18.5, 44.0), 1),
        "wound_class": wound,
        "isolation_required": bool(isolation),
        "isolation_type": rng.choice(ISOLATION_TYPES) if isolation else None,
        "anaesthesia_type": proc["anaesthesia_type"],
        "required_equipment": sorted(overrides.get("required_equipment", proc["equipment"])),
        "required_trays": sorted(proc["trays"]),
        "requires_icu_bed": bool(requires_icu),
        "expected_pacu_minutes": int(pacu),
        "setup_minutes": setup,
        "turnover_minutes": turnover,
        "synthetic_scenario": scenario,
    }
    ctx.record_load(surgeon["surgeon_id"], day, ctx.in_room_minutes(surgeon, proc, wound) + turnover)
    ctx.pacu_demand[day.isoformat()] = ctx.pacu_demand.get(day.isoformat(), 0) + int(pacu)
    return case


def _clean_case(ctx: Ctx, index: int) -> dict[str, Any]:
    rng = ctx.rng
    safe = [p for p in PROCEDURES if p["wound_class"] in ("CLEAN", "CLEAN_CONTAMINATED")
            and p["pacu_minutes"] < PACU_LONG_STAY_MINUTES and p["icu_probability"] <= 0.1
            and ctx.capable_rooms(p["equipment"])]
    for _attempt in range(600):
        proc = rng.choice(safe)
        candidates = [s for s in ctx.by_line[proc["service_line"]] if s["available_weekdays"]]
        if not candidates:
            continue
        surgeon = rng.choice(candidates)
        weekday = rng.choice(surgeon["available_weekdays"])
        days = [d for d in ctx.dates if d.weekday() == weekday and d.isoformat() not in ctx.pacu_reduced]
        if not days:
            continue
        day = rng.choice(days)
        if ctx.anaes_by_weekday[weekday].isdisjoint({ANAESTHESIA_CREDENTIALS[proc["anaesthesia_type"]]}):
            continue
        if any(day.isoformat() in ctx.trays[t]["out_of_service_dates"] for t in proc["trays"]):
            continue
        if ctx.overrun_probability(surgeon, proc, weekday, proc["wound_class"]) >= 0.08:
            continue
        if not ctx.load_fits(surgeon, proc, day, proc["wound_class"]):
            continue
        return _make_case(ctx, index, "CLEAN_ELECTIVE", surgeon, proc, day, "ELECTIVE",
                          {"requires_icu_bed": False, "deadline_date": None, "isolation_required": False})
    # Fallback: a cataract list in OR-06 always satisfies every clean predicate.
    proc = ctx.procedures["66984"]
    surgeon = ctx.by_line["OPHTHALMOLOGY"][0]
    weekday = surgeon["available_weekdays"][0]
    day = next(d for d in ctx.dates if d.weekday() == weekday)
    return _make_case(ctx, index, "CLEAN_ELECTIVE", surgeon, proc, day, "ELECTIVE",
                      {"requires_icu_bed": False, "deadline_date": None, "isolation_required": False})


def _scenario_case(ctx: Ctx, index: int, scenario: str, slot: int) -> dict[str, Any]:
    rng = ctx.rng
    if scenario == "BLOCK_OVERRUN_RISK":
        code, line, weekdays = OVERRUN_COMBOS[slot % len(OVERRUN_COMBOS)]
        proc = ctx.procedures[code]
        slow = sorted(ctx.by_line[line], key=lambda s: -s["duration_multiplier"])
        for surgeon in slow:
            days = [d for d in ctx.dates if d.weekday() in weekdays
                    and d.weekday() in surgeon["available_weekdays"]]
            rng.shuffle(days)
            for day in days:
                if ctx.overrun_probability(surgeon, proc, day.weekday(), proc["wound_class"]) >= 0.20:
                    return _make_case(ctx, index, scenario, surgeon, proc, day, "ELECTIVE",
                                      {"requires_icu_bed": False, "deadline_date": None})
        surgeon = slow[0]
        day = next(d for d in ctx.dates if d.weekday() in weekdays)
        return _make_case(ctx, index, scenario, surgeon, proc, day, "ELECTIVE",
                          {"requires_icu_bed": False, "deadline_date": None})

    if scenario == "EQUIPMENT_CONFLICT":
        proc = rng.choice([p for p in PROCEDURES if p["case_class"] in ("MAJOR", "COMPLEX")])
        surgeon = rng.choice(ctx.by_line[proc["service_line"]])
        day = _any_day(ctx, surgeon)
        pair = IMPOSSIBLE_EQUIPMENT_PAIRS[slot % len(IMPOSSIBLE_EQUIPMENT_PAIRS)]
        return _make_case(ctx, index, scenario, surgeon, proc, day, "ELECTIVE",
                          {"required_equipment": sorted(set(proc["equipment"]) | set(pair)),
                           "requires_icu_bed": False, "deadline_date": None})

    if scenario == "TRAY_UNAVAILABLE":
        tray_id = sorted(TRAY_OUT_OF_SERVICE)[slot % len(TRAY_OUT_OF_SERVICE)]
        candidates = [p for p in PROCEDURES if tray_id in p["trays"]]
        proc = rng.choice(candidates)
        surgeon = rng.choice(ctx.by_line[proc["service_line"]])
        outage = [date.fromisoformat(d) for d in ctx.trays[tray_id]["out_of_service_dates"]]
        day = rng.choice(outage)
        return _make_case(ctx, index, scenario, surgeon, proc, day, "ELECTIVE",
                          {"requires_icu_bed": False, "deadline_date": None})

    if scenario == "PACU_BOTTLENECK":
        proc = rng.choice([p for p in PROCEDURES if p["pacu_minutes"] >= 60 and p["icu_probability"] <= 0.3])
        surgeon = rng.choice(ctx.by_line[proc["service_line"]])
        day = date.fromisoformat(sorted(ctx.pacu_reduced)[slot % len(ctx.pacu_reduced)])
        return _make_case(ctx, index, scenario, surgeon, proc, day, "ELECTIVE",
                          {"expected_pacu_minutes": rng.choice([200, 240, 280]), "requires_icu_bed": False,
                           "deadline_date": None})

    if scenario == "ICU_REQUIRED_NO_BED":
        proc = rng.choice([p for p in PROCEDURES if p["icu_probability"] >= 0.15])
        surgeon = rng.choice(ctx.by_line[proc["service_line"]])
        day = ctx.dates[ICU_ZERO_DAY_INDEX]
        return _make_case(ctx, index, scenario, surgeon, proc, day, "URGENT_24H",
                          {"requires_icu_bed": True, "expected_pacu_minutes": 0, "deadline_date": None})

    if scenario == "SURGEON_DOUBLE_BOOKED":
        line = sorted(SURGEON_COUNTS)[slot % len(SURGEON_COUNTS)]
        procs = [p for p in PROCEDURES if p["service_line"] == line and p["case_class"] in ("MAJOR", "COMPLEX")]
        proc = rng.choice(procs or [p for p in PROCEDURES if p["service_line"] == line])
        surgeon = ctx.by_line[line][slot % len(ctx.by_line[line])]
        day = _any_day(ctx, surgeon)
        ctx.reserved_pairs.add((surgeon["surgeon_id"], day.isoformat()))
        capacity = surgeon["block_minutes_by_weekday"][day.weekday()]
        _setup, turnover = ctx.timing(proc, proc["wound_class"])
        need = ctx.in_room_minutes(surgeon, proc, proc["wound_class"]) + turnover
        existing = ctx.surgeon_load.get((surgeon["surgeon_id"], day.isoformat()), 0)
        extra = {"requires_icu_bed": False, "deadline_date": None}
        case = _make_case(ctx, index, scenario, surgeon, proc, day, "ELECTIVE", extra)
        if existing + need <= capacity:
            # Pad the list so the surgeon's requested load really exceeds their allocated block minutes.
            ctx.record_load(surgeon["surgeon_id"], day, max(0, capacity - existing - need) + 30)
        return case

    if scenario == "EMERGENT_BUMP":
        proc = rng.choice([p for p in PROCEDURES if p["case_class"] in ("MAJOR", "COMPLEX")
                           and ctx.capable_rooms(p["equipment"])])
        surgeon = rng.choice(ctx.by_line[proc["service_line"]])
        day = ctx.dates[0]
        return _make_case(ctx, index, scenario, surgeon, proc, day, "EMERGENT",
                          {"deadline_date": day, "wait_days": 0, "asa_physical_status": rng.choice([3, 4, 4, 5])})

    if scenario == "DEADLINE_AT_RISK":
        proc = rng.choice([p for p in PROCEDURES if p["max_wait_days"] is not None and p["max_wait_days"] >= 14])
        surgeon = rng.choice(ctx.by_line[proc["service_line"]])
        late = [d for d in ctx.dates[5:] if d.weekday() in surgeon["available_weekdays"]] or ctx.dates[5:]
        day = rng.choice(late)
        return _make_case(ctx, index, scenario, surgeon, proc, day, "ELECTIVE",
                          {"deadline_date": day + timedelta(days=rng.randint(0, 3)), "requires_icu_bed": False,
                           "wait_days": rng.randint(40, 120)})

    if scenario == "INFECTED_CASE_SEQUENCING":
        proc = rng.choice([p for p in PROCEDURES if p["wound_class"] in ("CONTAMINATED", "DIRTY_INFECTED")])
        surgeon = rng.choice(ctx.by_line[proc["service_line"]])
        day = _any_day(ctx, surgeon)
        return _make_case(ctx, index, scenario, surgeon, proc, day,
                          "URGENT_24H" if proc["wound_class"] == "DIRTY_INFECTED" else "ELECTIVE",
                          {"isolation_required": True, "requires_icu_bed": False, "deadline_date": None,
                           "wait_days": rng.randint(0, 4)})

    # ANAESTHESIA_UNAVAILABLE
    cardiac = slot % 2 == 0
    code = rng.choice(["33533", "33430", "32663"]) if cardiac else rng.choice(["42820", "69436"])
    proc = ctx.procedures[code]
    surgeon = rng.choice(ctx.by_line[proc["service_line"]])
    blocked = [2] if cardiac else [1, 3]
    days = [d for d in ctx.dates if d.weekday() in blocked]
    day = rng.choice(days)
    overrides: dict[str, Any] = {"deadline_date": None}
    if cardiac:
        overrides["requires_icu_bed"] = code != "32663"
    else:
        overrides["patient_age"] = rng.randint(2, 11)
        overrides["requires_icu_bed"] = False
    return _make_case(ctx, index, scenario, surgeon, proc, day, "ELECTIVE", overrides)


def _any_day(ctx: Ctx, surgeon: dict[str, Any]) -> date:
    days = [d for d in ctx.dates if d.weekday() in surgeon["available_weekdays"]]
    return ctx.rng.choice(days or ctx.dates)


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    ctx = Ctx(rng, anchor)
    plan = scenario_plan(count)
    order: list[str] = []
    for name in SCENARIO_WEIGHTS:
        order.extend([name] * plan.get(name, 0))
    order.extend(["CLEAN_ELECTIVE"] * plan["CLEAN_ELECTIVE"])
    counters: dict[str, int] = {}
    cases: list[dict[str, Any]] = []
    for index, scenario in enumerate(order):
        slot = counters.get(scenario, 0)
        counters[scenario] = slot + 1
        if scenario == "CLEAN_ELECTIVE":
            cases.append(_clean_case(ctx, index))
        else:
            cases.append(_scenario_case(ctx, index, scenario, slot))
    rng.shuffle(cases)
    for position, case in enumerate(cases):
        case["case_id"] = f"CASE-{position + 1:05d}"
        case["patient_ref"] = f"PT-{position + 1:06d}"
    procedures = []
    for proc in PROCEDURES:
        timing = CASE_CLASS_TIMING[proc["case_class"]]
        procedures.append({"procedure_code": proc["code"], "name": proc["name"],
                           "service_line": proc["service_line"], "case_class": proc["case_class"],
                           "duration_samples_minutes": ctx.samples[proc["code"]],
                           "setup_minutes": timing["setup_minutes"],
                           "turnover_minutes": timing["turnover_minutes"],
                           "required_equipment": sorted(proc["equipment"]),
                           "required_trays": sorted(proc["trays"]),
                           "anaesthesia_type": proc["anaesthesia_type"], "wound_class": proc["wound_class"],
                           "expected_pacu_minutes": proc["pacu_minutes"],
                           "icu_probability": proc["icu_probability"], "max_wait_days": proc["max_wait_days"]})
    return {
        "rooms": ctx.rooms,
        "blocks": ctx.blocks,
        "turnover_crews": [{"crew_id": cid, "shift_start_minute": ss, "shift_end_minute": se,
                            "max_concurrent_turnovers": 1, "weekdays": [0, 1, 2, 3, 4]}
                           for cid, ss, se in TURNOVER_CREWS],
        "case_class_timing": {"by_case_class": CASE_CLASS_TIMING,
                              "terminal_clean_extra_minutes": TERMINAL_CLEAN_EXTRA,
                              "wound_class_rank": WOUND_RANK},
        "anaesthesia_credentials": ANAESTHESIA_CREDENTIALS,
        "procedures": procedures,
        "surgeons": ctx.surgeons,
        "anaesthesiologists": [{"anaesthesiologist_id": aid, "credentials": sorted(creds), "weekdays": wd,
                                "shift_start_minute": ss, "shift_end_minute": se}
                               for aid, creds, wd, ss, se in ANAESTHESIOLOGISTS],
        "nursing_teams": [{"team_id": tid, "service_lines": sorted(lines), "weekdays": wd,
                           "shift_start_minute": ss, "shift_end_minute": se}
                          for tid, lines, wd, ss, se in NURSING_TEAMS],
        "instrument_trays": [ctx.trays[tid] for tid, _n, _i, _s in TRAYS],
        "pacu": {"bays_by_hour": PACU_BAYS_BY_HOUR, "reduced_capacity_dates": sorted(ctx.pacu_reduced),
                 "reduced_capacity_factor": PACU_REDUCED_FACTOR,
                 "long_stay_threshold_minutes": PACU_LONG_STAY_MINUTES},
        "icu": {"beds_by_date": ctx.icu_beds},
        "cases": cases,
    }


def validate(body: dict[str, Any]) -> None:
    rooms = {r["room_id"]: r for r in body["rooms"]}
    procs = {p["procedure_code"]: p for p in body["procedures"]}
    surgeons = {s["surgeon_id"]: s for s in body["surgeons"]}
    trays = {t["tray_id"]: t for t in body["instrument_trays"]}
    creds = body["anaesthesia_credentials"]
    anaes_by_weekday: dict[int, set[str]] = {w: {"NONE"} for w in range(5)}
    for doctor in body["anaesthesiologists"]:
        for weekday in doctor["weekdays"]:
            anaes_by_weekday[weekday].update(doctor["credentials"])
    block_ids = {b["block_id"] for b in body["blocks"]}
    for block in body["blocks"]:
        if block["room_id"] not in rooms:
            raise AssertionError(f"{block['block_id']}: unknown room")
        if not rooms[block["room_id"]]["staffed_start_minute"] <= block["start_minute"] < block["end_minute"] \
                <= rooms[block["room_id"]]["staffed_end_minute"]:
            raise AssertionError(f"{block['block_id']}: block outside staffed hours")
    for surgeon in body["surgeons"]:
        for bid in surgeon["owned_block_ids"]:
            if bid not in block_ids:
                raise AssertionError(f"{surgeon['surgeon_id']}: unknown block {bid}")
        if len(surgeon["block_minutes_by_weekday"]) != 5:
            raise AssertionError(f"{surgeon['surgeon_id']}: block minutes must cover 5 weekdays")
    for proc in body["procedures"]:
        if len(proc["duration_samples_minutes"]) != DURATION_SAMPLES:
            raise AssertionError(f"{proc['procedure_code']}: wrong sample count")
        if min(proc["duration_samples_minutes"]) <= 0:
            raise AssertionError(f"{proc['procedure_code']}: non-positive duration sample")
    pacu_reduced = set(body["pacu"]["reduced_capacity_dates"])
    pacu_supply = sum(body["pacu"]["bays_by_hour"]) * body["pacu"]["reduced_capacity_factor"]
    pacu_demand: dict[str, float] = {}
    seen_ids: set[str] = set()
    seen_refs: set[str] = set()
    for case in body["cases"]:
        cid = case["case_id"]
        if cid in seen_ids or case["patient_ref"] in seen_refs:
            raise AssertionError(f"{cid}: duplicate case or patient reference")
        seen_ids.add(cid)
        seen_refs.add(case["patient_ref"])
        if case["procedure_code"] not in procs or case["surgeon_id"] not in surgeons:
            raise AssertionError(f"{cid}: unknown procedure or surgeon")
        surgeon = surgeons[case["surgeon_id"]]
        if surgeon["service_line"] != case["service_line"]:
            raise AssertionError(f"{cid}: surgeon outside the case service line")
        for tray in case["required_trays"]:
            if tray not in trays:
                raise AssertionError(f"{cid}: unknown tray {tray}")
        for item in case["required_equipment"]:
            if item not in CAPABILITIES:
                raise AssertionError(f"{cid}: unknown capability {item}")
        if not 1 <= case["asa_physical_status"] <= 5 or case["patient_age"] < 0:
            raise AssertionError(f"{cid}: bad ASA status or age")
        if case["expected_pacu_minutes"] < 0 or case["setup_minutes"] <= 0 or case["turnover_minutes"] <= 0:
            raise AssertionError(f"{cid}: bad timing fields")
        if case["wound_class"] not in WOUND_CLASSES or case["priority"] not in PRIORITIES:
            raise AssertionError(f"{cid}: bad wound class or priority")
        day = case["requested_date"]
        pacu_demand[day] = pacu_demand.get(day, 0.0) + case["expected_pacu_minutes"] / 60.0
        capable = [rid for rid, room in rooms.items()
                   if set(case["required_equipment"]).issubset(set(room["capabilities"]))]
        scenario = case["synthetic_scenario"]
        if scenario == "EQUIPMENT_CONFLICT":
            if capable:
                raise AssertionError(f"{cid}: EQUIPMENT_CONFLICT case has a capable room")
        elif not capable:
            raise AssertionError(f"{cid}: no capable room for a non-conflict case")
        if scenario == "ICU_REQUIRED_NO_BED":
            if not case["requires_icu_bed"] or body["icu"]["beds_by_date"].get(day, 1) != 0:
                raise AssertionError(f"{cid}: ICU scenario is not on a zero-bed date")
        if scenario == "TRAY_UNAVAILABLE":
            if not any(day in trays[t]["out_of_service_dates"] for t in case["required_trays"]):
                raise AssertionError(f"{cid}: TRAY_UNAVAILABLE case has every tray in service")
        if scenario == "ANAESTHESIA_UNAVAILABLE":
            weekday = date.fromisoformat(day).weekday()
            if creds[case["anaesthesia_type"]] in anaes_by_weekday[weekday]:
                raise AssertionError(f"{cid}: anaesthesia credential is actually on duty")
        if scenario == "PACU_BOTTLENECK":
            if day not in pacu_reduced or case["expected_pacu_minutes"] < PACU_LONG_STAY_MINUTES:
                raise AssertionError(f"{cid}: PACU scenario is not a long stay on a reduced date")
        if scenario == "CLEAN_ELECTIVE":
            weekday = date.fromisoformat(day).weekday()
            if case["deadline_date"] is not None or case["requires_icu_bed"] or case["isolation_required"]:
                raise AssertionError(f"{cid}: clean case carries a deadline, ICU or isolation need")
            if case["wound_class"] not in ("CLEAN", "CLEAN_CONTAMINATED"):
                raise AssertionError(f"{cid}: clean case is not a clean wound class")
            if day in pacu_reduced or creds[case["anaesthesia_type"]] not in anaes_by_weekday[weekday]:
                raise AssertionError(f"{cid}: clean case lands on a constrained date")
            if surgeon["block_minutes_by_weekday"][weekday] <= 0:
                raise AssertionError(f"{cid}: clean case on a day the surgeon has no block")
            if any(day in trays[t]["out_of_service_dates"] for t in case["required_trays"]):
                raise AssertionError(f"{cid}: clean case needs a tray that is out of service")
    for day in sorted(pacu_reduced):
        if pacu_demand.get(day, 0.0) <= pacu_supply:
            raise AssertionError(f"{day}: reduced PACU date is not oversubscribed "
                                 f"({pacu_demand.get(day, 0.0):.1f} <= {pacu_supply:.1f} bay-hours)")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    dates = sorted(body["icu"]["beds_by_date"])
    return {"metadata": {"dataset": "surgical_cases", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["cases"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "horizon_dates": dates, "horizon_start_date": dates[0], "horizon_end_date": dates[-1],
                         "credibility_cases": CREDIBILITY_CASES, "currency": "USD",
                         "notes": "Minutes are local clock minutes from midnight; durations in minutes; "
                                  "all patients, surgeons and rooms are fictional and patient references "
                                  "are pseudonymous."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    priorities: dict[str, int] = {}
    for case in payload["cases"]:
        counts[case["synthetic_scenario"]] = counts.get(case["synthetic_scenario"], 0) + 1
        priorities[case["priority"]] = priorities.get(case["priority"], 0) + 1
    minutes = sum(c["setup_minutes"] + c["surgeon_estimate_minutes"] + c["turnover_minutes"]
                  for c in payload["cases"])
    block_minutes = sum(b["end_minute"] - b["start_minute"] for b in payload["blocks"]) * 2
    return [f"scenarios: {dict(sorted(counts.items()))}",
            f"priorities: {dict(sorted(priorities.items()))}, icu cases: "
            f"{sum(1 for c in payload['cases'] if c['requires_icu_bed'])}, "
            f"deadlines: {sum(1 for c in payload['cases'] if c['deadline_date'])}",
            f"requested {minutes} case minutes against {block_minutes} block minutes "
            f"over {len(payload['metadata']['horizon_dates'])} dates"]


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
