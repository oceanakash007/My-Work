#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``ed_census.json`` for the Emergency Department Triage & Bed Flow
service.

Sections
--------
* ``facility``: a fictional emergency department (Fernhollow General
  Hospital) with its IANA time zone (America/Chicago).
* ``shifts``: DAY 07:00-15:00, EVENING 15:00-23:00 and NIGHT 23:00-07:00,
  in hospital-local time.
* ``staffing``: registered nurses per zone and shift with the maximum
  patients per nurse (1:2 in resuscitation, 1:4 elsewhere; fast track is
  closed at night), and ``providers``: emergency physicians and advanced
  practice providers per shift.
* ``beds``: 60 treatment spaces in six zones (RESUS, ACUTE, FAST_TRACK,
  PEDS, BEHAVIORAL, HALLWAY). Each bed lists the isolation precautions it
  supports: airborne-infection isolation rooms (AIIR) support airborne,
  droplet and contact; single rooms support droplet and contact; open bays
  and hallway spaces support none. Status is AVAILABLE, OCCUPIED, CLEANING
  or BLOCKED.
* ``visits``: 500 ED visits arriving over the 48 hours before the anchor,
  with arrival mode, age, sex, pregnancy, chief complaint category and
  text, structured triage flags, pain score (0-10), the triage nurse's
  expected resources (labs, ECG, imaging modalities, IV fluids, IV/IM/
  nebulised medication, specialty consult, simple or complex procedure),
  isolation precautions, time-stamped vital-sign sets (HR, RR, SpO2,
  systolic BP, temperature, AVPU, new confusion, supplemental oxygen) and
  the flow timestamps (triage, roomed, provider seen, admit decision,
  departure). Status is WAITING, IN_BED, BOARDING, DISCHARGED or LWBS.

The visit timeline comes from a minute-by-minute discrete-event simulation
of the department: arrivals follow a local-time hourly profile; beds are
filled in acuity order subject to zone rules, isolation capability and
nurse-ratio caps for the shift; patients may leave without being seen as
waits grow; admitted patients board in their ED bed until an inpatient bed
opens, and vacated beds are cleaned before reuse.

Ground truth (never read by the service)
----------------------------------------
* ``synthetic_true_esi``: the expert-review ESI level for the clinical
  scenario. Most visits are documented consistently with it; seeded
  exceptions include atypical presentations with no high-risk flag (occult
  ACS, elderly abdominal pain), anxiety with tachycardia, pain scores near
  the severe-pain cut-off, and about 6 % of visits whose expected resources
  were mis-estimated at triage.
* ``synthetic_deteriorates`` and ``synthetic_deterioration_onset_at``:
  patients whose condition worsened after triage (septic, respiratory,
  haemorrhagic, cardiac or neurological pattern) before they left the ED or
  the snapshot time. Later vital-sign sets reflect the deterioration only if
  they were taken after the onset.
* ``synthetic_scenario``: the scenario name.

Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "ed_census.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 24_2026
SCHEMA_VERSION = "1.0.0"

TIMEZONE = "America/Chicago"
WINDOW_HOURS = 48
FACILITY = {"facility_id": "ED-FERNHOLLOW", "name": "Fernhollow General Hospital Emergency Department",
            "timezone": TIMEZONE}
SHIFTS = [("DAY", "07:00", "15:00"), ("EVENING", "15:00", "23:00"), ("NIGHT", "23:00", "07:00")]
AIIR = ["CONTACT", "DROPLET", "AIRBORNE"]
ROOM = ["CONTACT", "DROPLET"]
OPEN: list[str] = []
# zone, label, [(count, isolation capability)]
BED_LAYOUT = [
    ("RESUS", "Resus Bay", [(1, AIIR), (3, ROOM)]),
    ("ACUTE", "Acute Room", [(3, AIIR), (15, ROOM), (10, OPEN)]),
    ("FAST_TRACK", "Fast Track Chair", [(2, ROOM), (6, OPEN)]),
    ("PEDS", "Pediatric Room", [(1, AIIR), (3, ROOM), (2, OPEN)]),
    ("BEHAVIORAL", "Behavioral Safe Room", [(2, ROOM), (4, OPEN)]),
    ("HALLWAY", "Hallway Space", [(8, OPEN)]),
]
BED_PREFIX = {"RESUS": "R", "ACUTE": "A", "FAST_TRACK": "F", "PEDS": "P", "BEHAVIORAL": "B", "HALLWAY": "H"}
BLOCKED_BEDS = {"A28", "H08"}
# zone -> (max patients per nurse, {shift: nurses})
STAFFING = {
    "RESUS": (2, {"DAY": 2, "EVENING": 2, "NIGHT": 2}),
    "ACUTE": (4, {"DAY": 7, "EVENING": 7, "NIGHT": 6}),
    "FAST_TRACK": (4, {"DAY": 2, "EVENING": 3, "NIGHT": 0}),
    "PEDS": (4, {"DAY": 2, "EVENING": 2, "NIGHT": 1}),
    "BEHAVIORAL": (4, {"DAY": 1, "EVENING": 2, "NIGHT": 1}),
    "HALLWAY": (4, {"DAY": 1, "EVENING": 2, "NIGHT": 1}),
}
PROVIDERS = {"DAY": 4, "EVENING": 5, "NIGHT": 3}
# Relative arrival intensity by local hour 0-23.
HOURLY_WEIGHTS = [3.0, 2.5, 2.0, 1.8, 1.6, 1.8, 2.5, 3.5, 5.0, 6.0, 6.5, 6.6, 6.4, 6.2, 6.0, 6.0, 6.2, 6.3, 6.2,
                  5.8, 5.2, 4.6, 4.0, 3.4]
# LWBS hazard per 1,000 waiting minutes by ESI, scaled by (1 + wait / 90).
LWBS_HAZARD = {1: 0.0, 2: 0.01, 3: 0.08, 4: 0.35, 5: 0.50}
EMS_PROBABILITY = {1: 0.9, 2: 0.45, 3: 0.25, 4: 0.06, 5: 0.03}
DETERIORATION_SCALE = 1.4  # multiplies each scenario's deterioration probability


def S(name: str, cat: str, esi: int, age: tuple, w: float, text: list[str], res: tuple = (), imaging: tuple = (),
      procedure: str = "NONE", flags: tuple = (), v: dict | None = None, pain: tuple | None = None,
      iso: dict | None = None, admit: float = 0.0, det: float = 0.0, pat: str = "SEPTIC", sex: str | None = None,
      preg: bool = False, high_pain_p: float = 0.0, dz_ok: bool = False, board_median: float = 200.0) -> dict:
    return {"name": name, "cat": cat, "esi": esi, "age": age, "w": w, "text": text, "res": set(res),
            "imaging": list(imaging), "procedure": procedure, "flags": list(flags), "v": v or {}, "pain": pain,
            "iso": iso or {}, "admit": admit, "det": det, "pat": pat, "sex": sex, "preg": preg,
            "high_pain_p": high_pain_p, "dz_ok": dz_ok, "board_median": board_median}


SCENARIOS = [
    # ---- ESI 1 -------------------------------------------------------------------------------------------- #
    S("SEPTIC_SHOCK", "FEVER_INFECTION", 1, (60, 92), 0.5, ["Fever, confused, low blood pressure per EMS"],
      res=("labs", "iv_fluids", "iv_meds", "consult"), imaging=("XRAY",), admit=1.0,
      v={"hr": (118, 140), "rr": (26, 34), "spo2": (88, 93), "sbp": (66, 78), "temp": (38.6, 40.1),
         "avpu": {"A": 0.5, "V": 0.5}, "conf": 0.7, "o2": 0.7}),
    S("OPIOID_OVERDOSE", "OVERDOSE_TOXIC", 1, (18, 60), 0.5, ["Found unresponsive, suspected opioid overdose"],
      res=("labs", "iv_meds"), admit=0.4, flags=("EMERGENT_MEDICATION_REQUIRED",),
      v={"rr": (4, 8), "spo2": (78, 88), "hr": (52, 70), "sbp": (95, 120), "avpu": {"P": 0.6, "U": 0.4}}),
    S("MAJOR_TRAUMA_HEMORRHAGE", "TRAUMA_MAJOR", 1, (18, 70), 0.4, ["High-speed MVC, uncontrolled bleeding"],
      res=("labs", "iv_fluids", "consult"), imaging=("XRAY", "CT"), procedure="COMPLEX", flags=("MAJOR_HEMORRHAGE",),
      admit=0.95, v={"hr": (122, 148), "sbp": (68, 86), "rr": (22, 30), "spo2": (91, 96)}),
    S("STATUS_EPILEPTICUS", "NEURO", 1, (5, 70), 0.3, ["Continuous seizure activity for 10 minutes"],
      res=("labs", "iv_meds"), imaging=("CT",), flags=("ACTIVE_SEIZURE",), admit=0.8,
      v={"avpu": {"U": 1.0}, "spo2": (90, 95)}),
    S("ANAPHYLAXIS", "ALLERGIC_REACTION", 1, (8, 60), 0.3, ["Throat swelling and wheeze after peanut exposure"],
      res=("iv_fluids", "iv_meds"), flags=("SEVERE_RESPIRATORY_DISTRESS",), admit=0.3,
      v={"hr": (115, 140), "sbp": (72, 88), "spo2": (88, 92), "rr": (26, 32)}),
    S("RESPIRATORY_FAILURE", "SHORTNESS_OF_BREATH", 1, (60, 85), 0.3, ["Severe shortness of breath, cannot speak"],
      res=("labs", "iv_meds"), imaging=("XRAY",), admit=1.0,
      v={"spo2": (80, 88), "rr": (30, 38), "hr": (110, 130), "avpu": {"A": 0.6, "V": 0.4}, "o2": 1.0}),
    # ---- ESI 2 -------------------------------------------------------------------------------------------- #
    S("CHEST_PAIN_ACS", "CHEST_PAIN", 2, (45, 85), 5.0, ["Chest pressure radiating to left arm",
                                                         "Crushing chest pain with sweating"],
      res=("labs", "ecg", "iv_meds"), imaging=("XRAY",), flags=("CHEST_PAIN_SUSPECTED_ACS",), pain=(3, 7),
      admit=0.5, det=0.12, pat="CARDIAC", v={"hr": (70, 98), "sbp": (120, 170)}),
    S("STROKE_SYMPTOMS", "NEURO", 2, (50, 90), 2.5, ["Sudden right-sided weakness and slurred speech",
                                                      "Facial droop since this morning"],
      res=("labs", "ecg", "consult"), imaging=("CT",), flags=("STROKE_SYMPTOMS",), admit=0.75, det=0.1,
      pat="NEURO", v={"sbp": (150, 195)}),
    S("SEPSIS_SUSPECTED", "FEVER_INFECTION", 2, (55, 92), 2.5, ["Fever and chills, feels very weak"],
      res=("labs", "iv_fluids", "iv_meds"), imaging=("XRAY",), admit=0.8, det=0.35, pat="SEPTIC",
      v={"hr": (104, 122), "rr": (21, 25), "temp": (38.3, 39.6), "sbp": (96, 118), "spo2": (92, 96)}),
    S("COPD_ASTHMA_EXACERBATION", "SHORTNESS_OF_BREATH", 2, (25, 85), 2.0, ["Wheezing and short of breath"],
      res=("labs", "iv_meds"), imaging=("XRAY",), admit=0.4, det=0.2, pat="RESPIRATORY",
      v={"hr": (102, 122), "rr": (23, 29), "spo2": (90, 93), "o2": 0.4}),
    S("SUICIDAL_IDEATION", "PSYCHIATRIC", 2, (14, 70), 2.2, ["Suicidal thoughts with a plan"],
      res=("labs", "consult"), flags=("SUICIDAL_OR_HOMICIDAL",), admit=0.5, board_median=600.0),
    S("ECTOPIC_RISK", "OB_GYN", 2, (18, 40), 0.8, ["Lower abdominal pain and spotting, positive home pregnancy test"],
      res=("labs", "iv_fluids"), imaging=("ULTRASOUND",), flags=("ECTOPIC_RISK",), pain=(5, 8), admit=0.35,
      det=0.15, pat="HEMORRHAGIC", sex="F", preg=True),
    S("GI_BLEED", "ABDOMINAL_PAIN", 2, (50, 90), 1.5, ["Black tarry stools and dizziness", "Vomiting blood"],
      res=("labs", "iv_fluids", "consult"), admit=0.8, det=0.3, pat="HEMORRHAGIC",
      v={"hr": (102, 118), "sbp": (98, 118)}),
    S("DKA", "GENERAL_WEAKNESS", 2, (16, 50), 0.8, ["High blood sugar, vomiting, rapid breathing"],
      res=("labs", "iv_fluids", "iv_meds"), admit=0.8, det=0.1, pat="SEPTIC", v={"hr": (104, 124), "rr": (22, 28)}),
    S("RENAL_COLIC_SEVERE", "GENITOURINARY", 2, (25, 65), 1.5, ["Severe flank pain radiating to groin"],
      res=("labs", "iv_meds"), imaging=("CT",), pain=(8, 10), admit=0.1, v={"hr": (80, 98)}),
    S("INFANT_FEVER", "FEVER_INFECTION", 2, ("M", 0, 2), 0.6, ["Fever in a young infant"],
      res=("labs",), admit=0.6, det=0.1, pat="SEPTIC", v={"temp": (38.0, 39.2)}),
    S("PEDS_RESPIRATORY_DISTRESS", "SHORTNESS_OF_BREATH", 2, (1, 6), 1.0, ["Fast breathing and retractions"],
      res=("iv_meds",), imaging=("XRAY",), admit=0.35, det=0.2, pat="RESPIRATORY",
      v={"rr_dz": (3, 10), "hr_dz": (-20, 5), "spo2": (90, 93)}),
    S("HIGH_RISK_TRAUMA", "TRAUMA_MAJOR", 2, (18, 85), 1.3, ["Fall from ladder, on anticoagulants",
                                                              "Rollover MVC, ambulatory at scene"],
      res=("labs",), imaging=("XRAY", "CT"), flags=("HIGH_RISK_MECHANISM",), pain=(4, 8), admit=0.3, det=0.08,
      pat="HEMORRHAGIC"),
    S("ALTERED_MENTAL_STATUS", "NEURO", 2, (70, 95), 1.0, ["New confusion since yesterday per family"],
      res=("labs", "ecg"), imaging=("CT",), admit=0.7, det=0.15, pat="SEPTIC",
      v={"avpu": {"A": 0.65, "V": 0.35}, "conf": 1.0}),
    S("IMMUNOCOMPROMISED_FEVER", "FEVER_INFECTION", 2, (30, 75), 0.6, ["Fever during chemotherapy"],
      res=("labs", "iv_meds"), imaging=("XRAY",), flags=("IMMUNOCOMPROMISED_FEVER",), admit=0.7, det=0.2,
      pat="SEPTIC", v={"temp": (38.2, 39.4), "hr": (88, 100)}),
    S("THUNDERCLAP_HEADACHE", "NEURO", 2, (30, 70), 0.4, ["Worst headache of life, sudden onset"],
      res=("labs",), imaging=("CT",), flags=("SUDDEN_SEVERE_HEADACHE",), pain=(8, 10), admit=0.3),
    S("OCCULT_ACS", "GENERAL_WEAKNESS", 2, (60, 88), 1.6, ["Fatigue and nausea for two days", "Feels unwell, weak"],
      res=("labs", "ecg"), admit=0.6, det=0.1, pat="CARDIAC"),
    S("ELDERLY_ABDOMINAL_HIGH_RISK", "ABDOMINAL_PAIN", 2, (70, 92), 0.8, ["Abdominal pain since last night"],
      res=("labs", "iv_meds"), imaging=("CT",), pain=(3, 6), admit=0.6, det=0.2, pat="HEMORRHAGIC"),
    # ---- ESI 3 -------------------------------------------------------------------------------------------- #
    S("ABDOMINAL_PAIN_MODERATE", "ABDOMINAL_PAIN", 3, (18, 80), 8.0, ["Right lower quadrant pain",
                                                                      "Epigastric pain with nausea"],
      res=("labs", "iv_meds"), imaging=("CT",), pain=(3, 6), high_pain_p=0.12, admit=0.2, det=0.05, pat="SEPTIC"),
    S("CHEST_PAIN_LOW_RISK", "CHEST_PAIN", 3, (20, 50), 4.0, ["Sharp chest pain worse with breathing"],
      res=("labs", "ecg"), imaging=("XRAY",), pain=(2, 6), admit=0.05),
    S("PNEUMONIA_STABLE", "SHORTNESS_OF_BREATH", 3, (30, 85), 3.5, ["Cough and fever for four days"],
      res=("labs", "iv_meds"), imaging=("XRAY",), admit=0.45, det=0.25, pat="RESPIRATORY", iso={"DROPLET": 0.2},
      v={"temp": (37.8, 38.9), "hr": (86, 97), "rr": (17, 19), "spo2": (93, 96)}),
    S("PYELONEPHRITIS", "GENITOURINARY", 3, (18, 75), 2.5, ["Burning urination, fever and flank pain"],
      res=("labs", "iv_fluids", "iv_meds"), pain=(3, 6), admit=0.3, det=0.15, pat="SEPTIC",
      v={"temp": (38.1, 39.2), "hr": (86, 97)}),
    S("CELLULITIS_ABSCESS", "SKIN_WOUND", 3, (18, 75), 3.0, ["Red swollen leg", "Painful abscess on thigh"],
      res=("labs", "iv_meds"), iso={"CONTACT": 0.35}, admit=0.25, det=0.05, pat="SEPTIC", v={"temp": (36.8, 38.4)}),
    S("HIP_FRACTURE_FALL", "MUSCULOSKELETAL", 3, (70, 95), 2.0, ["Fall at home, cannot bear weight"],
      res=("labs", "ecg", "consult"), imaging=("XRAY",), pain=(5, 9), admit=0.85, det=0.05, pat="CARDIAC"),
    S("VOMITING_DEHYDRATION", "ABDOMINAL_PAIN", 3, (18, 70), 3.0, ["Vomiting and diarrhea, cannot keep fluids down"],
      res=("labs", "iv_fluids", "iv_meds"), pain=(2, 5), admit=0.1, v={"hr": (84, 97)}),
    S("MIGRAINE", "NEURO", 3, (18, 55), 2.0, ["Migraine not relieved by usual medication"],
      res=("iv_fluids", "iv_meds"), pain=(5, 9), admit=0.02),
    S("SYNCOPE", "GENERAL_WEAKNESS", 3, (40, 90), 2.5, ["Passed out at church, now feels fine"],
      res=("labs", "ecg"), admit=0.35, det=0.06, pat="CARDIAC"),
    S("TB_RISK_COUGH", "SHORTNESS_OF_BREATH", 3, (25, 70), 0.6, ["Cough for six weeks, night sweats, weight loss"],
      res=("labs",), imaging=("XRAY",), iso={"AIRBORNE": 1.0}, admit=0.5, det=0.1, pat="RESPIRATORY",
      v={"temp": (37.6, 38.6)}),
    S("INFLUENZA_LIKE_ILLNESS", "FEVER_INFECTION", 3, (18, 80), 2.0, ["Fever, body aches and cough"],
      res=("labs", "iv_fluids"), imaging=("XRAY",), iso={"DROPLET": 1.0}, admit=0.15, det=0.12,
      pat="RESPIRATORY", v={"temp": (38.0, 39.2), "hr": (86, 97)}),
    S("C_DIFF_DIARRHEA", "ABDOMINAL_PAIN", 3, (50, 90), 0.8, ["Watery diarrhea after antibiotics"],
      res=("labs", "iv_fluids"), iso={"CONTACT": 1.0}, pain=(2, 5), admit=0.4, det=0.1, pat="SEPTIC"),
    S("PEDS_DEHYDRATION", "ABDOMINAL_PAIN", 3, (1, 10), 1.5, ["Vomiting since yesterday, few wet diapers"],
      res=("labs", "iv_fluids"), iso={"CONTACT": 0.3}, admit=0.15, v={"hr_dz": (-25, -6)}),
    S("AGITATED_INTOXICATED", "OVERDOSE_TOXIC", 3, (18, 55), 2.0, ["Intoxicated and agitated, brought by police"],
      res=("labs", "iv_meds"), admit=0.1),
    S("PSYCH_EVALUATION", "PSYCHIATRIC", 3, (16, 70), 2.5, ["Worsening depression, requests evaluation",
                                                             "Hearing voices"],
      res=("labs", "consult"), admit=0.35, board_median=600.0),
    S("EARLY_PREGNANCY_BLEEDING", "OB_GYN", 3, (18, 42), 1.0, ["Vaginal bleeding at 9 weeks pregnant"],
      res=("labs",), imaging=("ULTRASOUND",), pain=(2, 6), admit=0.05, sex="F", preg=True),
    S("ANXIETY_TACHYCARDIA", "CHEST_PAIN", 3, (18, 45), 1.2, ["Palpitations and feeling anxious"],
      res=("labs", "ecg"), pain=(1, 4), admit=0.02, dz_ok=True, v={"hr": (104, 118)}),
    # ---- ESI 4 -------------------------------------------------------------------------------------------- #
    S("ANKLE_WRIST_INJURY", "MUSCULOSKELETAL", 4, (8, 70), 7.0, ["Twisted ankle playing basketball",
                                                                 "Fell on outstretched hand"],
      imaging=("XRAY",), pain=(3, 7)),
    S("SIMPLE_LACERATION", "SKIN_WOUND", 4, (3, 75), 5.0, ["Cut finger while cooking", "Laceration to forehead"],
      procedure="SIMPLE", pain=(2, 5)),
    S("UTI_SIMPLE", "GENITOURINARY", 4, (18, 65), 3.0, ["Burning with urination"], res=("labs",), sex="F",
      pain=(1, 4)),
    S("BACK_PAIN", "MUSCULOSKELETAL", 4, (25, 65), 3.0, ["Low back pain after lifting"], res=("iv_meds",),
      pain=(4, 8)),
    S("PEDS_FEVER_SIMPLE", "FEVER_INFECTION", 4, (1, 10), 2.5, ["Fever since this morning"], res=("labs",),
      v={"temp": (38.1, 39.6)}),
    S("PEDS_FOREARM_INJURY", "MUSCULOSKELETAL", 4, (3, 15), 2.0, ["Fell off monkey bars, arm pain"],
      imaging=("XRAY",), pain=(3, 7)),
    S("PEDS_ASTHMA_MILD", "SHORTNESS_OF_BREATH", 4, (4, 15), 1.2, ["Mild wheeze, used inhaler at home"],
      res=("iv_meds",), v={"spo2": (94, 97)}),
    S("EYE_FOREIGN_BODY", "ENT_EYE", 4, (20, 60), 1.0, ["Something in right eye while grinding metal"],
      procedure="SIMPLE", pain=(3, 6)),
    # ---- ESI 5 -------------------------------------------------------------------------------------------- #
    S("MEDICATION_REFILL", "MINOR_OTHER", 5, (25, 80), 2.0, ["Ran out of blood pressure medication"]),
    S("RASH_MILD", "SKIN_WOUND", 5, (2, 70), 2.0, ["Itchy rash for three days"]),
    S("COMMON_COLD", "ENT_EYE", 5, (1, 60), 2.5, ["Runny nose and cough"], iso={"DROPLET": 0.5}),
    S("SORE_THROAT", "ENT_EYE", 5, (5, 40), 1.5, ["Sore throat for two days"], pain=(2, 5)),
    S("DENTAL_PAIN", "ENT_EYE", 5, (18, 60), 1.0, ["Toothache"], pain=(4, 7)),
    S("CONJUNCTIVITIS", "ENT_EYE", 5, (2, 50), 0.8, ["Red, crusty eye"], iso={"CONTACT": 0.6}),
]


def danger_zone(age_years: int, age_months: int | None) -> tuple[int, int]:
    """ESI v4 danger-zone HR and RR upper limits by age."""
    months = age_months if age_months is not None else age_years * 12
    if months < 3:
        return 180, 50
    if age_years < 3:
        return 160, 40
    if age_years <= 8:
        return 140, 30
    return 100, 20


def base_vitals(rng: random.Random, age_years: int, age_months: int | None) -> dict[str, Any]:
    months = age_months if age_months is not None else age_years * 12
    if months < 3:
        hr, rr, sbp = rng.uniform(120, 160), rng.uniform(32, 46), rng.uniform(65, 85)
    elif age_years < 3:
        hr, rr, sbp = rng.uniform(95, 140), rng.uniform(24, 36), rng.uniform(80, 100)
    elif age_years <= 8:
        hr, rr, sbp = rng.uniform(75, 118), rng.uniform(18, 26), rng.uniform(90, 108)
    elif age_years < 16:
        hr, rr, sbp = rng.uniform(62, 96), rng.uniform(14, 19), rng.uniform(100, 120)
    else:
        older = max(0, age_years - 40)
        hr, rr = rng.uniform(60, 92), rng.uniform(12, 18)
        sbp = rng.uniform(108 + min(30.0, older * 0.6), 135 + min(25.0, older * 0.5))
    return {"hr": hr, "rr": rr, "sbp": sbp, "spo2": rng.uniform(96, 100) if age_years < 65 else rng.uniform(94, 99),
            "temp": rng.uniform(36.3, 37.4), "avpu": "A", "conf": False, "o2": False}


def resource_rows(res: set, imaging: list[str], procedure: str) -> int:
    rows = sum(1 for k in ("labs", "iv_fluids", "iv_meds", "consult") if k in res)
    rows += 1 if ("ecg" in res or "XRAY" in imaging) else 0
    rows += 1 if any(m in imaging for m in ("CT", "ULTRASOUND", "MRI")) else 0
    return rows + {"NONE": 0, "SIMPLE": 1, "COMPLEX": 2}[procedure]


def make_patient(rng: random.Random, sc: dict, idx: int, seed: int) -> dict[str, Any]:
    age = sc["age"]
    if age[0] == "M":
        age_months = rng.randint(age[1], age[2])
        age_years = age_months // 12
    else:
        age_years = rng.randint(age[0], age[1])
        age_months = age_years * 12 + rng.randint(0, 11) if age_years < 3 else None
    sex = sc["sex"] or rng.choices(["F", "M", "X"], weights=[49, 50, 1], k=1)[0]
    v = base_vitals(rng, age_years, age_months)
    norm = dict(v)
    over = sc["v"]
    dz_hr, dz_rr = danger_zone(age_years, age_months)
    for key in ("hr", "rr", "spo2", "sbp", "temp"):
        if key in over:
            v[key] = rng.uniform(*over[key])
    if "hr_dz" in over:
        v["hr"] = dz_hr + rng.uniform(*over["hr_dz"])
    if "rr_dz" in over:
        v["rr"] = dz_rr + rng.uniform(*over["rr_dz"])
    if "temp" in over and "hr" not in over and "hr_dz" not in over and v["temp"] > 37.5:
        v["hr"] += 8 * (v["temp"] - 37.5)
    if "avpu" in over:
        options = list(over["avpu"])
        v["avpu"] = rng.choices(options, weights=[over["avpu"][o] for o in options], k=1)[0]
    if v["avpu"] == "A" and rng.random() < over.get("conf", 0.0):
        v["conf"] = True
    if rng.random() < over.get("o2", 0.0):
        v["o2"] = True
    rows = resource_rows(sc["res"], sc["imaging"], sc["procedure"])
    if sc["esi"] >= 3 and rows >= 2 and not sc["dz_ok"]:
        # Keep documented ESI 3 scenarios clear of the danger zone, with a little margin for noise.
        v["hr"] = min(v["hr"], dz_hr - 3)
        v["rr"] = min(v["rr"], dz_rr - 1)
        v["spo2"] = max(v["spo2"], 93)
    if sc["pain"] is not None and v["avpu"] == "A" and age_years >= 4:
        lo, hi = sc["pain"]
        pain = rng.randint(7, 8) if rng.random() < sc["high_pain_p"] else rng.randint(lo, hi)
    elif v["avpu"] == "A" and age_years >= 4:
        pain = rng.randint(0, 3)
    else:
        pain = None
    iso = "NONE"
    r = rng.random()
    acc = 0.0
    for kind, p in sc["iso"].items():
        acc += p
        if r < acc:
            iso = kind
            break
    res = set(sc["res"])
    imaging = list(sc["imaging"])
    procedure = sc["procedure"]
    noise = None
    if rng.random() < 0.06:
        if rows > 0 and rng.random() < 0.5:
            present = [k for k in ("labs", "ecg", "iv_fluids", "iv_meds", "consult") if k in res]
            if present:
                res.discard(rng.choice(present))
            elif imaging:
                imaging.pop()
            else:
                procedure = "NONE"
            noise = "RESOURCE_UNDERESTIMATED"
        else:
            if "labs" not in res:
                res.add("labs")
            elif "XRAY" not in imaging and "ecg" not in res:
                imaging.append("XRAY")
            else:
                res.add("consult")
            noise = "RESOURCE_OVERESTIMATED"
    det = rng.random() < sc["det"] * DETERIORATION_SCALE
    pattern = None
    if det:
        kind = sc["pat"]
        pattern = {"kind": kind}
        if kind == "SEPTIC":
            pattern.update(hr=rng.uniform(22, 32), rr=rng.uniform(7, 10), sbp=-rng.uniform(25, 35),
                           temp=rng.uniform(0.4, 0.9), spo2=-rng.uniform(2, 4), conf=rng.random() < 0.5)
        elif kind == "RESPIRATORY":
            pattern.update(hr=rng.uniform(14, 22), rr=rng.uniform(7, 10), sbp=0.0, temp=0.0,
                           spo2=-rng.uniform(6, 9), o2=rng.random() < 0.7)
        elif kind == "HEMORRHAGIC":
            pattern.update(hr=rng.uniform(25, 35), rr=rng.uniform(3, 6), sbp=-rng.uniform(28, 40), temp=0.0,
                           spo2=-rng.uniform(0, 2))
        elif kind == "CARDIAC":
            pattern.update(hr=rng.uniform(18, 28), rr=rng.uniform(4, 7), sbp=-rng.uniform(22, 32), temp=0.0,
                           spo2=-rng.uniform(3, 5))
        else:
            pattern.update(hr=0.0, rr=0.0, sbp=rng.uniform(10, 20), temp=0.0, spo2=0.0,
                           avpu="V" if rng.random() < 0.6 else None, conf=True)
        if age_years < 16 and kind in ("SEPTIC", "RESPIRATORY"):
            pattern["rr_factor"] = 1 + rng.uniform(0.35, 0.5)
            pattern["hr_factor"] = 1 + rng.uniform(0.25, 0.35)
    token = hashlib.sha256(f"{seed}:{idx}".encode()).hexdigest()[:10].upper()
    return {"sc": sc, "esi": sc["esi"], "age_years": age_years, "age_months": age_months, "sex": sex,
            "preg": sc["preg"], "v0": v, "norm": norm, "pain": pain, "iso": iso, "res": res, "imaging": imaging,
            "procedure": procedure, "noise": noise, "det": det, "pattern": pattern, "token": f"PT-{token}",
            "child": age_years < 18, "psych": sc["cat"] == "PSYCHIATRIC"}


def shift_of(local: datetime) -> str:
    minute = local.hour * 60 + local.minute
    if 7 * 60 <= minute < 15 * 60:
        return "DAY"
    if 15 * 60 <= minute < 23 * 60:
        return "EVENING"
    return "NIGHT"


def sim_zones(p: dict[str, Any]) -> list[str]:
    esi = p["esi"]
    if esi == 1:
        return ["RESUS", "PEDS" if p["child"] else "ACUTE"]
    if p["child"]:
        return ["PEDS"] + (["RESUS"] if esi == 2 else []) + (["FAST_TRACK"] if esi >= 4 else [])
    if p["psych"]:
        return ["BEHAVIORAL", "ACUTE", "HALLWAY"]
    if esi == 2:
        return ["ACUTE", "RESUS"]
    if esi == 3:
        return ["ACUTE", "HALLWAY"]
    return ["FAST_TRACK", "ACUTE", "HALLWAY"]


def build_beds() -> list[dict[str, Any]]:
    beds = []
    for zone, label, groups in BED_LAYOUT:
        n = 0
        for count, caps in groups:
            for _ in range(count):
                n += 1
                bed_id = f"{BED_PREFIX[zone]}{n:02d}" if zone not in ("RESUS",) else f"R{n}"
                beds.append({"bed_id": bed_id, "zone": zone, "label": f"{label} {n}", "isolation_capable": list(caps),
                             "occ": None, "clean_until": None, "blocked": bed_id in BLOCKED_BEDS})
    return beds


def simulate(rng: random.Random, patients: list[dict[str, Any]], start: datetime, total: int, tz: ZoneInfo) -> list:
    beds = build_beds()
    load = {z: 0.0 for z in STAFFING}
    waiting: list[dict[str, Any]] = []
    in_bed: list[dict[str, Any]] = []
    boarding: list[dict[str, Any]] = []
    queue = sorted(patients, key=lambda p: p["arrival_m"])
    qi = 0

    def weight(p: dict[str, Any], zone: str) -> float:
        return 2.0 if p["esi"] == 1 and zone != "RESUS" else 1.0

    def release(p: dict[str, Any], at: float) -> None:
        bed = p["bed"]
        bed["occ"] = None
        bed["clean_until"] = at + rng.uniform(15, 40)
        load[bed["zone"]] -= weight(p, bed["zone"])

    for tick in range(total + 1):
        shift = shift_of((start + timedelta(minutes=tick)).astimezone(tz))
        for p in [p for p in in_bed if p["workup_end_m"] <= tick]:
            in_bed.remove(p)
            if p["admit"]:
                p["admit_m"] = p["workup_end_m"]
                p["board_end_m"] = p["admit_m"] + p["board_minutes"]
                boarding.append(p)
            else:
                p["exit_m"] = p["workup_end_m"]
                p["disposition"] = "LEFT_AMA" if rng.random() < 0.02 else "HOME"
                release(p, p["exit_m"])
        for p in [p for p in boarding if p["board_end_m"] <= tick]:
            boarding.remove(p)
            p["exit_m"] = p["board_end_m"]
            p["disposition"] = "TRANSFERRED" if rng.random() < 0.05 else "ADMITTED"
            release(p, p["exit_m"])
        while qi < len(queue) and queue[qi]["arrival_m"] <= tick:
            waiting.append(queue[qi])
            qi += 1
        for p in list(waiting):
            if p["triage_m"] > tick:
                continue
            wait = tick - p["arrival_m"]
            hazard = LWBS_HAZARD[p["esi"]] * (1 + wait / 90) / 1000
            if rng.random() < hazard:
                waiting.remove(p)
                p["exit_m"] = max(p["triage_m"], tick - rng.random())
                p["lwbs"] = True
        free = [b for b in beds if b["occ"] is None and not b["blocked"]
                and (b["clean_until"] is None or b["clean_until"] <= tick)]
        if not free:
            continue
        for p in sorted([p for p in waiting if p["triage_m"] <= tick], key=lambda p: (p["esi"], p["arrival_m"])):
            placed = False
            for zone in sim_zones(p):
                ratio, nurses = STAFFING[zone]
                w = weight(p, zone)
                if p["esi"] != 1 and load[zone] + w > ratio * nurses[shift]:
                    continue
                if zone == "HALLWAY" and (p["iso"] != "NONE" or p["esi"] < 3 or p["child"]):
                    continue
                cands = [b for b in free if b["zone"] == zone and b["occ"] is None
                         and (p["iso"] == "NONE" or p["iso"] in b["isolation_capable"])]
                if not cands:
                    continue
                bed = min(cands, key=lambda b: (len(b["isolation_capable"]), b["bed_id"]))
                bed["occ"] = p
                load[zone] += w
                p["bed"] = bed
                p["roomed_m"] = float(tick)
                los = {1: rng.uniform(120, 240), 2: rng.uniform(180, 360), 3: rng.uniform(150, 300),
                       4: rng.uniform(60, 140), 5: rng.uniform(30, 80)}[p["esi"]]
                los += 10 * resource_rows(p["res"], p["imaging"], p["procedure"]) * rng.uniform(0.5, 1.5)
                lag = {1: rng.uniform(0, 3), 2: rng.uniform(3, 15), 3: rng.uniform(5, 30)}.get(p["esi"],
                                                                                                rng.uniform(5, 35))
                p["provider_m"] = p["roomed_m"] + min(lag, los * 0.5)
                p["workup_end_m"] = p["roomed_m"] + los
                p["admit"] = rng.random() < p["sc"]["admit"]
                p["board_minutes"] = min(1500.0, max(30.0, rng.lognormvariate(math.log(p["sc"]["board_median"]), 0.7)))
                in_bed.append(p)
                placed = True
                break
            if placed:
                waiting.remove(p)
                free = [b for b in free if b["occ"] is None]
                if not free:
                    break
    return beds


def vitals_at(rng: random.Random, p: dict[str, Any], t: float, first: bool) -> dict[str, Any]:
    v = dict(p["v0"])
    if not first:
        norm = p["norm"]
        if p.get("roomed_m") is not None and t > p["roomed_m"] + 30:
            frac = min(0.5, (t - p["roomed_m"] - 30) / 240)
            for k in ("hr", "rr", "sbp", "spo2", "temp"):
                v[k] = v[k] - (v[k] - norm[k]) * frac
        pat = p["pattern"]
        if pat and t >= p["onset_m"]:
            s = min(1.0, 0.6 + (t - p["onset_m"]) / 120)
            if "rr_factor" in pat:
                v["rr"] *= 1 + (pat["rr_factor"] - 1) * s
                v["hr"] *= 1 + (pat["hr_factor"] - 1) * s
            else:
                v["rr"] += pat["rr"] * s
                v["hr"] += pat["hr"] * s
            v["sbp"] += pat["sbp"] * s
            v["temp"] += pat["temp"] * s
            if pat.get("o2"):
                v["o2"] = True
            v["spo2"] += pat["spo2"] * s * (0.6 if v["o2"] else 1.0)
            if pat.get("avpu"):
                v["avpu"] = pat["avpu"]
            elif pat.get("conf") and v["avpu"] == "A":
                v["conf"] = True
        v["hr"] += rng.uniform(-3, 3)
        v["rr"] += rng.randint(-1, 1)
        v["sbp"] += rng.uniform(-5, 5)
        v["spo2"] += rng.randint(-1, 1)
        v["temp"] += rng.uniform(-0.1, 0.1)
    return {"hr": int(round(min(240, max(25, v["hr"])))), "rr": int(round(min(70, max(3, v["rr"])))),
            "spo2": int(round(min(100, max(60, v["spo2"])))), "sbp": int(round(min(260, max(45, v["sbp"])))),
            "temp_c": round(min(42.5, max(32.0, v["temp"])), 1), "avpu": v["avpu"], "new_confusion": v["conf"],
            "on_supplemental_o2": v["o2"]}


def obs_times(rng: random.Random, p: dict[str, Any], end_m: float) -> list[float]:
    times = [p["triage_m"]]
    stop_wait = p["roomed_m"] if p.get("roomed_m") is not None else end_m
    t = p["triage_m"]
    while True:
        interval = rng.uniform(25, 40) if p["esi"] <= 2 else rng.uniform(60, 150)
        t += interval
        if t >= stop_wait:
            break
        if p["esi"] <= 2 or rng.random() < 0.65:
            times.append(t)
    if p.get("roomed_m") is not None:
        t = p["roomed_m"] + rng.uniform(5, 20)
        while t < end_m:
            times.append(t)
            t += {1: rng.uniform(15, 30), 2: rng.uniform(45, 90), 3: rng.uniform(90, 180)}.get(p["esi"],
                                                                                            rng.uniform(120, 240))
    if len(times) > 12:
        times = times[:1] + times[-11:]
    return times


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    tz = ZoneInfo(TIMEZONE)
    start = anchor - timedelta(hours=WINDOW_HOURS)
    total = WINDOW_HOURS * 60
    hour_starts = [start + timedelta(hours=h) for h in range(WINDOW_HOURS)]
    weights = [HOURLY_WEIGHTS[h.astimezone(tz).hour] for h in hour_starts]
    patients = []
    for i in range(count):
        sc = rng.choices(SCENARIOS, weights=[s["w"] for s in SCENARIOS], k=1)[0]
        p = make_patient(rng, sc, i, seed)
        h = rng.choices(range(WINDOW_HOURS), weights=weights, k=1)[0]
        arrival_m = h * 60 + rng.uniform(0, 59.9)
        p["arrival_m"] = min(arrival_m, total - rng.uniform(1, 6))
        p["triage_m"] = min(p["arrival_m"] + (rng.uniform(0.5, 2) if p["esi"] == 1 else rng.uniform(2, 12)), total)
        if p["det"]:
            p["onset_m"] = p["triage_m"] + rng.uniform(20, 360)
        patients.append(p)
    patients.sort(key=lambda p: p["arrival_m"])
    beds = simulate(rng, patients, start, total, tz)

    def at(m: float | None) -> str | None:
        return None if m is None else iso_utc(start + timedelta(minutes=m))

    visits = []
    for i, p in enumerate(patients):
        p["visit_id"] = f"EDV-{240001 + i}"
    for p in patients:
        sc = p["sc"]
        exit_m = p.get("exit_m")
        end_m = exit_m if exit_m is not None else float(total)
        if p.get("lwbs"):
            status = "LWBS"
        elif exit_m is not None:
            status = "DISCHARGED"
        elif p.get("admit_m") is not None:
            status = "BOARDING"
        elif p.get("roomed_m") is not None:
            status = "IN_BED"
        else:
            status = "WAITING"
        provider_m = p.get("provider_m")
        if provider_m is not None and provider_m > end_m:
            provider_m = None
        deteriorates = bool(p["det"] and p["onset_m"] < end_m)
        if not deteriorates:
            p["pattern"] = None
        times = obs_times(rng, p, end_m)
        vitals = []
        for k, t in enumerate(times):
            obs = vitals_at(rng, p, t, first=k == 0)
            vitals.append({"taken_at": at(t), **obs})
        flags = list(sc["flags"])
        visits.append({
            "visit_id": p["visit_id"],
            "patient_token": p["token"],
            "arrival_at": at(p["arrival_m"]),
            "arrival_mode": ("POLICE" if p["psych"] and rng.random() < 0.15 else
                             "TRANSFER" if p["esi"] <= 2 and rng.random() < 0.04 else
                             "EMS" if rng.random() < EMS_PROBABILITY[p["esi"]] else "WALK_IN"),
            "age_years": p["age_years"],
            "age_months": p["age_months"],
            "sex": p["sex"],
            "pregnant": p["preg"],
            "chief_complaint_category": sc["cat"],
            "chief_complaint": rng.choice(sc["text"]),
            "triage_at": at(p["triage_m"]),
            "triage_flags": flags,
            "pain_score": p["pain"],
            "expected_resources": {"labs": "labs" in p["res"], "ecg": "ecg" in p["res"], "imaging": p["imaging"],
                                   "iv_fluids": "iv_fluids" in p["res"], "iv_im_neb_meds": "iv_meds" in p["res"],
                                   "specialty_consult": "consult" in p["res"], "procedure": p["procedure"]},
            "isolation": p["iso"],
            "vitals": vitals,
            "status": status,
            "bed_id": p["bed"]["bed_id"] if p.get("bed") else None,
            "roomed_at": at(p.get("roomed_m")),
            "provider_seen_at": at(provider_m),
            "admit_decision_at": at(p.get("admit_m")),
            "departed_at": at(exit_m),
            "departure_disposition": p.get("disposition"),
            "synthetic_true_esi": p["esi"],
            "synthetic_deteriorates": deteriorates,
            "synthetic_deterioration_onset_at": at(p["onset_m"]) if deteriorates else None,
            "synthetic_scenario": sc["name"] + (f"+{p['noise']}" if p["noise"] else ""),
        })
    bed_rows = []
    for b in beds:
        if b["blocked"]:
            status = "BLOCKED"
        elif b["occ"] is not None:
            status = "OCCUPIED"
        elif b["clean_until"] is not None and b["clean_until"] > total:
            status = "CLEANING"
        else:
            status = "AVAILABLE"
        bed_rows.append({"bed_id": b["bed_id"], "zone": b["zone"], "label": b["label"],
                         "isolation_capable": b["isolation_capable"], "status": status,
                         "occupant_visit_id": b["occ"]["visit_id"] if b["occ"] is not None else None})
    staffing = [{"zone": z, "shift": s, "nurses": n[s], "max_patients_per_nurse": ratio}
                for z, (ratio, n) in STAFFING.items() for s in ("DAY", "EVENING", "NIGHT")]
    return {"facility": FACILITY,
            "shifts": [{"shift": s, "start_local": a, "end_local": b} for s, a, b in SHIFTS],
            "staffing": staffing,
            "providers": [{"shift": s, "providers": n} for s, n in PROVIDERS.items()],
            "beds": bed_rows,
            "visits": visits}


def validate(body: dict[str, Any]) -> None:
    beds = {b["bed_id"]: b for b in body["beds"]}
    if len(beds) != len(body["beds"]):
        raise AssertionError("duplicate bed id")
    visits = {v["visit_id"]: v for v in body["visits"]}
    if len(visits) != len(body["visits"]):
        raise AssertionError("duplicate visit id")
    for v in body["visits"]:
        if v["status"] in ("IN_BED", "BOARDING"):
            bed = beds.get(v["bed_id"])
            if bed is None or bed["occupant_visit_id"] != v["visit_id"]:
                raise AssertionError(f"{v['visit_id']}: bed occupancy mismatch")
        if not v["vitals"] or v["vitals"][0]["taken_at"] < v["arrival_at"]:
            raise AssertionError(f"{v['visit_id']}: vitals missing or before arrival")
        if v["status"] == "LWBS" and (v["roomed_at"] or v["provider_seen_at"]):
            raise AssertionError(f"{v['visit_id']}: LWBS patient was roomed or seen")
    for b in body["beds"]:
        if b["occupant_visit_id"] and visits[b["occupant_visit_id"]]["status"] not in ("IN_BED", "BOARDING"):
            raise AssertionError(f"{b['bed_id']}: occupant is not in a bed")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "ed_census", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["visits"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "window_hours": WINDOW_HOURS, "bed_count": len(body["beds"]),
                         "vital_sign_sets": sum(len(v["vitals"]) for v in body["visits"]),
                         "notes": "Fictional hospital and patients (pseudonymous tokens, no names). Staffing, "
                                  "arrival profile and flow parameters are illustrative."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    status: dict[str, int] = {}
    esi: dict[int, int] = {}
    for v in payload["visits"]:
        status[v["status"]] = status.get(v["status"], 0) + 1
        esi[v["synthetic_true_esi"]] = esi.get(v["synthetic_true_esi"], 0) + 1
    beds: dict[str, int] = {}
    for b in payload["beds"]:
        beds[b["status"]] = beds.get(b["status"], 0) + 1
    det = sum(1 for v in payload["visits"] if v["synthetic_deteriorates"])
    return [f"status: {dict(sorted(status.items()))}", f"true ESI: {dict(sorted(esi.items()))}",
            f"beds: {dict(sorted(beds.items()))}", f"deteriorating visits: {det}",
            f"vital-sign sets: {payload['metadata']['vital_sign_sets']}"]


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
