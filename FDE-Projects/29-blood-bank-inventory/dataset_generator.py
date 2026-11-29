#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``blood_bank_inventory.json`` for the Hospital Blood Bank Inventory &
Crossmatch service.

Sections
--------
* ``hospital``: the transfusion service that owns the inventory -- ISBT 128
  facility identification number, 28 days of issue history (by ABO/RhD group,
  by component class and by service line), par and critical levels per group,
  massive-transfusion-protocol pack definitions, the maximum surgical blood
  order schedule (MSBOS), the supplying blood centre with its routine, urgent
  and STAT lead times, the reference antigen frequency table and the component
  dating periods.
* ``patients``: 96 synthetic recipients with ABO/RhD plus the number of
  concordant ABO determinations on file, antibody screen result, identified
  current and historic alloantibodies (with 37 C reactivity), transfusion
  reaction history, diagnosis, immune status, CMV serology, IgA deficiency,
  pregnancy and childbearing potential, age in years and -- for neonates --
  age in days and birth weight, red cell phenotype where it has been typed,
  autologous and directed donations on hold, standing special requirements and
  the clinical order on file.
* ``units``: the 500 records. One blood component unit each: ISBT 128 donation
  identification number and product code, component, ABO/RhD (with the
  receipt-confirmation flag that electronic crossmatch depends on), the
  extended antigen phenotype (C, c, E, e, K, Fya, Fyb, Jka, Jkb, S, s),
  CMV-negative / irradiated / leucocyte-reduced / washed / pathogen-reduced /
  plasma-reduced / low-titre-anti-A,B attributes, haemoglobin S screening for
  neonatal use, anticoagulant, collection, irradiation, thaw and wash
  timestamps with the labelled expiry, storage location and temperature with
  any excursion records, allocation state, autologous/directed holds and cost.

Seeded scenarios. ``units.synthetic_scenario``: CLEAN, EXPIRING_SOON,
SHORTAGE, OVER_ORDER. ``patients.synthetic_scenario``: CLEAN,
ANTIBODY_MISMATCH, PHENOTYPE_REQUIRED, IRRADIATION_REQUIRED, CMV_REQUIRED,
INCOMPATIBLE_ABO. Together they are the ground truth for the shortage,
outdate and crossmatch tests.

Deterministic for a given seed and anchor. Standard library only. Every
donor, patient, facility and product identifier is fictional.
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

DATASET_FILENAME = "blood_bank_inventory.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 29_2026
SCHEMA_VERSION = "1.0.0"
DEMAND_HISTORY_DAYS = 28

# --------------------------------------------------------------------------- #
# Reference tables                                                            #
# --------------------------------------------------------------------------- #
# Dating periods: FDA 21 CFR 610.53 and the AABB Standards for Blood Banks and
# Transfusion Services / AABB Circular of Information for the Use of Human
# Blood and Blood Components. ISBT 128 product codes are illustrative.
COMPONENTS = {
    "RED_CELLS_AS": {
        "component_class": "RED_CELLS", "isbt_product_code": "E0336V00",
        "description": "Red Blood Cells, Leukocytes Reduced, AS-3 additive solution",
        "shelf_days": 42, "anticoagulant": "CPD/AS-3", "storage_c": (1.0, 6.0),
        "volume_ml": (280, 360), "base_cost": 234.0,
    },
    "RED_CELLS_CPDA1": {
        "component_class": "RED_CELLS", "isbt_product_code": "E0019V00",
        "description": "Red Blood Cells, CPDA-1",
        "shelf_days": 35, "anticoagulant": "CPDA-1", "storage_c": (1.0, 6.0),
        "volume_ml": (250, 310), "base_cost": 219.0,
    },
    "APHERESIS_PLATELETS": {
        "component_class": "PLATELETS", "isbt_product_code": "E3722V00",
        "description": "Apheresis Platelets, Leukocytes Reduced",
        "shelf_days": 5, "anticoagulant": "ACD-A", "storage_c": (20.0, 24.0),
        "volume_ml": (180, 320), "base_cost": 551.0,
    },
    "PLASMA_FFP": {
        "component_class": "PLASMA", "isbt_product_code": "E0701V00",
        "description": "Fresh Frozen Plasma",
        "shelf_days": 365, "anticoagulant": "CPD", "storage_c": (-30.0, -18.0),
        "volume_ml": (200, 280), "base_cost": 64.0,
    },
    "CRYOPRECIPITATE": {
        "component_class": "CRYOPRECIPITATE", "isbt_product_code": "E2998V00",
        "description": "Cryoprecipitated AHF, Pooled (5 donors)",
        "shelf_days": 365, "anticoagulant": "CPD", "storage_c": (-30.0, -18.0),
        "volume_ml": (80, 140), "base_cost": 79.0,
    },
}
RED_CELL_COMPONENTS = ["RED_CELLS_AS", "RED_CELLS_AS", "RED_CELLS_AS", "RED_CELLS_AS", "RED_CELLS_CPDA1"]

ANTIGENS = ["C", "c", "E", "e", "K", "Fya", "Fyb", "Jka", "Jkb", "S", "s"]
# Approximate antigen prevalence in an unselected donor population.
ANTIGEN_FREQUENCY = {"C": 0.68, "c": 0.80, "E": 0.29, "e": 0.98, "K": 0.09, "Fya": 0.66,
                     "Fyb": 0.83, "Jka": 0.77, "Jkb": 0.74, "S": 0.55, "s": 0.89}
ANTITHETICAL_PAIRS = [("C", "c"), ("E", "e"), ("Jka", "Jkb"), ("S", "s")]

# ABO/RhD composition of the standing inventory, per component class.
RBC_GROUP_PLAN = [("O", "POS", 116), ("O", "NEG", 40), ("A", "POS", 117), ("A", "NEG", 18),
                  ("B", "POS", 26), ("B", "NEG", 4), ("AB", "POS", 12), ("AB", "NEG", 3)]
PLT_GROUP_PLAN = [("O", "POS", 10), ("O", "NEG", 3), ("A", "POS", 13), ("A", "NEG", 3),
                  ("B", "POS", 6), ("B", "NEG", 1), ("AB", "POS", 4), ("AB", "NEG", 2)]
PLASMA_GROUP_PLAN = [("O", "POS", 22), ("O", "NEG", 7), ("A", "POS", 24), ("A", "NEG", 5),
                     ("B", "POS", 13), ("B", "NEG", 3), ("AB", "POS", 9), ("AB", "NEG", 3)]
CRYO_GROUP_PLAN = [("O", "POS", 10), ("O", "NEG", 2), ("A", "POS", 12), ("A", "NEG", 2),
                   ("B", "POS", 6), ("B", "NEG", 1), ("AB", "POS", 2), ("AB", "NEG", 1)]
CLASS_PLANS = [("RED_CELLS", RBC_GROUP_PLAN, RED_CELL_COMPONENTS),
               ("PLATELETS", PLT_GROUP_PLAN, ["APHERESIS_PLATELETS"]),
               ("PLASMA", PLASMA_GROUP_PLAN, ["PLASMA_FFP"]),
               ("CRYOPRECIPITATE", CRYO_GROUP_PLAN, ["CRYOPRECIPITATE"])]

# Groups whose level is deliberately seeded below / above par.
SEEDED_SHORTAGE_GROUPS = [("RED_CELLS", "B", "NEG"), ("RED_CELLS", "AB", "NEG")]
SEEDED_SURPLUS_GROUPS = [("RED_CELLS", "A", "POS")]
# Dedicated shelves, carved out of the red cell plan above (abo, rh_d, units).
NEONATAL_SHELF_PLAN = [("O", "POS", 12), ("O", "NEG", 8)]
SICKLE_PROGRAMME_PLAN = [("O", "POS", 8), ("O", "NEG", 7), ("A", "POS", 6), ("A", "NEG", 2), ("B", "POS", 2)]

# Mean daily red cell issues by unit group (drives par levels and days of supply).
RBC_DAILY_DEMAND = {"O_POS": 12.0, "O_NEG": 4.5, "A_POS": 8.0, "A_NEG": 2.0,
                    "B_POS": 3.0, "B_NEG": 1.2, "AB_POS": 1.3, "AB_NEG": 0.7}
CLASS_DAILY_DEMAND = {"PLATELETS": 6.0, "PLASMA": 9.0, "CRYOPRECIPITATE": 4.0}
PAR_COVER_DAYS = 5.0
# Platelets outdate in 5 to 7 days, so a 5-day par would guarantee wastage.
PAR_COVER_DAYS_BY_CLASS = {"PLATELETS": 3.0}
CRITICAL_COVER_DAYS = 2.0
SERVICE_LINES = ["SURGERY", "TRAUMA", "ONCOLOGY_HAEMATOLOGY", "OBSTETRICS", "MEDICINE",
                 "NEONATAL_ICU", "TRANSPLANT", "EMERGENCY_DEPARTMENT"]
SERVICE_LINE_SHARE = [0.26, 0.11, 0.21, 0.07, 0.19, 0.03, 0.06, 0.07]
WEEKDAY_FACTOR = [1.10, 1.08, 1.06, 1.05, 1.02, 0.80, 0.74]  # Mon..Sun

# Maximum Surgical Blood Order Schedule: units of red cells to crossmatch ahead
# of the procedure. Zero means type-and-screen only (no units held).
MSBOS = [
    ("CORONARY_ARTERY_BYPASS_GRAFT", 2, False), ("CARDIAC_VALVE_REPLACEMENT", 2, False),
    ("TOTAL_HIP_ARTHROPLASTY", 2, False), ("TOTAL_KNEE_ARTHROPLASTY", 0, True),
    ("CAESAREAN_SECTION", 0, True), ("HYSTERECTOMY_ABDOMINAL", 0, True),
    ("LIVER_TRANSPLANT", 10, False), ("KIDNEY_TRANSPLANT", 2, False),
    ("CRANIOTOMY_TUMOUR", 2, False), ("AORTIC_ANEURYSM_REPAIR_OPEN", 4, False),
    ("RUPTURED_AORTIC_ANEURYSM", 6, False), ("WHIPPLE_PANCREATICODUODENECTOMY", 4, False),
    ("RADICAL_PROSTATECTOMY", 0, True), ("SPINAL_FUSION_MULTILEVEL", 4, False),
    ("COLECTOMY", 0, True), ("MASTECTOMY", 0, True), ("THORACOTOMY_LOBECTOMY", 2, False),
    ("BURN_EXCISION_GRAFT", 4, False),
]
MTP_PACKS = [
    ("MTP-PACK-1", 1, "ADULT_TRAUMA", 6, 6, 1, 0),
    ("MTP-PACK-2", 2, "ADULT_TRAUMA", 6, 6, 1, 2),
    ("MTP-PACK-OB", 1, "OBSTETRIC_HAEMORRHAGE", 4, 4, 1, 2),
]
BLOOD_CENTRES = [("W9601", "Arbor Vale Regional Blood Center"), ("W9602", "Cedar Point Community Blood Services"),
                 ("W9603", "Lakeshore Donor Collective")]
HOSPITAL_FACILITY_CODE = "W9610"

DIAGNOSES = [
    ("ELECTIVE_SURGERY", 0.20), ("CHRONIC_ANAEMIA", 0.12), ("GASTROINTESTINAL_HAEMORRHAGE", 0.10),
    ("TRAUMA_MULTIPLE_INJURY", 0.08), ("ACUTE_LEUKAEMIA_INDUCTION", 0.08), ("MYELODYSPLASTIC_SYNDROME", 0.07),
    ("SOLID_TUMOUR_CHEMOTHERAPY", 0.08), ("OBSTETRIC_HAEMORRHAGE", 0.06), ("CARDIAC_SURGERY", 0.08),
    ("END_STAGE_RENAL_DISEASE", 0.05), ("SICKLE_CELL_DISEASE", 0.04), ("THALASSAEMIA_MAJOR", 0.02),
    ("HSCT_RECIPIENT", 0.02),
]
IRRADIATION_DIAGNOSES = ["HSCT_RECIPIENT", "HODGKIN_LYMPHOMA", "CONGENITAL_IMMUNODEFICIENCY",
                         "ACUTE_LEUKAEMIA_INDUCTION"]
SIGNIFICANT_ANTIBODIES = ["anti-K", "anti-E", "anti-c", "anti-C", "anti-e", "anti-Fya", "anti-Fyb",
                          "anti-Jka", "anti-Jkb", "anti-S", "anti-s"]
BENIGN_ANTIBODIES = ["anti-M", "anti-N", "anti-P1", "anti-Lea", "anti-Leb"]
REACTION_TYPES = ["FEBRILE_NON_HAEMOLYTIC", "ALLERGIC_URTICARIAL", "ANAPHYLACTIC", "TACO",
                  "DELAYED_SEROLOGIC", "TRALI"]
GIVEN_NAMES = ["Alder", "Briony", "Caspian", "Delia", "Ennis", "Fenna", "Gorman", "Hallie", "Ivor",
               "Jessa", "Kerrin", "Lorne", "Marek", "Nessa", "Orin", "Perrin", "Quillon", "Rhona",
               "Sabel", "Torin", "Ulla", "Vesper", "Wrenna", "Yarrow"]
FAMILY_NAMES = ["Ashcombe", "Bellhaven", "Corriveau", "Dunmore", "Eastleigh", "Farrowgate",
                "Glenmarsh", "Harrowby", "Ingleford", "Jarrowdale", "Kestrelmoor", "Lindvale",
                "Marchbank", "Northwold", "Oakridder", "Pellingbroke", "Quarrymead", "Ravensholm",
                "Stonebarrow", "Thornleigh", "Underwold", "Veldergrove", "Westmarch", "Yewlings"]
STORAGE_SITES = [
    ("MAIN_LAB", "REF-01", "Blood bank refrigerator 1"), ("MAIN_LAB", "REF-02", "Blood bank refrigerator 2"),
    ("MAIN_LAB", "PLT-AGITATOR-01", "Platelet incubator/agitator 1"),
    ("MAIN_LAB", "FRZ-01", "Plasma freezer 1"), ("MAIN_LAB", "FRZ-02", "Plasma freezer 2"),
    ("OR_SUITE", "REF-OR-01", "Operating-suite satellite refrigerator"),
    ("EMERGENCY_DEPT", "REF-ED-01", "Emergency department remote refrigerator"),
    ("NICU", "REF-NICU-01", "Neonatal intensive care satellite refrigerator"),
]


# --------------------------------------------------------------------------- #
# Expiry arithmetic (mirrored by app.py; validate() checks they agree)        #
# --------------------------------------------------------------------------- #
def effective_expiry(collection: datetime, component: str, pathogen_reduced: bool,
                     irradiated_at: datetime | None, thawed_at: datetime | None,
                     washed_at: datetime | None, relabeled_thawed_plasma: bool) -> datetime:
    """Earliest of every dating rule that applies to the unit (FDA 21 CFR 610.53, AABB)."""
    spec = COMPONENTS[component]
    cls = spec["component_class"]
    if cls == "PLATELETS":
        # Apheresis platelets: 5 days, extended to 7 with an FDA-cleared
        # bacterial-risk-control strategy (pathogen reduction or secondary culture).
        base = collection + timedelta(days=7 if pathogen_reduced else 5)
    else:
        base = collection + timedelta(days=spec["shelf_days"])
    limits = [base]
    if irradiated_at is not None and cls == "RED_CELLS":
        # Irradiated red cells: 28 days from irradiation or the original expiry, whichever is sooner.
        limits.append(irradiated_at + timedelta(days=28))
    if thawed_at is not None:
        if cls == "PLASMA":
            # FFP thawed and held at 1-6 C: 24 hours, or 5 days once relabelled Thawed Plasma.
            limits.append(thawed_at + (timedelta(days=5) if relabeled_thawed_plasma else timedelta(hours=24)))
        elif cls == "CRYOPRECIPITATE":
            limits.append(thawed_at + timedelta(hours=6))
    if washed_at is not None:
        # Washing is an open system: 24 hours at 1-6 C.
        limits.append(washed_at + timedelta(hours=24))
    return min(limits)


def draw_phenotype(rng: random.Random) -> dict[str, bool]:
    """Extended antigen phenotype, keeping antithetical pairs biologically plausible."""
    phenotype = {antigen: rng.random() < ANTIGEN_FREQUENCY[antigen] for antigen in ANTIGENS}
    for first, second in ANTITHETICAL_PAIRS:
        if not phenotype[first] and not phenotype[second]:
            phenotype[rng.choice([first, second])] = True
    if not phenotype["Fya"] and not phenotype["Fyb"] and rng.random() > 0.02:
        phenotype[rng.choice(["Fya", "Fyb"])] = True
    return phenotype


def scale_counts(weights: list[int], target: int) -> list[int]:
    """Largest-remainder apportionment of ``target`` across ``weights``."""
    total = sum(weights)
    exact = [w * target / total for w in weights]
    out = [int(value) for value in exact]
    order = sorted(range(len(exact)), key=lambda i: (-(exact[i] - out[i]), i))
    for k in range(target - sum(out)):
        out[order[k % len(order)]] += 1
    return out


def weighted_pick(rng: random.Random, pairs: list) -> Any:
    return rng.choices([p[0] for p in pairs], weights=[p[1] for p in pairs], k=1)[0]


# --------------------------------------------------------------------------- #
# Patients                                                                    #
# --------------------------------------------------------------------------- #
PATIENT_SCENARIO_PLAN = [("CLEAN", 40), ("ANTIBODY_MISMATCH", 14), ("PHENOTYPE_REQUIRED", 10),
                         ("IRRADIATION_REQUIRED", 12), ("CMV_REQUIRED", 8), ("INCOMPATIBLE_ABO", 12)]
PATIENT_GROUPS = [("O", "POS", 0.33), ("A", "POS", 0.31), ("B", "POS", 0.10), ("AB", "POS", 0.04),
                  ("O", "NEG", 0.08), ("A", "NEG", 0.07), ("B", "NEG", 0.04), ("AB", "NEG", 0.03)]


def build_patients(rng: random.Random, anchor: datetime, count: int) -> list[dict[str, Any]]:
    labels: list[str] = []
    plan_counts = scale_counts([p[1] for p in PATIENT_SCENARIO_PLAN], count)
    for (label, _), number in zip(PATIENT_SCENARIO_PLAN, plan_counts):
        labels.extend([label] * number)
    rng.shuffle(labels)
    patients: list[dict[str, Any]] = []
    for index, scenario in enumerate(labels):
        pid = f"PT-{index + 1:04d}"
        abo, rh, _ = rng.choices(PATIENT_GROUPS, weights=[g[2] for g in PATIENT_GROUPS], k=1)[0]
        diagnosis = weighted_pick(rng, DIAGNOSES)
        age_years = rng.choice([rng.randint(18, 45), rng.randint(46, 70), rng.randint(60, 89), rng.randint(2, 17)])
        age_days = None
        birth_weight_grams = None
        sex = rng.choice(["F", "M"])
        screen = "NEGATIVE"
        alloantibodies: list[dict[str, Any]] = []
        reactions: list[dict[str, Any]] = []
        phenotype: dict[str, bool] | None = None
        cmv_status = rng.choices(["SEROPOSITIVE", "SERONEGATIVE", "UNKNOWN"], weights=[55, 30, 15], k=1)[0]
        immunocompromised = diagnosis in IRRADIATION_DIAGNOSES
        purine_analogue = False
        iga_deficient = False
        hla_matched_platelets = False
        on_file: list[str] = []
        determinations = rng.choices([2, 1], weights=[82, 18], k=1)[0]
        concordant = True
        component_class = "RED_CELLS"
        units_wanted = rng.choice([1, 2, 2, 2, 3, 4])
        procedure = None
        indication = "SURGERY"

        if scenario == "ANTIBODY_MISMATCH":
            screen = "POSITIVE"
            picks = rng.sample(SIGNIFICANT_ANTIBODIES[:8], rng.choice([1, 1, 2]))
            for specificity in picks:
                alloantibodies.append({
                    "specificity": specificity,
                    "identified_date": (anchor.date() - timedelta(days=rng.randint(20, 1400))).isoformat(),
                    "reactive_at_37c": True, "current_titre": f"1:{rng.choice([4, 8, 16, 32, 64])}",
                    "status": rng.choices(["CURRENT", "HISTORIC"], weights=[75, 25], k=1)[0],
                })
            if all(entry["status"] == "HISTORIC" for entry in alloantibodies):
                screen = "NEGATIVE"
            indication = rng.choice(["ANAEMIA", "SURGERY"])
            units_wanted = rng.choice([1, 2, 2])
        elif scenario == "PHENOTYPE_REQUIRED":
            diagnosis = rng.choice(["SICKLE_CELL_DISEASE", "SICKLE_CELL_DISEASE", "THALASSAEMIA_MAJOR"])
            phenotype = draw_phenotype(rng)
            phenotype["K"] = False
            if rng.random() < 0.6:
                phenotype["C"] = False
            if rng.random() < 0.7:
                phenotype["E"] = False
            indication = "ANAEMIA"
            units_wanted = rng.choice([1, 2])
            age_years = rng.randint(6, 44)
        elif scenario == "IRRADIATION_REQUIRED":
            flavour = rng.choice(["HSCT", "NEONATE", "PURINE", "CONGENITAL"])
            if flavour == "HSCT":
                diagnosis = "HSCT_RECIPIENT"
                immunocompromised = True
            elif flavour == "PURINE":
                diagnosis = "MYELODYSPLASTIC_SYNDROME"
                purine_analogue = True
            elif flavour == "CONGENITAL":
                diagnosis = "CONGENITAL_IMMUNODEFICIENCY"
                immunocompromised = True
                age_years = rng.randint(1, 9)
            else:
                diagnosis = "NEONATAL_ANAEMIA"
                age_days = rng.randint(1, 95)
                age_years = 0
                # Either an exchange transfusion or a very-low-birth-weight top-up, both of
                # which require irradiated cellular components (AABB Standards 5.19.4.1).
                indication = rng.choice(["NEONATAL_EXCHANGE", "NEONATAL_TOP_UP"])
                birth_weight_grams = rng.choice([780, 940, 1150]) if indication == "NEONATAL_TOP_UP" \
                    else rng.choice([1480, 2250, 3100])
                units_wanted = 1
                cmv_status = "SERONEGATIVE"
            component_class = rng.choices(["RED_CELLS", "PLATELETS"], weights=[75, 25], k=1)[0]
            if age_days is not None:
                component_class = "RED_CELLS"
            units_wanted = 1 if component_class == "PLATELETS" else units_wanted
        elif scenario == "CMV_REQUIRED":
            cmv_status = "SERONEGATIVE"
            flavour = rng.choice(["PREGNANT", "HSCT", "NEONATE"])
            if flavour == "PREGNANT":
                sex = "F"
                age_years = rng.randint(19, 40)
                diagnosis = "OBSTETRIC_HAEMORRHAGE"
                indication = "OBSTETRIC_HAEMORRHAGE"
            elif flavour == "HSCT":
                diagnosis = "HSCT_RECIPIENT"
                immunocompromised = True
            else:
                diagnosis = "NEONATAL_ANAEMIA"
                age_days = rng.randint(2, 110)
                age_years = 0
                birth_weight_grams = rng.choice([1050, 1320, 2400])
                indication = "NEONATAL_TOP_UP"
                units_wanted = 1
            component_class = "RED_CELLS"
        elif scenario == "INCOMPATIBLE_ABO":
            if rng.random() < 0.5:
                abo, rh = "O", rng.choice(["POS", "NEG"])
                component_class = "RED_CELLS"
                units_wanted = rng.choice([2, 3, 4])
            else:
                abo = rng.choice(["AB", "A", "B"])
                rh = rng.choice(["POS", "NEG"])
                component_class = rng.choice(["PLASMA", "PLATELETS", "CRYOPRECIPITATE"])
                units_wanted = rng.choice([1, 2])
            indication = rng.choice(["SURGERY", "TRAUMA", "ONCOLOGY"])
        else:  # CLEAN
            screen = "NEGATIVE"
            immunocompromised = False
            determinations = 2
            component_class = rng.choices(["RED_CELLS", "PLASMA", "PLATELETS", "CRYOPRECIPITATE"],
                                          weights=[62, 18, 14, 6], k=1)[0]
            if diagnosis in IRRADIATION_DIAGNOSES:
                diagnosis = "ELECTIVE_SURGERY"
            if diagnosis in ("SICKLE_CELL_DISEASE", "THALASSAEMIA_MAJOR"):
                diagnosis = "CHRONIC_ANAEMIA"
            if cmv_status == "SERONEGATIVE":
                cmv_status = "SEROPOSITIVE"

        if scenario != "IRRADIATION_REQUIRED":
            # The scenario branches may have rewritten the diagnosis; keep the immune flag with it.
            immunocompromised = diagnosis in IRRADIATION_DIAGNOSES

        # Background noise that every scenario may carry.
        if scenario != "ANTIBODY_MISMATCH" and rng.random() < 0.10:
            screen = "POSITIVE"
            alloantibodies.append({
                "specificity": rng.choice(BENIGN_ANTIBODIES),
                "identified_date": (anchor.date() - timedelta(days=rng.randint(5, 900))).isoformat(),
                "reactive_at_37c": False, "current_titre": "1:2", "status": "CURRENT",
            })
        if rng.random() < 0.22:
            for _ in range(rng.choice([1, 1, 2])):
                reactions.append({
                    "reaction_date": (anchor.date() - timedelta(days=rng.randint(10, 1800))).isoformat(),
                    "reaction_type": rng.choices(REACTION_TYPES, weights=[44, 26, 4, 14, 8, 4], k=1)[0],
                    "severity": rng.choices(["MILD", "MODERATE", "SEVERE"], weights=[55, 32, 13], k=1)[0],
                })
        if scenario == "CLEAN":
            reactions = [r for r in reactions if r["reaction_type"] not in ("ANAPHYLACTIC",)]
            reactions = reactions[:1]
        if rng.random() < 0.02 and scenario != "CLEAN":
            iga_deficient = True
            component_class = "RED_CELLS"
        if component_class == "PLATELETS" and rng.random() < 0.12:
            hla_matched_platelets = True
        if rng.random() < 0.12:
            on_file.append("LEUCOCYTE_REDUCED")
        if scenario != "CLEAN" and rng.random() < 0.04:
            concordant = False
            determinations = 2
        if phenotype is None and rng.random() < 0.18:
            phenotype = draw_phenotype(rng)

        childbearing = sex == "F" and age_years is not None and 12 <= age_years <= 50
        pregnant = childbearing and (scenario == "CMV_REQUIRED" and diagnosis == "OBSTETRIC_HAEMORRHAGE"
                                     or rng.random() < 0.08)
        recent_exposure = pregnant or rng.random() < 0.45
        sample_age_hours = rng.choice([2, 6, 14, 26, 40, 60, 82, 110])
        if scenario == "CLEAN":
            sample_age_hours = rng.choice([2, 6, 14, 26, 40, 60])
        if not any(r["reaction_type"] == "ANAPHYLACTIC" for r in reactions) and iga_deficient:
            reactions.append({
                "reaction_date": (anchor.date() - timedelta(days=rng.randint(30, 700))).isoformat(),
                "reaction_type": "ANAPHYLACTIC", "severity": "SEVERE",
            })
        if age_days is not None:
            procedure = None
            if component_class == "RED_CELLS" and indication not in ("NEONATAL_EXCHANGE", "NEONATAL_TOP_UP"):
                indication = "NEONATAL_TOP_UP"
        elif component_class == "RED_CELLS" and rng.random() < 0.34:
            procedure = rng.choice([m[0] for m in MSBOS if m[1] >= 2])
            indication = "SURGERY"

        patients.append({
            "patient_id": pid,
            "mrn": f"MRN-{rng.randint(1000000, 9999999)}",
            "name": f"{rng.choice(GIVEN_NAMES)} {rng.choice(FAMILY_NAMES)}",
            "sex": sex,
            "age_years": age_years,
            "age_days": age_days,
            "birth_weight_grams": birth_weight_grams,
            "weight_kg": round(rng.uniform(2.1, 4.2), 1) if age_days is not None else round(rng.uniform(42, 118), 1),
            "abo": abo,
            "rh_d": rh,
            "abo_determinations": determinations,
            "abo_determinations_concordant": concordant,
            "historic_record_on_file": rng.random() < 0.72,
            "antibody_screen": screen,
            "alloantibodies": alloantibodies,
            "transfusion_reactions": reactions,
            "diagnosis": diagnosis,
            "immunocompromised": immunocompromised,
            "purine_analogue_therapy": purine_analogue,
            "iga_deficient_with_anti_iga": iga_deficient,
            "hla_matched_platelets_required": hla_matched_platelets,
            "cmv_status": cmv_status,
            "pregnant": pregnant,
            "childbearing_potential": childbearing,
            "phenotype": phenotype,
            "special_requirements_on_file": on_file,
            "sample_collected_utc": iso_utc(anchor - timedelta(hours=sample_age_hours)),
            "transfused_or_pregnant_last_3_months": recent_exposure,
            "clinical_order": {"indication": indication, "component_class": component_class,
                               "units": units_wanted, "procedure": procedure},
            "synthetic_scenario": scenario,
        })
    return patients


# --------------------------------------------------------------------------- #
# Units                                                                       #
# --------------------------------------------------------------------------- #
def build_units(rng: random.Random, anchor: datetime, count: int,
                patients: list[dict[str, Any]]) -> list[dict[str, Any]]:
    class_totals = scale_counts([sum(g[2] for g in plan) for _, plan, _ in CLASS_PLANS], count)
    slots: list = []
    for (cls, plan, component_choices), class_total in zip(CLASS_PLANS, class_totals):
        group_counts = scale_counts([g[2] for g in plan], class_total)
        for (abo, rh, _), number in zip(plan, group_counts):
            for _ in range(number):
                slots.append((cls, abo, rh, component_choices))
    rng.shuffle(slots)
    # Pre-bias a slice of the inventory to sit inside the 72-hour outdate window, but never a
    # seeded-shortage group: those must stay short rather than short *and* about to expire.
    eligible = [i for i, s in enumerate(slots) if (s[0], s[1], s[2]) not in SEEDED_SHORTAGE_GROUPS]
    near_expiry_flags = [False] * len(slots)
    for i in rng.sample(eligible, min(len(eligible), max(1, int(round(len(slots) * 0.065))))):
        near_expiry_flags[i] = True

    # Two dedicated segments every transfusion service really keeps:
    #  * a neonatal shelf -- fresh, group O, irradiated, CMV-seronegative, leucocyte-reduced,
    #    haemoglobin S negative units for the NICU;
    #  * a sickle/thalassaemia programme shelf -- C-, E-, K-negative, haemoglobin S negative
    #    units for prophylactically phenotype-matched chronic transfusion.
    def take_slots(wanted: list, exclude: set) -> set:
        chosen: set = set()
        for want_abo, want_rh, number in wanted:
            pool = [i for i, slot in enumerate(slots)
                    if slot[0] == "RED_CELLS" and slot[1] == want_abo and slot[2] == want_rh
                    and i not in exclude and i not in chosen and not near_expiry_flags[i]]
            for i in rng.sample(pool, min(len(pool), number)):
                chosen.add(i)
        return chosen

    neonatal_slots = take_slots(NEONATAL_SHELF_PLAN, set())
    sickle_slots = take_slots(SICKLE_PROGRAMME_PLAN, neonatal_slots)

    autologous_pool = [p for p in patients if p["clinical_order"]["component_class"] == "RED_CELLS"]
    units: list[dict[str, Any]] = []
    serial = rng.randint(100000, 400000)
    for index, ((cls, abo, rh, component_choices), near_expiry) in enumerate(zip(slots, near_expiry_flags)):
        neonatal_shelf = index in neonatal_slots
        sickle_shelf = index in sickle_slots
        component = rng.choice(component_choices)
        spec = COMPONENTS[component]
        centre_code, centre_name = rng.choice(BLOOD_CENTRES)
        serial += rng.randint(1, 37)
        pathogen_reduced = cls == "PLATELETS" and rng.random() < 0.55
        shelf_days = (7 if pathogen_reduced else 5) if cls == "PLATELETS" else spec["shelf_days"]
        if near_expiry:
            if cls in ("PLASMA", "CRYOPRECIPITATE"):
                hours_old = rng.uniform(24 * (shelf_days - 2.6), 24 * (shelf_days - 0.15))
            else:
                hours_old = 24 * shelf_days - rng.uniform(4.0, 70.0)
        elif cls in ("PLASMA", "CRYOPRECIPITATE"):
            hours_old = rng.uniform(24 * 14, 24 * 320)
        elif neonatal_shelf:
            hours_old = rng.uniform(6.0, 24 * 4.0)  # neonatal units are kept fresh
        elif sickle_shelf:
            hours_old = rng.uniform(12.0, 24 * 20.0)
        else:
            # Issue age skews young: the shelf is rotated first-expiring-first-out.
            hours_old = rng.triangular(0.0, 24 * (shelf_days + 1.0), 24 * shelf_days * 0.30)
        collection = (anchor - timedelta(hours=hours_old)).replace(microsecond=0)

        leucocyte_reduced = cls != "CRYOPRECIPITATE" and rng.random() < (0.94 if cls != "PLASMA" else 0.08)
        cmv_negative = rng.random() < 0.35
        if neonatal_shelf:
            leucocyte_reduced, cmv_negative = True, True
        elif sickle_shelf:
            leucocyte_reduced = True
            cmv_negative = rng.random() < 0.5
        irradiated_at = None
        if neonatal_shelf:
            irradiated_at = (anchor - timedelta(hours=rng.uniform(1.0, min(20.0, hours_old)))).replace(microsecond=0)
        elif cls in ("RED_CELLS", "PLATELETS") and not near_expiry and rng.random() < 0.30:
            irradiated_at = (collection + timedelta(hours=rng.uniform(2, max(3.0, hours_old)))).replace(microsecond=0)
            if irradiated_at > anchor:
                irradiated_at = anchor - timedelta(hours=rng.uniform(1, 12))
        thawed_at = None
        relabeled = False
        if cls == "PLASMA" and not near_expiry and rng.random() < 0.22:
            thawed_at = (anchor - timedelta(hours=rng.uniform(1, 100))).replace(microsecond=0)
            relabeled = rng.random() < 0.8
        if cls == "CRYOPRECIPITATE" and rng.random() < 0.08:
            thawed_at = (anchor - timedelta(hours=rng.uniform(0.2, 5.0))).replace(microsecond=0)
        washed_at = None
        if cls == "RED_CELLS" and not neonatal_shelf and not sickle_shelf and rng.random() < 0.03:
            washed_at = (anchor - timedelta(hours=rng.uniform(0.5, 26.0))).replace(microsecond=0)
        expiry = effective_expiry(collection, component, pathogen_reduced, irradiated_at, thawed_at,
                                  washed_at, relabeled)

        if neonatal_shelf or sickle_shelf:
            hb_s = "NEGATIVE"
        elif cls == "RED_CELLS":
            hb_s = rng.choices(["NEGATIVE", "POSITIVE", "NOT_SCREENED"], weights=[30, 3, 67], k=1)[0]
        else:
            hb_s = "NOT_SCREENED"
        phenotype = draw_phenotype(rng)
        if sickle_shelf:
            # The Ro / R0 haplotype donors a sickle programme recruits: C-, E-, K-negative.
            phenotype.update({"C": False, "E": False, "K": False, "c": True, "e": True})
        site, device, device_name = rng.choice(STORAGE_SITES)
        if cls == "PLATELETS":
            site, device, device_name = "MAIN_LAB", "PLT-AGITATOR-01", "Platelet incubator/agitator 1"
        elif cls in ("PLASMA", "CRYOPRECIPITATE") and thawed_at is None:
            site, device, device_name = "MAIN_LAB", rng.choice(["FRZ-01", "FRZ-02"]), "Plasma freezer"
        low, high = spec["storage_c"]
        if thawed_at is not None and cls in ("PLASMA", "CRYOPRECIPITATE"):
            low, high = 1.0, 6.0
        storage_temp = round(rng.uniform(low + 0.3, high - 0.3), 1)

        excursions = []
        if rng.random() < 0.05:
            duration = rng.choice([12, 24, 35, 48, 95])
            disposition = "RETURNED_TO_INVENTORY" if duration <= 30 else rng.choice(
                ["PENDING_REVIEW", "QUARANTINED", "DISCARDED"])
            excursions.append({
                "started_utc": iso_utc(anchor - timedelta(hours=rng.uniform(2, max(3.0, hours_old)))),
                "duration_minutes": duration,
                "max_temp_c": round(rng.uniform(high + 1.0, high + 9.0), 1),
                "disposition": disposition,
            })

        status = rng.choices(["AVAILABLE", "RESERVED", "ISSUED", "QUARANTINED"],
                             weights=[82, 10, 6, 2], k=1)[0]
        if neonatal_shelf or sickle_shelf:
            status, excursions = "AVAILABLE", []
        if excursions and excursions[0]["disposition"] in ("QUARANTINED", "PENDING_REVIEW"):
            status = "QUARANTINED"
        if excursions and excursions[0]["disposition"] == "DISCARDED":
            status = "DISCARDED"
        if expiry <= anchor:
            status = "EXPIRED"
        for cls_s, abo_s, rh_s in SEEDED_SHORTAGE_GROUPS:
            if (cls, abo, rh) == (cls_s, abo_s, rh_s) and status in ("QUARANTINED", "DISCARDED"):
                status = "AVAILABLE"
        reserved_for = None
        reserved_until = None
        issued_to = None
        if status == "RESERVED":
            reserved_for = rng.choice(patients)["patient_id"]
            reserved_until = iso_utc(anchor + timedelta(hours=rng.uniform(2, 70)))
        if status == "ISSUED":
            issued_to = rng.choice(patients)["patient_id"]

        autologous_for = None
        directed_for = None
        donor_relationship = None
        if cls == "RED_CELLS" and status == "AVAILABLE" and rng.random() < 0.035:
            matched = [p for p in autologous_pool if p["abo"] == abo and p["rh_d"] == rh]
            if matched:
                holder = rng.choice(matched)
                if rng.random() < 0.55:
                    autologous_for = holder["patient_id"]
                else:
                    directed_for = holder["patient_id"]
                    donor_relationship = rng.choice(["FIRST_DEGREE_RELATIVE", "SECOND_DEGREE_RELATIVE",
                                                     "UNRELATED"])

        cost = spec["base_cost"]
        if irradiated_at is not None:
            cost += 36.0
        if cmv_negative:
            cost += 24.0
        if washed_at is not None:
            cost += 63.0
        if pathogen_reduced:
            cost += 82.0
        if leucocyte_reduced and cls == "PLASMA":
            cost += 12.0

        scenario = "CLEAN"
        hours_left = (expiry - anchor).total_seconds() / 3600.0
        if 0 < hours_left <= 72:
            scenario = "EXPIRING_SOON"
        elif (cls, abo, rh) in SEEDED_SHORTAGE_GROUPS:
            scenario = "SHORTAGE"
        elif (cls, abo, rh) in SEEDED_SURPLUS_GROUPS:
            scenario = "OVER_ORDER"

        units.append({
            "unit_id": f"BU-{index + 1:05d}",
            "din": f"{centre_code} {collection.strftime('%y')} {serial % 1000000:06d}",
            "collection_facility": centre_name,
            "component": component,
            "component_class": cls,
            "isbt_product_code": spec["isbt_product_code"],
            "component_description": spec["description"],
            "abo": abo,
            "rh_d": rh,
            "abo_confirmed_on_receipt": rng.random() < 0.97,
            "phenotype": phenotype,
            "cmv_negative": cmv_negative,
            "leucocyte_reduced": leucocyte_reduced,
            "irradiated": irradiated_at is not None,
            "washed": washed_at is not None,
            "pathogen_reduced": pathogen_reduced,
            "plasma_reduced": cls == "PLATELETS" and rng.random() < 0.12,
            "low_titre_anti_a_b": cls in ("PLATELETS", "PLASMA") and rng.random() < 0.58,
            "iga_deficient_donor": cls in ("PLASMA", "CRYOPRECIPITATE") and rng.random() < 0.05,
            "haemoglobin_s_status": hb_s,
            "anticoagulant": spec["anticoagulant"],
            "volume_ml": rng.randint(spec["volume_ml"][0], spec["volume_ml"][1]),
            "collection_datetime_utc": iso_utc(collection),
            "irradiation_datetime_utc": iso_utc(irradiated_at) if irradiated_at else None,
            "thaw_datetime_utc": iso_utc(thawed_at) if thawed_at else None,
            "wash_datetime_utc": iso_utc(washed_at) if washed_at else None,
            "relabeled_thawed_plasma": relabeled,
            "labeled_expiry_utc": iso_utc(expiry),
            "storage_site": site,
            "storage_device": device,
            "storage_device_name": device_name,
            "storage_temp_c": storage_temp,
            "temperature_excursions": excursions,
            "status": status,
            "reserved_for_patient_id": reserved_for,
            "reserved_until_utc": reserved_until,
            "issued_to_patient_id": issued_to,
            "autologous_for_patient_id": autologous_for,
            "directed_for_patient_id": directed_for,
            "directed_donor_relationship": donor_relationship,
            "unit_cost": str(dec(cost)),
            "synthetic_scenario": scenario,
        })
    return units


# --------------------------------------------------------------------------- #
# Hospital section                                                             #
# --------------------------------------------------------------------------- #
def build_hospital(rng: random.Random, anchor: datetime) -> dict[str, Any]:
    today = anchor.date()
    history = []
    for back in range(DEMAND_HISTORY_DAYS, 0, -1):
        day = today - timedelta(days=back)
        factor = WEEKDAY_FACTOR[day.weekday()] * rng.uniform(0.86, 1.14)
        by_group = {}
        for group, mean in RBC_DAILY_DEMAND.items():
            by_group[group] = max(0, int(round(rng.gauss(mean * factor, math.sqrt(max(mean, 0.4)) * 0.45))))
        red_total = sum(by_group.values())
        by_class = {"RED_CELLS": red_total}
        for cls, mean in CLASS_DAILY_DEMAND.items():
            by_class[cls] = max(0, int(round(rng.gauss(mean * factor, math.sqrt(mean) * 0.45))))
        grand = sum(by_class.values())
        shares = scale_counts([int(round(s * 1000)) for s in SERVICE_LINE_SHARE], grand) if grand else \
            [0] * len(SERVICE_LINES)
        history.append({
            "date": day.isoformat(),
            "weekday": day.strftime("%a"),
            "red_cells_by_group": by_group,
            "by_component_class": by_class,
            "by_service_line": dict(zip(SERVICE_LINES, shares)),
        })
    par_levels = []
    for group, mean in RBC_DAILY_DEMAND.items():
        abo, rh = group.rsplit("_", 1)
        par_levels.append({"component_class": "RED_CELLS", "abo": abo, "rh_d": rh,
                           "mean_daily_issues": round(mean, 2),
                           "par_units": max(2, int(round(mean * PAR_COVER_DAYS))),
                           "critical_units": max(1, int(round(mean * CRITICAL_COVER_DAYS)))})
    for cls, mean in CLASS_DAILY_DEMAND.items():
        cover = PAR_COVER_DAYS_BY_CLASS.get(cls, PAR_COVER_DAYS)
        par_levels.append({"component_class": cls, "abo": None, "rh_d": None,
                           "mean_daily_issues": round(mean, 2),
                           "par_units": max(2, int(round(mean * cover))),
                           "critical_units": max(1, int(round(mean * CRITICAL_COVER_DAYS)))})
    return {
        "facility_id": "HOSP-ARBORVALE-01",
        "name": "Arbor Vale Regional Medical Center (synthetic)",
        "isbt_facility_code": HOSPITAL_FACILITY_CODE,
        "transfusion_service_licence": "SYNTHETIC-NOT-A-REAL-LICENCE",
        "demand_history_days": DEMAND_HISTORY_DAYS,
        "demand_history": history,
        "par_levels": par_levels,
        "mtp_packs": [{"pack_id": p[0], "sequence": p[1], "protocol": p[2], "red_cells": p[3],
                       "plasma": p[4], "apheresis_platelets": p[5], "cryoprecipitate_pools": p[6]}
                      for p in MTP_PACKS],
        "msbos": [{"procedure": m[0], "red_cells_units": m[1], "type_and_screen_only": m[2]} for m in MSBOS],
        "supplier": {
            "supplier_id": "BC-ARBORVALE",
            "name": "Arbor Vale Regional Blood Center (synthetic)",
            "routine_lead_time_hours": 24,
            "urgent_lead_time_hours": 4,
            "stat_lead_time_hours": 2,
            "order_cutoff_hour_utc": 14,
            "minimum_order_units": 2,
            "delivery_days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"],
        },
        "antigen_frequency": {k: v for k, v in ANTIGEN_FREQUENCY.items()},
        "component_dating_periods": {
            "RED_CELLS_AS_days": 42, "RED_CELLS_CPDA1_days": 35,
            "APHERESIS_PLATELETS_days": 5, "APHERESIS_PLATELETS_pathogen_reduced_days": 7,
            "PLASMA_FFP_frozen_days": 365, "PLASMA_THAWED_hours": 24, "PLASMA_RELABELED_THAWED_days": 5,
            "CRYOPRECIPITATE_frozen_days": 365, "CRYOPRECIPITATE_thawed_hours": 6,
            "IRRADIATED_RED_CELLS_days": 28, "WASHED_hours": 24,
        },
    }


# --------------------------------------------------------------------------- #
# Assembly                                                                     #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    anchor = anchor.replace(microsecond=0)
    patient_count = max(24, int(round(count * 96 / DEFAULT_COUNT)))
    hospital = build_hospital(rng, anchor)
    patients = build_patients(rng, anchor, patient_count)
    units = build_units(rng, anchor, count, patients)
    return {"hospital": hospital, "patients": patients, "units": units}


def validate(body: dict[str, Any]) -> None:
    """Internal consistency: unique ids, FK integrity, expiry arithmetic, series lengths."""
    patient_ids = set()
    for patient in body["patients"]:
        if patient["patient_id"] in patient_ids:
            raise AssertionError(f"duplicate patient {patient['patient_id']}")
        patient_ids.add(patient["patient_id"])
        if patient["clinical_order"]["units"] < 1:
            raise AssertionError(f"{patient['patient_id']}: bad order quantity")
        if patient["abo"] not in ("A", "B", "AB", "O") or patient["rh_d"] not in ("POS", "NEG"):
            raise AssertionError(f"{patient['patient_id']}: bad ABO/RhD")
    seen_units: set[str] = set()
    seen_dins: set[str] = set()
    for unit in body["units"]:
        uid = unit["unit_id"]
        if uid in seen_units:
            raise AssertionError(f"duplicate unit {uid}")
        seen_units.add(uid)
        if unit["din"] in seen_dins:
            raise AssertionError(f"duplicate DIN {unit['din']}")
        seen_dins.add(unit["din"])
        if unit["component"] not in COMPONENTS:
            raise AssertionError(f"{uid}: unknown component")
        if COMPONENTS[unit["component"]]["component_class"] != unit["component_class"]:
            raise AssertionError(f"{uid}: component class mismatch")
        collection = datetime.fromisoformat(unit["collection_datetime_utc"].replace("Z", "+00:00"))
        expiry = datetime.fromisoformat(unit["labeled_expiry_utc"].replace("Z", "+00:00"))
        if expiry <= collection:
            raise AssertionError(f"{uid}: expiry not after collection")

        def opt(key: str) -> datetime | None:
            value = unit[key]
            return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None

        recomputed = effective_expiry(collection, unit["component"], unit["pathogen_reduced"],
                                      opt("irradiation_datetime_utc"), opt("thaw_datetime_utc"),
                                      opt("wash_datetime_utc"), unit["relabeled_thawed_plasma"])
        if abs((recomputed - expiry).total_seconds()) > 1:
            raise AssertionError(f"{uid}: labelled expiry disagrees with the dating rules")
        if Decimal(unit["unit_cost"]) <= 0 or unit["volume_ml"] <= 0:
            raise AssertionError(f"{uid}: non-positive cost or volume")
        if sorted(unit["phenotype"].keys()) != sorted(ANTIGENS):
            raise AssertionError(f"{uid}: incomplete phenotype")
        for key in ("reserved_for_patient_id", "issued_to_patient_id", "autologous_for_patient_id",
                    "directed_for_patient_id"):
            if unit[key] is not None and unit[key] not in patient_ids:
                raise AssertionError(f"{uid}: unknown patient reference in {key}")
    history = body["hospital"]["demand_history"]
    if len(history) != DEMAND_HISTORY_DAYS:
        raise AssertionError("demand history length")
    for day in history:
        if sum(day["red_cells_by_group"].values()) != day["by_component_class"]["RED_CELLS"]:
            raise AssertionError(f"{day['date']}: red cell totals disagree")
        if sum(day["by_service_line"].values()) != sum(day["by_component_class"].values()):
            raise AssertionError(f"{day['date']}: service-line split does not reconcile")
    groups = {(p["component_class"], p["abo"], p["rh_d"]) for p in body["hospital"]["par_levels"]}
    for cls, abo, rh in SEEDED_SHORTAGE_GROUPS:
        if (cls, abo, rh) not in groups:
            raise AssertionError(f"no par level for seeded shortage group {cls}/{abo}{rh}")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "blood_bank_inventory", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["units"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "as_of_utc": iso_utc(anchor), "patient_count": len(body["patients"]),
                         "demand_history_days": DEMAND_HISTORY_DAYS, "currency": "USD",
                         "notes": "Synthetic blood bank inventory. Costs in USD, volumes in mL, "
                                  "temperatures in Celsius, all timestamps ISO-8601 UTC. Every donor, "
                                  "patient, facility and donation identification number is fictional; "
                                  "this is not a licensed blood establishment computer software system."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    units = payload["units"]
    unit_scenarios: dict[str, int] = {}
    classes: dict[str, int] = {}
    for unit in units:
        unit_scenarios[unit["synthetic_scenario"]] = unit_scenarios.get(unit["synthetic_scenario"], 0) + 1
        classes[unit["component_class"]] = classes.get(unit["component_class"], 0) + 1
    patient_scenarios: dict[str, int] = {}
    for patient in payload["patients"]:
        key = patient["synthetic_scenario"]
        patient_scenarios[key] = patient_scenarios.get(key, 0) + 1
    available = sum(1 for u in units if u["status"] == "AVAILABLE")
    return [f"units by class: {dict(sorted(classes.items()))}; available={available}",
            f"unit scenarios: {dict(sorted(unit_scenarios.items()))}",
            f"patient scenarios ({len(payload['patients'])}): {dict(sorted(patient_scenarios.items()))}"]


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
