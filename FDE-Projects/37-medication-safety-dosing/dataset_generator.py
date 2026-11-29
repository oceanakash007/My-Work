#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``patient_prescriptions.json`` for the Medication Safety: Renal
Dosing & Interaction Screening service.

Sections
--------
* ``formulary``: a fictional formulary of 66 drugs. Each entry carries class,
  licensed routes, available strengths, fraction excreted unchanged,
  dialysability, the renal estimate its labelling uses, adult dose range and
  frequency, maximum daily dose, weight-based paediatric dosing where it
  applies, narrow-therapeutic-index flag, QT-prolongation risk tier,
  serotonergic activity, anticholinergic burden score, nephrotoxicity flag,
  pregnancy and lactation considerations, the renal dose-adjustment bands and
  the dialysis rule.
* ``interactions``: the pairwise interaction table, expanded from tag-level
  rules onto concrete drug pairs. Mechanism, severity, onset, documentation
  quality and recommended management.
* ``cross_reactivity``: allergen groups and their documented cross-reactivity.
* ``patients``: 130 synthetic inpatients with age, sex, weight, height, serum
  creatinine and its draw time, albumin, potassium, a liver panel, dialysis
  status and modality, pregnancy status, allergies with reaction type,
  diagnoses and the current medication list.
* ``orders``: the 500 new prescription orders -- the record set.

Seeded scenarios (``synthetic_scenario``): CLEAN, RENAL_DOSE_EXCESS,
RENAL_CONTRAINDICATED, MAX_DOSE_EXCEEDED, DUPLICATE_THERAPY,
CONTRAINDICATED_INTERACTION, MAJOR_INTERACTION, QT_STACKING, SEROTONIN_RISK,
ALLERGY_CROSS_REACTIVITY, PAEDIATRIC_WEIGHT_DOSE, DIALYSIS_TIMING,
ANTICHOLINERGIC_BURDEN (ground truth for tests).

All drug names, interaction severities, patients and orders are invented. This
is not a drug-knowledge base and must never be used for patient care.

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

DATASET_FILENAME = "patient_prescriptions.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 37_2026
SCHEMA_VERSION = "1.0.0"
PATIENT_COUNT = 130

SEVERITY_RANK = {"CONTRAINDICATED": 4, "MAJOR": 3, "MODERATE": 2, "MINOR": 1}
STANDARD_INTERVALS = [4, 6, 8, 12, 24, 36, 48, 72]
DAY_INDEX = {"MON": 0, "TUE": 1, "WED": 2, "THU": 3, "FRI": 4, "SAT": 5, "SUN": 6}

# --------------------------------------------------------------------------- #
# Renal dose-adjustment rule sets                                             #
# --------------------------------------------------------------------------- #
# Each band is (minimum clearance in mL/min, action, dose fraction, interval
# multiplier). Bands are searched from the top; the first whose minimum is at
# or below the patient's clearance applies. The adjusted daily ceiling is
# max_daily_dose * dose_fraction / interval_multiplier.
RENAL_RULE_SETS: dict[str, list[tuple[float, str, float, float]]] = {
    "NO_RENAL": [(0.0, "NO_CHANGE", 1.0, 1.0)],
    "REDUCE_UNDER_60": [(60.0, "NO_CHANGE", 1.0, 1.0), (30.0, "DOSE_REDUCTION", 0.66, 1.0),
                        (0.0, "DOSE_REDUCTION", 0.33, 1.0)],
    "REDUCE_UNDER_50": [(50.0, "NO_CHANGE", 1.0, 1.0), (20.0, "DOSE_REDUCTION", 0.5, 1.0),
                        (0.0, "DOSE_REDUCTION", 0.25, 1.0)],
    "REDUCE_UNDER_30": [(30.0, "NO_CHANGE", 1.0, 1.0), (10.0, "DOSE_REDUCTION", 0.5, 1.0),
                        (0.0, "DOSE_REDUCTION", 0.25, 1.0)],
    "INTERVAL_UNDER_30": [(30.0, "NO_CHANGE", 1.0, 1.0), (10.0, "INTERVAL_EXTENSION", 1.0, 2.0),
                          (0.0, "INTERVAL_EXTENSION", 1.0, 3.0)],
    "STEPPED": [(60.0, "NO_CHANGE", 1.0, 1.0), (30.0, "DOSE_REDUCTION", 0.5, 1.0),
                (15.0, "DOSE_REDUCTION", 0.5, 2.0), (0.0, "DOSE_REDUCTION", 0.25, 2.0)],
    "CONTRA_UNDER_15": [(50.0, "NO_CHANGE", 1.0, 1.0), (15.0, "DOSE_REDUCTION", 0.75, 1.0),
                        (0.0, "CONTRAINDICATED", 0.0, 1.0)],
    "CONTRA_UNDER_20": [(45.0, "NO_CHANGE", 1.0, 1.0), (20.0, "DOSE_REDUCTION", 0.5, 1.0),
                        (0.0, "CONTRAINDICATED", 0.0, 1.0)],
    "CONTRA_UNDER_30": [(60.0, "NO_CHANGE", 1.0, 1.0), (30.0, "DOSE_REDUCTION", 0.5, 1.0),
                        (0.0, "CONTRAINDICATED", 0.0, 1.0)],
    "CONTRA_UNDER_40": [(60.0, "NO_CHANGE", 1.0, 1.0), (40.0, "INTERVAL_EXTENSION", 1.0, 2.0),
                        (0.0, "CONTRAINDICATED", 0.0, 1.0)],
    "AMINOGLYCOSIDE": [(60.0, "NO_CHANGE", 1.0, 1.0), (40.0, "INTERVAL_EXTENSION", 1.0, 1.5),
                       (20.0, "INTERVAL_EXTENSION", 1.0, 2.0), (0.0, "CONTRAINDICATED", 0.0, 1.0)],
}

BAND_NOTES = {
    "NO_CHANGE": "No renal dose adjustment required in this band.",
    "DOSE_REDUCTION": "Reduce the dose; keep the usual dosing interval.",
    "INTERVAL_EXTENSION": "Keep the dose; extend the dosing interval.",
    "CONTRAINDICATED": "Contraindicated at this level of renal function; select an alternative agent.",
}


def drug(name: str, cls: str, *, strengths: list[float], fe: float, usual: float, freq: int, max_daily: float,
         routes: tuple = ("PO",), dialysable: bool = False, basis: str = "CRCL", nti: bool = False,
         qt: str = "NONE", sero: int = 0, acb: int = 0, nephro: bool = False, preg: str = "COMPATIBLE",
         lact: str = "COMPATIBLE", allergy: str | None = None, paed_mg_kg: float = 0.0, paed_max: float = 0.0,
         paed_freq: int = 0, renal: str = "NO_RENAL", pb: float = 0.5, supp: float = 0.0,
         crrt: float = 0.75, tags: tuple = ()) -> dict[str, Any]:
    """One formulary entry, before drug ids and derived fields are attached."""
    return {"generic_name": name, "drug_class": cls, "routes": list(routes), "strengths_mg": list(strengths),
            "fraction_excreted_unchanged": fe, "dialysable": dialysable, "renal_dose_basis": basis,
            "usual_dose_mg": usual, "frequency_per_day": freq, "max_daily_dose_mg": max_daily,
            "narrow_therapeutic_index": nti, "qt_risk_tier": qt, "serotonergic_activity": sero,
            "anticholinergic_burden": acb, "nephrotoxic": nephro, "pregnancy": preg, "lactation": lact,
            "allergen_group": allergy, "paed_mg_kg": paed_mg_kg, "paed_max": paed_max,
            "paed_freq": paed_freq or freq, "renal_set": renal, "protein_bound_fraction": pb,
            "supplemental_fraction": supp, "crrt_dose_fraction": crrt, "tags": list(tags)}


RAAS = ("POTASSIUM_RAISING", "TRIPLE_WHAMMY_RAAS")

FORMULARY_SPEC = [
    drug("Venalopril", "ACE_INHIBITOR", strengths=[2.5, 5, 10, 20], fe=0.60, usual=10, freq=1, max_daily=40,
         dialysable=True, supp=0.25, preg="CONTRAINDICATED", lact="CAUTION", allergy="ACE_INHIBITOR",
         renal="REDUCE_UNDER_30", tags=RAAS),
    drug("Rampixil", "ACE_INHIBITOR", strengths=[1.25, 2.5, 5, 10], fe=0.55, usual=5, freq=1, max_daily=10,
         dialysable=True, supp=0.25, preg="CONTRAINDICATED", lact="CAUTION", allergy="ACE_INHIBITOR",
         renal="REDUCE_UNDER_30", tags=RAAS),
    drug("Valsartemin", "ARB", strengths=[40, 80, 160, 320], fe=0.13, usual=160, freq=1, max_daily=320,
         preg="CONTRAINDICATED", lact="CAUTION", tags=RAAS),
    drug("Atenolax", "BETA_BLOCKER", strengths=[12.5, 25, 50, 100], fe=0.90, usual=50, freq=1, max_daily=100,
         dialysable=True, supp=0.5, renal="STEPPED", lact="CAUTION"),
    drug("Metopralex", "BETA_BLOCKER", strengths=[12.5, 25, 50, 100, 200], fe=0.05, usual=50, freq=2,
         max_daily=400, tags=("CYP2D6_SUBSTRATE",)),
    drug("Diltiazerol", "CCB_NONDIHYDROPYRIDINE", strengths=[30, 60, 90, 120], fe=0.04, usual=60, freq=3,
         max_daily=360, tags=("CYP3A4_INHIBITOR_MODERATE", "PGP_INHIBITOR", "CYP3A4_SUBSTRATE")),
    drug("Furosemax", "LOOP_DIURETIC", strengths=[20, 40, 80], fe=0.70, usual=40, freq=1, max_daily=480,
         allergy="SULFONAMIDE_NONANTIBIOTIC", tags=("LOOP_DIURETIC", "TRIPLE_WHAMMY_DIURETIC")),
    drug("Hydrochlorthiazin", "THIAZIDE_DIURETIC", strengths=[12.5, 25, 50], fe=0.95, usual=25, freq=1,
         max_daily=50, renal="CONTRA_UNDER_30", allergy="SULFONAMIDE_NONANTIBIOTIC",
         tags=("TRIPLE_WHAMMY_DIURETIC",)),
    drug("Spironactone", "POTASSIUM_SPARING_DIURETIC", strengths=[12.5, 25, 50, 100], fe=0.10, usual=25, freq=1,
         max_daily=100, renal="CONTRA_UNDER_30", tags=("POTASSIUM_RAISING",)),
    drug("Simvastolin", "STATIN", strengths=[5, 10, 20, 40], fe=0.13, usual=20, freq=1, max_daily=40,
         preg="CONTRAINDICATED", lact="CONTRAINDICATED", tags=("CYP3A4_SUBSTRATE", "STATIN_3A4_CONTRA")),
    drug("Atorvastine", "STATIN", strengths=[10, 20, 40, 80], fe=0.02, usual=20, freq=1, max_daily=80,
         preg="CONTRAINDICATED", lact="CONTRAINDICATED", tags=("CYP3A4_SUBSTRATE", "STATIN_3A4")),
    drug("Rosuvastil", "STATIN", strengths=[5, 10, 20, 40], fe=0.10, usual=10, freq=1, max_daily=40,
         basis="EGFR_ABSOLUTE", renal="REDUCE_UNDER_30", preg="CONTRAINDICATED", lact="CONTRAINDICATED"),
    drug("Rivaxaban", "DOAC", strengths=[2.5, 10, 15, 20], fe=0.36, usual=20, freq=1, max_daily=20,
         basis="EGFR_ABSOLUTE", renal="CONTRA_UNDER_15", preg="CONTRAINDICATED", lact="CONTRAINDICATED",
         tags=("DOAC", "CYP3A4_SUBSTRATE", "PGP_SUBSTRATE", "BLEEDING")),
    drug("Dabigatrex", "DOAC", strengths=[75, 110, 150], fe=0.80, usual=150, freq=2, max_daily=300,
         dialysable=True, supp=0.5, renal="CONTRA_UNDER_30", preg="CONTRAINDICATED", lact="CONTRAINDICATED",
         tags=("DOAC", "PGP_SUBSTRATE", "BLEEDING")),
    drug("Apixarel", "DOAC", strengths=[2.5, 5], fe=0.27, usual=5, freq=2, max_daily=10,
         renal="CONTRA_UNDER_15", preg="CONTRAINDICATED", lact="CONTRAINDICATED",
         tags=("DOAC", "CYP3A4_SUBSTRATE", "PGP_SUBSTRATE", "BLEEDING")),
    drug("Warfaridin", "VITAMIN_K_ANTAGONIST", strengths=[1, 2, 2.5, 3, 5], fe=0.01, usual=5, freq=1,
         max_daily=15, nti=True, pb=0.99, preg="CONTRAINDICATED",
         tags=("VITAMIN_K_ANTAGONIST", "BLEEDING", "CYP2C9_SUBSTRATE")),
    drug("Clopidogrex", "ANTIPLATELET", strengths=[75, 300], fe=0.02, usual=75, freq=1, max_daily=300,
         tags=("ANTIPLATELET", "BLEEDING", "CYP2C19_SUBSTRATE")),
    drug("Ibuprofenax", "NSAID", strengths=[200, 400, 600], fe=0.01, usual=400, freq=3, max_daily=2400,
         nephro=True, allergy="NSAID", renal="CONTRA_UNDER_30", preg="CONTRAINDICATED",
         tags=("NSAID", "BLEEDING", "TRIPLE_WHAMMY_NSAID")),
    drug("Ketorolan", "NSAID", routes=("IV", "IM"), strengths=[15, 30], fe=0.60, usual=30, freq=4,
         max_daily=120, nephro=True, allergy="NSAID", renal="CONTRA_UNDER_30", preg="CONTRAINDICATED",
         dialysable=True, tags=("NSAID", "BLEEDING", "TRIPLE_WHAMMY_NSAID")),
    drug("Morphanol", "OPIOID", strengths=[5, 10, 15, 30], fe=0.10, usual=10, freq=4, max_daily=120,
         dialysable=True, acb=1, renal="REDUCE_UNDER_30", lact="CAUTION", tags=("OPIOID", "SEDATING")),
    drug("Tramaderol", "OPIOID", strengths=[50, 100], fe=0.30, usual=50, freq=4, max_daily=400,
         dialysable=True, qt="POSSIBLE", sero=2, renal="INTERVAL_UNDER_30", lact="CAUTION",
         tags=("OPIOID", "SEDATING", "SEROTONERGIC", "SEROTONERGIC_OPIOID", "CYP2D6_SUBSTRATE", "QT_POSSIBLE")),
    drug("Fentanylate", "OPIOID", routes=("IV",), strengths=[0.05, 0.1], fe=0.07, usual=0.05, freq=6,
         max_daily=0.6, lact="CAUTION", tags=("OPIOID", "SEDATING", "CYP3A4_SUBSTRATE")),
    drug("Lorazepanol", "BENZODIAZEPINE", routes=("PO", "IV"), strengths=[0.5, 1, 2], fe=0.01, usual=1, freq=3,
         max_daily=10, lact="CAUTION", tags=("BENZODIAZEPINE", "SEDATING")),
    drug("Zolpiderm", "Z_DRUG", strengths=[5, 10], fe=0.01, usual=5, freq=1, max_daily=10, lact="CAUTION",
         tags=("Z_DRUG", "SEDATING", "CYP3A4_SUBSTRATE")),
    drug("Sertralinex", "SSRI", strengths=[25, 50, 100], fe=0.01, usual=50, freq=1, max_daily=200, sero=2,
         qt="POSSIBLE", lact="CAUTION", tags=("SSRI", "SEROTONERGIC", "BLEEDING", "QT_POSSIBLE")),
    drug("Fluoxetinal", "SSRI", strengths=[10, 20, 40], fe=0.03, usual=20, freq=1, max_daily=80, sero=2,
         qt="POSSIBLE", lact="CAUTION",
         tags=("SSRI", "SEROTONERGIC", "BLEEDING", "CYP2D6_INHIBITOR_STRONG", "QT_POSSIBLE")),
    drug("Citalopraxin", "SSRI", strengths=[10, 20, 40], fe=0.12, usual=20, freq=1, max_daily=40, sero=2,
         qt="KNOWN", renal="REDUCE_UNDER_30", lact="CAUTION",
         tags=("SSRI", "SEROTONERGIC", "BLEEDING", "QT_KNOWN")),
    drug("Venlafaxenil", "SNRI", strengths=[37.5, 75, 150], fe=0.05, usual=75, freq=2, max_daily=375, sero=2,
         qt="POSSIBLE", renal="REDUCE_UNDER_30", lact="CAUTION",
         tags=("SNRI", "SEROTONERGIC", "BLEEDING", "QT_POSSIBLE")),
    drug("Duloxetrine", "SNRI", strengths=[20, 30, 60], fe=0.01, usual=60, freq=1, max_daily=120, sero=2,
         renal="CONTRA_UNDER_30", lact="CAUTION",
         tags=("SNRI", "SEROTONERGIC", "CYP2D6_INHIBITOR_MODERATE")),
    drug("Amitriptylene", "TCA", strengths=[10, 25, 50, 75], fe=0.02, usual=25, freq=1, max_daily=150, sero=2,
         qt="KNOWN", acb=3, lact="CAUTION",
         tags=("TCA", "SEROTONERGIC", "ANTICHOLINERGIC", "SEDATING", "CYP2D6_SUBSTRATE", "QT_KNOWN")),
    drug("Phenelzaxine", "MAOI", strengths=[15], fe=0.01, usual=15, freq=2, max_daily=90, sero=3,
         lact="CONTRAINDICATED", tags=("MAOI", "SEROTONERGIC")),
    drug("Quetiapexin", "ANTIPSYCHOTIC_ATYPICAL", strengths=[25, 50, 100, 200], fe=0.01, usual=50, freq=2,
         max_daily=800, qt="POSSIBLE", acb=2, lact="CAUTION",
         tags=("ANTIPSYCHOTIC", "SEDATING", "ANTICHOLINERGIC", "CYP3A4_SUBSTRATE", "QT_POSSIBLE")),
    drug("Haloperidal", "ANTIPSYCHOTIC_TYPICAL", routes=("PO", "IM"), strengths=[0.5, 1, 2, 5], fe=0.01,
         usual=1, freq=2, max_daily=20, qt="KNOWN", acb=1, lact="CAUTION",
         tags=("ANTIPSYCHOTIC", "CYP2D6_SUBSTRATE", "QT_KNOWN")),
    drug("Carbamazeline", "ANTIEPILEPTIC", strengths=[100, 200, 400], fe=0.03, usual=200, freq=2,
         max_daily=1600, nti=True, pb=0.76, preg="CONTRAINDICATED", allergy="AROMATIC_ANTIEPILEPTIC",
         tags=("CYP3A4_INDUCER_STRONG", "PGP_INDUCER", "CYP3A4_SUBSTRATE")),
    drug("Phenytoinel", "ANTIEPILEPTIC", strengths=[30, 50, 100], fe=0.05, usual=100, freq=3, max_daily=600,
         nti=True, pb=0.90, preg="CONTRAINDICATED", allergy="AROMATIC_ANTIEPILEPTIC",
         tags=("CYP3A4_INDUCER_STRONG", "PGP_INDUCER")),
    drug("Levetiracetal", "ANTIEPILEPTIC", strengths=[250, 500, 750, 1000], fe=0.66, usual=500, freq=2,
         max_daily=3000, dialysable=True, supp=0.5, renal="STEPPED"),
    drug("Azithromycel", "MACROLIDE", strengths=[250, 500], fe=0.06, usual=500, freq=1, max_daily=500,
         qt="KNOWN", allergy="MACROLIDE", paed_mg_kg=10, paed_max=500, paed_freq=1,
         tags=("MACROLIDE", "CYP3A4_INHIBITOR_MODERATE", "PGP_INHIBITOR", "QT_KNOWN")),
    drug("Clarithromycel", "MACROLIDE", strengths=[250, 500], fe=0.30, usual=500, freq=2, max_daily=1000,
         qt="KNOWN", renal="REDUCE_UNDER_30", allergy="MACROLIDE", paed_mg_kg=7.5, paed_max=500, paed_freq=2,
         tags=("MACROLIDE", "CYP3A4_INHIBITOR_STRONG", "PGP_INHIBITOR", "QT_KNOWN")),
    drug("Levofloxacel", "FLUOROQUINOLONE", routes=("PO", "IV"), strengths=[250, 500, 750], fe=0.87, usual=500,
         freq=1, max_daily=750, qt="KNOWN", renal="INTERVAL_UNDER_30", allergy="FLUOROQUINOLONE",
         tags=("FLUOROQUINOLONE", "QT_KNOWN")),
    drug("Ciprofloxatin", "FLUOROQUINOLONE", routes=("PO", "IV"), strengths=[100, 250, 500, 750], fe=0.50,
         usual=500, freq=2, max_daily=1500, qt="POSSIBLE", renal="INTERVAL_UNDER_30",
         allergy="FLUOROQUINOLONE", tags=("FLUOROQUINOLONE", "QT_POSSIBLE", "CYP1A2_INHIBITOR")),
    drug("Amoxicillid", "PENICILLIN", strengths=[125, 250, 500, 875], fe=0.70, usual=500, freq=3,
         max_daily=3000, dialysable=True, supp=0.5, allergy="PENICILLIN", renal="INTERVAL_UNDER_30",
         paed_mg_kg=25, paed_max=1000, paed_freq=3),
    drug("Cefaleximab", "CEPHALOSPORIN", strengths=[125, 250, 500], fe=0.90, usual=500, freq=4, max_daily=4000,
         dialysable=True, supp=0.5, allergy="CEPHALOSPORIN", renal="STEPPED", paed_mg_kg=12.5, paed_max=500,
         paed_freq=4),
    drug("Meropenemax", "CARBAPENEM", routes=("IV",), strengths=[500, 1000, 2000], fe=0.70, usual=1000, freq=3,
         max_daily=6000, dialysable=True, supp=0.5, allergy="CARBAPENEM", renal="STEPPED", paed_mg_kg=20,
         paed_max=1000, paed_freq=3),
    drug("Vancomycidin", "GLYCOPEPTIDE", routes=("IV",), strengths=[250, 500, 750, 1000], fe=0.90, usual=1000,
         freq=2, max_daily=4000, nti=True, nephro=True, renal="STEPPED", allergy="GLYCOPEPTIDE",
         paed_mg_kg=15, paed_max=1000, paed_freq=4),
    drug("Gentamicidin", "AMINOGLYCOSIDE", routes=("IV", "IM"), strengths=[20, 40, 80, 120, 240], fe=0.95,
         usual=240, freq=1, max_daily=480, dialysable=True, supp=0.5, nti=True, nephro=True,
         renal="AMINOGLYCOSIDE", paed_mg_kg=7, paed_max=400, paed_freq=1),
    drug("Trimethosulfa", "SULFONAMIDE_ANTIBIOTIC", strengths=[80, 160, 400, 800], fe=0.60, usual=800, freq=2,
         max_daily=1600, dialysable=True, supp=0.5, nephro=True, allergy="SULFONAMIDE_ANTIBIOTIC",
         renal="CONTRA_UNDER_15", paed_mg_kg=20, paed_max=800, paed_freq=2,
         tags=("POTASSIUM_RAISING", "CYP2C9_INHIBITOR")),
    drug("Fluconazalor", "AZOLE_ANTIFUNGAL", routes=("PO", "IV"), strengths=[50, 100, 150, 200], fe=0.80,
         usual=200, freq=1, max_daily=400, dialysable=True, supp=0.5, qt="KNOWN", renal="REDUCE_UNDER_50",
         tags=("AZOLE_ANTIFUNGAL", "CYP3A4_INHIBITOR_MODERATE", "CYP2C9_INHIBITOR", "QT_KNOWN")),
    drug("Itraconazalor", "AZOLE_ANTIFUNGAL", strengths=[50, 100, 200], fe=0.03, usual=200, freq=1,
         max_daily=400, qt="POSSIBLE", preg="CONTRAINDICATED",
         tags=("AZOLE_ANTIFUNGAL", "CYP3A4_INHIBITOR_STRONG", "PGP_INHIBITOR", "QT_POSSIBLE")),
    drug("Acyclovirex", "ANTIVIRAL", routes=("PO", "IV"), strengths=[200, 400, 800], fe=0.70, usual=800,
         freq=5, max_daily=4000, dialysable=True, supp=0.5, nephro=True, renal="INTERVAL_UNDER_30"),
    drug("Rifampicil", "RIFAMYCIN", routes=("PO", "IV"), strengths=[150, 300, 600], fe=0.10, usual=600, freq=1,
         max_daily=600, tags=("CYP3A4_INDUCER_STRONG", "PGP_INDUCER")),
    drug("Linezolam", "OXAZOLIDINONE", routes=("PO", "IV"), strengths=[600], fe=0.30, usual=600, freq=2,
         max_daily=1200, dialysable=True, supp=0.5, sero=3, tags=("SEROTONERGIC", "MAO_INHIBITOR_WEAK")),
    drug("Ondansetrax", "ANTIEMETIC_5HT3", routes=("PO", "IV"), strengths=[4, 8], fe=0.05, usual=8, freq=3,
         max_daily=24, qt="KNOWN", sero=1, tags=("SEROTONERGIC", "QT_KNOWN")),
    drug("Diphenhydramax", "ANTIHISTAMINE_FIRST_GEN", strengths=[12.5, 25, 50], fe=0.02, usual=25, freq=4,
         max_daily=300, acb=3, qt="POSSIBLE", tags=("ANTICHOLINERGIC", "SEDATING", "QT_POSSIBLE")),
    drug("Oxybutynate", "ANTICHOLINERGIC_URO", strengths=[2.5, 5], fe=0.01, usual=5, freq=3, max_daily=20,
         acb=3, tags=("ANTICHOLINERGIC",)),
    drug("Metformax", "BIGUANIDE", strengths=[500, 850, 1000], fe=0.90, usual=1000, freq=2, max_daily=2000,
         dialysable=True, basis="EGFR_ABSOLUTE", renal="CONTRA_UNDER_30"),
    drug("Digoxinal", "DIGITALIS_GLYCOSIDE", strengths=[0.0625, 0.125, 0.25], fe=0.70, usual=0.125, freq=1,
         max_daily=0.5, nti=True, renal="STEPPED", tags=("PGP_SUBSTRATE", "DIGITALIS_GLYCOSIDE")),
    drug("Sotaloxin", "ANTIARRHYTHMIC", strengths=[40, 80, 120, 160], fe=0.90, usual=80, freq=2, max_daily=320,
         dialysable=True, supp=0.5, nti=True, qt="KNOWN", renal="CONTRA_UNDER_40",
         tags=("ANTIARRHYTHMIC_QT", "QT_KNOWN")),
    drug("Amiodarex", "ANTIARRHYTHMIC", routes=("PO", "IV"), strengths=[100, 200], fe=0.01, usual=200, freq=1,
         max_daily=400, qt="KNOWN", preg="CONTRAINDICATED", lact="CONTRAINDICATED",
         tags=("ANTIARRHYTHMIC_QT", "QT_KNOWN", "CYP3A4_INHIBITOR_MODERATE", "PGP_INHIBITOR",
               "CYP2D6_INHIBITOR_MODERATE", "CYP2C9_INHIBITOR")),
    drug("Allopurinex", "XANTHINE_OXIDASE", strengths=[100, 200, 300], fe=0.10, usual=300, freq=1,
         max_daily=800, dialysable=True, supp=0.5, renal="REDUCE_UNDER_60", allergy="ALLOPURINOL"),
    drug("Colchicinol", "ANTIGOUT", strengths=[0.5], fe=0.20, usual=0.5, freq=2, max_daily=1.5, nti=True,
         renal="REDUCE_UNDER_30",
         tags=("CYP3A4_SUBSTRATE", "CYP3A4_SUBSTRATE_NTI", "PGP_SUBSTRATE")),
    drug("Lithicarb", "LITHIUM_SALT", strengths=[150, 300, 450], fe=0.95, usual=300, freq=2, max_daily=1800,
         dialysable=True, supp=0.5, nti=True, nephro=True, preg="CONTRAINDICATED", lact="CONTRAINDICATED",
         renal="CONTRA_UNDER_30"),
    drug("Ciclosporex", "IMMUNOSUPPRESSANT", strengths=[25, 50, 100], fe=0.01, usual=100, freq=2,
         max_daily=600, nti=True, nephro=True, lact="CONTRAINDICATED",
         tags=("CALCINEURIN_INHIBITOR", "CYP3A4_SUBSTRATE", "PGP_SUBSTRATE", "POTASSIUM_RAISING")),
    drug("Tacrolimex", "IMMUNOSUPPRESSANT", strengths=[0.5, 1, 5], fe=0.01, usual=1, freq=2, max_daily=10,
         nti=True, nephro=True, qt="POSSIBLE", lact="CONTRAINDICATED",
         tags=("CALCINEURIN_INHIBITOR", "CYP3A4_SUBSTRATE", "PGP_SUBSTRATE", "POTASSIUM_RAISING",
               "QT_POSSIBLE")),
    drug("Sumatriptanol", "TRIPTAN", strengths=[25, 50, 100], fe=0.22, usual=50, freq=2, max_daily=200, sero=1,
         tags=("TRIPTAN", "SEROTONERGIC")),
]

# --------------------------------------------------------------------------- #
# Interaction rules, expanded onto drug pairs                                 #
# --------------------------------------------------------------------------- #
# (tag A, tag B, mechanism, severity, onset, documentation, management)
INTERACTION_RULES = [
    ("MAOI", "SSRI", "SEROTONIN", "CONTRAINDICATED", "DELAYED", "EXCELLENT",
     "Do not co-prescribe. Allow a 14-day washout after the monoamine oxidase inhibitor and 5 half-lives "
     "after the reuptake inhibitor before starting the other agent."),
    ("MAOI", "SNRI", "SEROTONIN", "CONTRAINDICATED", "DELAYED", "EXCELLENT",
     "Do not co-prescribe. Allow a 14-day washout in either direction."),
    ("MAOI", "TCA", "SEROTONIN", "CONTRAINDICATED", "DELAYED", "GOOD",
     "Do not co-prescribe. Hypertensive crisis and serotonin toxicity have both been reported."),
    ("MAOI", "SEROTONERGIC_OPIOID", "SEROTONIN", "CONTRAINDICATED", "RAPID", "GOOD",
     "Do not co-prescribe. Choose a non-serotonergic opioid such as a pure mu agonist without reuptake "
     "activity."),
    ("MAOI", "TRIPTAN", "SEROTONIN", "MAJOR", "RAPID", "FAIR",
     "Avoid. If unavoidable, observe for 24 hours against the Hunter serotonin toxicity criteria."),
    ("MAO_INHIBITOR_WEAK", "SSRI", "SEROTONIN", "MAJOR", "DELAYED", "GOOD",
     "Avoid where an alternative antimicrobial exists. Otherwise hold the reuptake inhibitor and monitor "
     "daily for clonus, hyperreflexia and agitation."),
    ("MAO_INHIBITOR_WEAK", "SNRI", "SEROTONIN", "MAJOR", "DELAYED", "GOOD",
     "Avoid where an alternative antimicrobial exists; otherwise monitor daily for serotonin toxicity."),
    ("CYP3A4_INHIBITOR_STRONG", "STATIN_3A4_CONTRA", "CYP3A4_INHIBITION", "CONTRAINDICATED", "DELAYED",
     "EXCELLENT", "Contraindicated: exposure rises roughly ten-fold and rhabdomyolysis has been reported. "
     "Suspend the statin for the antimicrobial course or switch to a statin not cleared by CYP3A4."),
    ("CYP3A4_INHIBITOR_MODERATE", "STATIN_3A4_CONTRA", "CYP3A4_INHIBITION", "MAJOR", "DELAYED", "GOOD",
     "Cap the statin dose or suspend it for the course. Counsel on muscle pain and check creatine kinase "
     "if symptoms appear."),
    ("CYP3A4_INHIBITOR_STRONG", "STATIN_3A4", "CYP3A4_INHIBITION", "MAJOR", "DELAYED", "GOOD",
     "Cap the statin dose and counsel on myopathy; check creatine kinase if muscle pain appears."),
    ("CYP3A4_INHIBITOR_MODERATE", "STATIN_3A4", "CYP3A4_INHIBITION", "MODERATE", "DELAYED", "FAIR",
     "Usually tolerable. Counsel on muscle pain and avoid dose escalation during the course."),
    ("CYP3A4_INHIBITOR_STRONG", "CALCINEURIN_INHIBITOR", "CYP3A4_INHIBITION", "MAJOR", "RAPID", "EXCELLENT",
     "Reduce the calcineurin inhibitor dose empirically and measure a trough concentration within 48 hours."),
    ("CYP3A4_INHIBITOR_MODERATE", "CALCINEURIN_INHIBITOR", "CYP3A4_INHIBITION", "MAJOR", "RAPID", "GOOD",
     "Measure a trough concentration within 48 hours and adjust the dose."),
    ("CYP3A4_INHIBITOR_STRONG", "CYP3A4_SUBSTRATE_NTI", "CYP3A4_INHIBITION", "CONTRAINDICATED", "RAPID",
     "GOOD", "Contraindicated in renal or hepatic impairment; otherwise halve the dose and extend the "
     "interval for the duration of the inhibitor."),
    ("CYP3A4_INHIBITOR_STRONG", "CYP3A4_SUBSTRATE", "CYP3A4_INHIBITION", "MODERATE", "DELAYED", "FAIR",
     "Expect higher exposure. Start at the low end of the range and titrate on clinical response."),
    ("CYP3A4_INDUCER_STRONG", "DOAC", "CYP3A4_INDUCTION", "MAJOR", "DELAYED", "GOOD",
     "Avoid: induction lowers anticoagulant exposure and treatment failure has been reported. Switch to a "
     "vitamin K antagonist with monitoring, or to a different antimicrobial."),
    ("CYP3A4_INDUCER_STRONG", "CALCINEURIN_INHIBITOR", "CYP3A4_INDUCTION", "MAJOR", "DELAYED", "EXCELLENT",
     "Graft loss has been reported. Measure troughs twice weekly and expect a large dose increase."),
    ("CYP3A4_INDUCER_STRONG", "CYP3A4_SUBSTRATE", "CYP3A4_INDUCTION", "MODERATE", "DELAYED", "FAIR",
     "Expect lower exposure and loss of effect. Monitor the clinical endpoint and titrate upward."),
    ("CYP2D6_INHIBITOR_STRONG", "CYP2D6_SUBSTRATE", "CYP2D6_INHIBITION", "MAJOR", "DELAYED", "GOOD",
     "Reduce the substrate dose by one third and monitor for concentration-dependent toxicity; for prodrugs "
     "expect reduced efficacy instead."),
    ("CYP2D6_INHIBITOR_MODERATE", "CYP2D6_SUBSTRATE", "CYP2D6_INHIBITION", "MODERATE", "DELAYED", "FAIR",
     "Monitor clinical effect and adverse effects; adjust the substrate dose on response."),
    ("PGP_INHIBITOR", "DIGITALIS_GLYCOSIDE", "P_GLYCOPROTEIN", "MAJOR", "RAPID", "EXCELLENT",
     "Reduce the glycoside dose by one third to one half and measure a trough concentration at steady "
     "state, at least six hours after the dose."),
    ("PGP_INHIBITOR", "DOAC", "P_GLYCOPROTEIN", "MAJOR", "RAPID", "GOOD",
     "Reduce the anticoagulant dose per labelling, or avoid the combination when renal function is also "
     "impaired."),
    ("PGP_INDUCER", "DIGITALIS_GLYCOSIDE", "P_GLYCOPROTEIN", "MODERATE", "DELAYED", "GOOD",
     "Expect lower glycoside concentrations; measure a trough after one week."),
    ("ANTIARRHYTHMIC_QT", "QT_KNOWN", "ADDITIVE_QT", "CONTRAINDICATED", "RAPID", "EXCELLENT",
     "Do not combine. If the antiarrhythmic cannot be stopped, choose an agent with no QT liability and "
     "correct potassium and magnesium first."),
    ("QT_KNOWN", "QT_KNOWN", "ADDITIVE_QT", "MAJOR", "RAPID", "GOOD",
     "Avoid where possible. If both are needed, obtain a baseline electrocardiogram, repeat after the third "
     "dose, keep potassium above 4.0 mmol/L and magnesium above 2.0 mg/dL, and stop if QTc exceeds 500 ms "
     "or rises by more than 60 ms."),
    ("QT_KNOWN", "QT_POSSIBLE", "ADDITIVE_QT", "MODERATE", "RAPID", "FAIR",
     "Obtain a baseline electrocardiogram and correct electrolytes; repeat the electrocardiogram if other "
     "risk factors accumulate."),
    ("DOAC", "ANTIPLATELET", "BLEEDING_RISK", "MAJOR", "RAPID", "EXCELLENT",
     "Only combine for a defined indication and a defined duration. Add gastroprotection and check "
     "haemoglobin weekly."),
    ("DOAC", "NSAID", "BLEEDING_RISK", "MAJOR", "RAPID", "EXCELLENT",
     "Avoid. Use paracetamol or a topical agent for analgesia; if unavoidable, add gastroprotection and "
     "limit to the shortest course."),
    ("VITAMIN_K_ANTAGONIST", "NSAID", "BLEEDING_RISK", "MAJOR", "RAPID", "EXCELLENT",
     "Avoid. If unavoidable, add gastroprotection and check the international normalised ratio within "
     "three days."),
    ("VITAMIN_K_ANTAGONIST", "ANTIPLATELET", "BLEEDING_RISK", "MAJOR", "RAPID", "EXCELLENT",
     "Only for a defined indication. Add gastroprotection and tighten international normalised ratio "
     "monitoring to weekly."),
    ("VITAMIN_K_ANTAGONIST", "CYP2C9_INHIBITOR", "BLEEDING_RISK", "MAJOR", "DELAYED", "EXCELLENT",
     "Reduce the anticoagulant dose by one quarter at the start of the course and check the international "
     "normalised ratio within three days."),
    ("VITAMIN_K_ANTAGONIST", "SSRI", "BLEEDING_RISK", "MAJOR", "DELAYED", "GOOD",
     "Platelet serotonin depletion adds to anticoagulation. Add gastroprotection and check the "
     "international normalised ratio within one week."),
    ("SSRI", "NSAID", "BLEEDING_RISK", "MODERATE", "DELAYED", "GOOD",
     "Add gastroprotection and counsel on dyspepsia and melaena."),
    ("SSRI", "ANTIPLATELET", "BLEEDING_RISK", "MODERATE", "DELAYED", "GOOD",
     "Add gastroprotection and counsel on bruising and bleeding."),
    ("POTASSIUM_RAISING", "POTASSIUM_RAISING", "POTASSIUM", "MAJOR", "DELAYED", "EXCELLENT",
     "Check serum potassium and creatinine before the first dose and again within five to seven days; stop "
     "one agent if potassium exceeds 5.5 mmol/L."),
    ("OPIOID", "BENZODIAZEPINE", "SEDATION", "MAJOR", "RAPID", "EXCELLENT",
     "Avoid the combination. If both are required, use the lowest doses, supply naloxone, and monitor "
     "sedation and respiratory rate for the first 24 hours."),
    ("OPIOID", "Z_DRUG", "SEDATION", "MAJOR", "RAPID", "GOOD",
     "Avoid. Prefer non-pharmacological sleep measures while the opioid continues."),
    ("BENZODIAZEPINE", "Z_DRUG", "SEDATION", "MAJOR", "RAPID", "GOOD",
     "Duplicate sedative-hypnotic effect: stop one agent."),
    ("SEDATING", "OPIOID", "SEDATION", "MODERATE", "RAPID", "FAIR",
     "Additive central nervous system depression. Monitor sedation score and falls risk."),
    ("SEROTONERGIC", "SEROTONERGIC", "SEROTONIN", "MODERATE", "DELAYED", "FAIR",
     "Additive serotonergic load. Counsel the patient and observe against the Hunter serotonin toxicity "
     "criteria for the first 24 hours after each dose increase."),
    ("SSRI", "SNRI", "SEROTONIN", "MAJOR", "DELAYED", "GOOD",
     "Duplicate reuptake inhibition: cross-taper rather than co-prescribe."),
    ("SSRI", "TCA", "SEROTONIN", "MAJOR", "DELAYED", "GOOD",
     "Additive serotonergic load plus CYP2D6 inhibition of the tricyclic. Avoid, or reduce the tricyclic "
     "dose and measure a concentration."),
    ("TRIPTAN", "SSRI", "SEROTONIN", "MODERATE", "RAPID", "FAIR",
     "Usually tolerated. Counsel on serotonin toxicity symptoms after the first combined dose."),
    ("TRIPTAN", "SNRI", "SEROTONIN", "MODERATE", "RAPID", "FAIR",
     "Usually tolerated. Counsel on serotonin toxicity symptoms after the first combined dose."),
]

CROSS_REACTIVITY = {
    "PENICILLIN": [("CEPHALOSPORIN", 0.02, "Shared beta-lactam ring; the risk concentrates in agents with a "
                                           "similar R1 side chain."),
                   ("CARBAPENEM", 0.01, "Shared beta-lactam ring; cross-reactivity is around 1 per cent.")],
    "CEPHALOSPORIN": [("PENICILLIN", 0.02, "Shared beta-lactam ring and R1 side-chain similarity."),
                      ("CARBAPENEM", 0.01, "Shared beta-lactam ring.")],
    "CARBAPENEM": [("PENICILLIN", 0.01, "Shared beta-lactam ring."),
                   ("CEPHALOSPORIN", 0.01, "Shared beta-lactam ring.")],
    "SULFONAMIDE_ANTIBIOTIC": [("SULFONAMIDE_NONANTIBIOTIC", 0.0,
                                "Shared sulfonamide moiety only; the arylamine group that drives the "
                                "reaction is absent from non-antibiotic sulfonamides, so a true "
                                "immunological cross-reaction is not expected.")],
    "AROMATIC_ANTIEPILEPTIC": [("AROMATIC_ANTIEPILEPTIC", 0.5,
                                "Aromatic anticonvulsants share an arene oxide metabolite; cross-reactivity "
                                "is reported in 40 to 80 per cent of hypersensitivity cases.")],
    "NSAID": [("NSAID", 0.3, "Cyclo-oxygenase-1 inhibition is the shared trigger for pseudo-allergic "
                             "reactions across the class.")],
    "MACROLIDE": [("MACROLIDE", 0.3, "Structural similarity within the macrolide class.")],
    "FLUOROQUINOLONE": [("FLUOROQUINOLONE", 0.4, "Structural similarity within the fluoroquinolone class.")],
}

SEVERE_IMMUNE_REACTIONS = ("ANAPHYLAXIS", "ANGIOEDEMA", "SJS_TEN")
INTOLERANCE_REACTIONS = ("GI_INTOLERANCE", "HEADACHE")

UNITS = ["GENERAL_MEDICINE", "CARDIOLOGY", "RENAL", "ICU", "SURGERY", "GERIATRICS", "PAEDIATRICS", "EMERGENCY"]
UNIT_WARDS = {"GENERAL_MEDICINE": ["MED-3A", "MED-3B", "MED-4A"], "CARDIOLOGY": ["CAR-2A", "CAR-2B"],
              "RENAL": ["REN-5A", "REN-5B"], "ICU": ["ICU-1", "ICU-2"], "SURGERY": ["SUR-6A", "SUR-6B"],
              "GERIATRICS": ["GER-7A", "GER-7B"], "PAEDIATRICS": ["PAE-8A", "PAE-8B"],
              "EMERGENCY": ["EMD-OBS"]}
GIVEN_NAMES = ["Alina", "Bertram", "Caius", "Dilara", "Emeric", "Fenna", "Gorka", "Hilde", "Ivo", "Jorunn",
               "Kestrel", "Lumen", "Marek", "Nadiya", "Orsolya", "Pelle", "Quilla", "Rasmus", "Sable",
               "Tomasz", "Ulla", "Vesna", "Wilmot", "Xiomara", "Yannick", "Zofia"]
FAMILY_NAMES = ["Abendroth", "Blackmoor", "Carrasco", "Delacroix", "Ekwueme", "Falkenrath", "Gutierrez",
                "Haldorsen", "Ivanenko", "Jurkovic", "Kowalczyk", "Lindqvist", "Mbeki", "Nascimento",
                "Oyelaran", "Petrosyan", "Quintanilla", "Rasmussen", "Saarinen", "Tsvetkov", "Ueda",
                "Vukovic", "Westergaard", "Ximenes", "Yilmaz", "Zelenko"]
DIAGNOSES = ["HYPERTENSION", "TYPE_2_DIABETES", "ATRIAL_FIBRILLATION", "HEART_FAILURE", "COPD", "ASTHMA",
             "OSTEOARTHRITIS", "GOUT", "DEPRESSION", "EPILEPSY", "DEMENTIA", "CHRONIC_KIDNEY_DISEASE",
             "PNEUMONIA", "URINARY_TRACT_INFECTION", "CELLULITIS", "CIRRHOSIS", "TRANSPLANT_RECIPIENT",
             "ACUTE_MYOCARDIAL_INFARCTION", "SEPSIS", "CHRONIC_PAIN"]
INDICATIONS = ["community-acquired pneumonia", "urinary tract infection", "atrial fibrillation",
               "hypertension", "neuropathic pain", "post-operative pain", "major depressive disorder",
               "seizure prophylaxis", "nausea and vomiting", "gout flare", "cellulitis", "delirium",
               "heart failure", "hyperlipidaemia", "type 2 diabetes", "insomnia", "migraine",
               "fungal infection", "transplant immunosuppression", "hypokalaemia"]


# --------------------------------------------------------------------------- #
# Clinical arithmetic (mirrored by the service and by the tests)              #
# --------------------------------------------------------------------------- #
def devine_ibw(sex: str, height_cm: float) -> float:
    """Devine (1974) ideal body weight, floored at 30 kg for very short adults."""
    inches = height_cm / 2.54
    base = 45.5 if sex == "F" else 50.0
    return max(base + 2.3 * (inches - 60.0), 30.0)


def dosing_weight(sex: str, height_cm: float, weight_kg: float) -> tuple[float, float, str]:
    """Return (ideal body weight, dosing weight, basis) under the usual obesity rules."""
    ibw = devine_ibw(sex, height_cm)
    if weight_kg < ibw:
        return ibw, weight_kg, "ACTUAL_BODY_WEIGHT_UNDERWEIGHT"
    if weight_kg <= 1.25 * ibw:
        return ibw, ibw, "IDEAL_BODY_WEIGHT"
    return ibw, ibw + 0.4 * (weight_kg - ibw), "ADJUSTED_BODY_WEIGHT_OBESITY"


def cockcroft_gault(age_years: float, weight_kg: float, scr: float, sex: str) -> float:
    """Cockcroft-Gault (1976) creatinine clearance in mL/min."""
    return ((140.0 - age_years) * weight_kg * (0.85 if sex == "F" else 1.0)) / (72.0 * scr)


def ckd_epi_2021(scr: float, age_years: float, sex: str) -> float:
    """CKD-EPI 2021 race-free creatinine equation, mL/min/1.73 m^2."""
    kappa = 0.7 if sex == "F" else 0.9
    alpha = -0.241 if sex == "F" else -0.302
    ratio = scr / kappa
    return (142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200)
            * (0.9938 ** age_years) * (1.012 if sex == "F" else 1.0))


def schwartz_bedside(height_cm: float, scr: float) -> float:
    """Bedside Schwartz (2009) paediatric eGFR, mL/min/1.73 m^2."""
    return 0.413 * height_cm / scr


def bsa_du_bois(height_cm: float, weight_kg: float) -> float:
    """Du Bois and Du Bois (1916) body surface area in m^2."""
    return 0.007184 * (height_cm ** 0.725) * (weight_kg ** 0.425)


def dosing_clearance(patient: dict[str, Any], basis: str) -> float:
    """The clearance figure a drug's labelling uses, in mL/min."""
    age = patient["age_years"]
    scr = patient["serum_creatinine_mg_dl"]
    if patient["dialysis"]["on_dialysis"]:
        return 5.0
    if age < 18:
        return schwartz_bedside(patient["height_cm"], scr)
    if basis == "EGFR_ABSOLUTE":
        indexed = ckd_epi_2021(scr, age, patient["sex"])
        return indexed * bsa_du_bois(patient["height_cm"], patient["weight_kg"]) / 1.73
    _, dw, _ = dosing_weight(patient["sex"], patient["height_cm"], patient["weight_kg"])
    return cockcroft_gault(age, dw, scr, patient["sex"])


def renal_band_for(rule_set: str, clearance: float) -> tuple[float, str, float, float]:
    for band in RENAL_RULE_SETS[rule_set]:
        if clearance >= band[0]:
            return band
    return RENAL_RULE_SETS[rule_set][-1]


def snap_down(value: float, step: float) -> float:
    if value < step:
        return 0.0
    return round(int((value + 1e-9) / step) * step, 4)


def snap_up(value: float, step: float) -> float:
    return round(max(1, math.ceil((value - 1e-9) / step)) * step, 4)


def next_session(anchor: datetime, days: list[str], hour: int) -> datetime:
    wanted = {DAY_INDEX[d] for d in days}
    for ahead in range(0, 9):
        day = anchor + timedelta(days=ahead)
        if day.weekday() in wanted:
            candidate = day.replace(hour=hour, minute=0, second=0, microsecond=0)
            if candidate > anchor:
                return candidate
    return anchor + timedelta(days=1)


# --------------------------------------------------------------------------- #
# Formulary and interaction table construction                                #
# --------------------------------------------------------------------------- #
def build_formulary() -> list[dict[str, Any]]:
    out = []
    for index, spec in enumerate(FORMULARY_SPEC):
        fe = spec["fraction_excreted_unchanged"]
        tags = sorted(set(spec["tags"]) | {spec["drug_class"]})
        bands = [{"min_clearance_ml_min": b[0], "action": b[1], "dose_fraction": b[2],
                  "interval_multiplier": b[3], "note": BAND_NOTES[b[1]]}
                 for b in RENAL_RULE_SETS[spec["renal_set"]]]
        paed = None
        if spec["paed_mg_kg"] > 0:
            paed = {"mg_per_kg_per_dose": spec["paed_mg_kg"], "doses_per_day": spec["paed_freq"],
                    "max_dose_mg": spec["paed_max"], "min_age_years": 0.25}
        out.append({
            "drug_id": f"DRG-{index + 1:03d}",
            "generic_name": spec["generic_name"],
            "drug_class": spec["drug_class"],
            "routes": spec["routes"],
            "strengths_mg": spec["strengths_mg"],
            "renally_cleared": fe >= 0.30,
            "hepatically_cleared": fe < 0.30,
            "fraction_excreted_unchanged": fe,
            "renal_dose_basis": spec["renal_dose_basis"],
            "adult_dose": {"usual_dose_mg": spec["usual_dose_mg"],
                           "min_dose_mg": min(spec["strengths_mg"]),
                           "max_dose_mg": spec["max_daily_dose_mg"] / spec["frequency_per_day"],
                           "frequency_per_day": spec["frequency_per_day"],
                           "interval_hours": round(24.0 / spec["frequency_per_day"], 2)},
            "max_daily_dose_mg": spec["max_daily_dose_mg"],
            "paediatric": paed,
            "narrow_therapeutic_index": spec["narrow_therapeutic_index"],
            "qt_risk_tier": spec["qt_risk_tier"],
            "serotonergic_activity": spec["serotonergic_activity"],
            "anticholinergic_burden": spec["anticholinergic_burden"],
            "nephrotoxic": spec["nephrotoxic"],
            "protein_bound_fraction": spec["protein_bound_fraction"],
            "pregnancy": spec["pregnancy"],
            "lactation": spec["lactation"],
            "allergen_group": spec["allergen_group"],
            "renal_rule_set": spec["renal_set"],
            "renal_bands": bands,
            "dialysis": {"dialysable": spec["dialysable"],
                         "supplemental_fraction": spec["supplemental_fraction"],
                         "crrt_dose_fraction": spec["crrt_dose_fraction"],
                         "hd_timing": "AFTER_SESSION" if spec["dialysable"] else "ANY",
                         "note": ("Dialysed off during a session: give the dose after dialysis and add a "
                                  "supplemental dose." if spec["dialysable"] else
                                  "Not appreciably removed by dialysis; no supplemental dose needed.")},
            "tags": tags,
        })
    return out


def build_interactions(formulary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for entry in formulary:
        for tag in entry["tags"]:
            by_tag.setdefault(tag, []).append(entry)
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for tag_a, tag_b, mechanism, severity, onset, documentation, management in INTERACTION_RULES:
        for first in by_tag.get(tag_a, []):
            for second in by_tag.get(tag_b, []):
                if first["drug_id"] == second["drug_id"]:
                    continue
                key = tuple(sorted((first["drug_id"], second["drug_id"])))
                record = pairs.get(key)
                if record is None:
                    pairs[key] = {"drug_id_a": key[0], "drug_id_b": key[1], "mechanism": mechanism,
                                  "additional_mechanisms": [], "severity": severity, "onset": onset,
                                  "documentation": documentation, "management": management}
                    continue
                if SEVERITY_RANK[severity] > SEVERITY_RANK[record["severity"]]:
                    if record["mechanism"] != mechanism and record["mechanism"] not in record[
                            "additional_mechanisms"]:
                        record["additional_mechanisms"].append(record["mechanism"])
                    record.update({"mechanism": mechanism, "severity": severity, "onset": onset,
                                   "documentation": documentation, "management": management})
                elif mechanism != record["mechanism"] and mechanism not in record["additional_mechanisms"]:
                    record["additional_mechanisms"].append(mechanism)
    rows = []
    for index, key in enumerate(sorted(pairs)):
        record = pairs[key]
        record["interaction_id"] = f"INT-{index + 1:04d}"
        record["additional_mechanisms"] = sorted(record["additional_mechanisms"])
        rows.append(record)
    return rows


# --------------------------------------------------------------------------- #
# Patients                                                                    #
# --------------------------------------------------------------------------- #
def paediatric_size(rng: random.Random, age: float) -> tuple[float, float]:
    """Rough WHO-style growth: weight in kg and height in cm for a given age."""
    if age < 1:
        weight, height = 4.0 + 5.0 * age, 52.0 + 23.0 * age
    elif age < 10:
        weight, height = 9.0 + 2.3 * (age - 1), 75.0 + 6.6 * (age - 1)
    else:
        weight, height = 30.0 + 5.5 * (age - 10), 135.0 + 5.2 * (age - 10)
    return (round(max(3.2, weight * rng.uniform(0.88, 1.14)), 1),
            round(max(50.0, height * rng.uniform(0.95, 1.05)), 1))


def make_patient(rng: random.Random, index: int, anchor: datetime, archetype: str,
                 formulary: list[dict[str, Any]]) -> dict[str, Any]:
    sex = rng.choice(["M", "F"])
    pregnant = False
    trimester = None
    lactating = False
    dialysis = {"on_dialysis": False, "modality": None, "schedule_days": [], "session_hours": 0.0,
                "next_session_at": None}
    if archetype == "PAEDIATRIC":
        age = round(rng.uniform(0.5, 16.5), 1)
        weight, height = paediatric_size(rng, age)
        scr = round(rng.uniform(0.25, 0.75) * (0.4 + 0.05 * min(age, 16)), 2)
        scr = max(scr, 0.15)
        unit = "PAEDIATRICS"
    elif archetype == "ELDERLY_FEMALE":
        sex = "F"
        age = round(rng.uniform(68, 93), 1)
        weight = round(rng.uniform(44, 86), 1)
        height = round(rng.uniform(148, 170), 1)
        scr = round(rng.uniform(0.8, 2.1), 2)
        unit = rng.choice(["GERIATRICS", "GENERAL_MEDICINE", "CARDIOLOGY"])
    elif archetype == "DIALYSIS":
        age = round(rng.uniform(35, 84), 1)
        weight = round(rng.uniform(52, 102), 1)
        height = round(rng.uniform(152, 188), 1)
        scr = round(rng.uniform(5.5, 11.5), 2)
        unit = "RENAL"
        modality = rng.choices(["HD", "PD", "CRRT"], weights=[72, 18, 10], k=1)[0]
        if modality == "HD":
            days = rng.choice([["MON", "WED", "FRI"], ["TUE", "THU", "SAT"]])
            hour = rng.choice([7, 12, 17])
            dialysis = {"on_dialysis": True, "modality": "HD", "schedule_days": days, "session_hours": 4.0,
                        "next_session_at": iso_utc(next_session(anchor, days, hour))}
        elif modality == "PD":
            dialysis = {"on_dialysis": True, "modality": "PD",
                        "schedule_days": ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"],
                        "session_hours": 9.0, "next_session_at": iso_utc(next_session(
                            anchor, ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"], 22))}
        else:
            unit = "ICU"
            dialysis = {"on_dialysis": True, "modality": "CRRT", "schedule_days": [], "session_hours": 24.0,
                        "next_session_at": None}
    elif archetype == "IMPAIRED":
        age = round(rng.uniform(46, 90), 1)
        weight = round(rng.uniform(48, 115), 1)
        height = round(rng.uniform(150, 190), 1)
        scr = round(rng.uniform(1.7, 3.4), 2)
        unit = rng.choice(["RENAL", "GENERAL_MEDICINE", "GERIATRICS", "CARDIOLOGY"])
    elif archetype == "SEVERE":
        age = round(rng.uniform(52, 92), 1)
        weight = round(rng.uniform(46, 98), 1)
        height = round(rng.uniform(150, 186), 1)
        scr = round(rng.uniform(3.6, 6.8), 2)
        unit = rng.choice(["RENAL", "ICU", "GENERAL_MEDICINE"])
    else:
        age = round(rng.uniform(19, 72), 1)
        weight = round(rng.uniform(49, 138), 1)
        height = round(rng.uniform(150, 194), 1)
        scr = round(rng.uniform(0.55, 1.15), 2)
        unit = rng.choice(["GENERAL_MEDICINE", "SURGERY", "EMERGENCY", "CARDIOLOGY", "ICU"])
        if sex == "F" and 19 <= age <= 44 and rng.random() < 0.22:
            pregnant = True
            trimester = rng.randint(1, 3)
        elif sex == "F" and 19 <= age <= 44 and rng.random() < 0.12:
            lactating = True

    allergies = []
    allergy_pool = ["PENICILLIN", "CEPHALOSPORIN", "NSAID", "SULFONAMIDE_ANTIBIOTIC", "MACROLIDE",
                    "FLUOROQUINOLONE", "ACE_INHIBITOR", "AROMATIC_ANTIEPILEPTIC", "ALLOPURINOL"]
    for group in rng.sample(allergy_pool, k=rng.choices([0, 1, 2], weights=[52, 36, 12], k=1)[0]):
        reaction = rng.choices(["ANAPHYLAXIS", "ANGIOEDEMA", "SJS_TEN", "RASH", "GI_INTOLERANCE", "UNKNOWN"],
                               weights=[14, 7, 4, 38, 27, 10], k=1)[0]
        allergies.append({
            "allergen_group": group,
            "substance_label": group.replace("_", " ").lower(),
            "reaction_type": reaction,
            "reaction_description": {"ANAPHYLAXIS": "airway compromise and hypotension requiring adrenaline",
                                     "ANGIOEDEMA": "lip and tongue swelling",
                                     "SJS_TEN": "mucosal blistering with skin detachment",
                                     "RASH": "maculopapular rash on day 6 of the course",
                                     "GI_INTOLERANCE": "nausea and loose stools, no rash",
                                     "UNKNOWN": "childhood reaction, details not recorded"}[reaction],
            "recorded_year": rng.randint(1994, anchor.year),
        })
    diagnoses = rng.sample(DIAGNOSES, k=rng.randint(1, 5))
    if archetype in ("DIALYSIS", "SEVERE") and "CHRONIC_KIDNEY_DISEASE" not in diagnoses:
        diagnoses.append("CHRONIC_KIDNEY_DISEASE")
    if archetype == "PAEDIATRIC":
        diagnoses = rng.sample(["ASTHMA", "PNEUMONIA", "URINARY_TRACT_INFECTION", "EPILEPSY", "CELLULITIS"],
                               k=rng.randint(1, 2))
    child_pugh = None
    if "CIRRHOSIS" in diagnoses:
        child_pugh = rng.choices(["A", "B", "C"], weights=[45, 35, 20], k=1)[0]
    potassium = round(rng.uniform(3.1, 5.4) if archetype in ("DIALYSIS", "SEVERE", "IMPAIRED")
                      else rng.uniform(3.4, 4.9), 2)
    return {
        "patient_id": f"PT-{index + 1:05d}",
        "display_name": f"{rng.choice(GIVEN_NAMES)} {rng.choice(FAMILY_NAMES)}",
        "mrn": f"MRN-{rng.randint(1000000, 9999999)}",
        "unit": unit,
        "ward": rng.choice(UNIT_WARDS[unit]),
        "status": "DISCHARGED" if rng.random() < 0.06 else "ACTIVE",
        "age_years": age,
        "sex": sex,
        "weight_kg": weight,
        "height_cm": height,
        "serum_creatinine_mg_dl": scr,
        "creatinine_drawn_at": iso_utc(anchor - timedelta(hours=round(rng.uniform(2, 80), 1))),
        "albumin_g_dl": round(rng.uniform(2.1, 4.6), 2),
        "potassium_mmol_l": potassium,
        "liver": {"ast_u_l": rng.randint(12, 180), "alt_u_l": rng.randint(10, 190),
                  "bilirubin_mg_dl": round(rng.uniform(0.3, 4.5), 2), "inr": round(rng.uniform(0.9, 2.4), 2),
                  "child_pugh_class": child_pugh},
        "dialysis": dialysis,
        "pregnant": pregnant,
        "trimester": trimester,
        "lactating": lactating,
        "qtc_ms": rng.randint(380, 492),
        "allergies": allergies,
        "diagnoses": sorted(set(diagnoses)),
        "current_medications": [],
        "synthetic_archetype": archetype,
    }


def seed_medications(rng: random.Random, patient: dict[str, Any], formulary: list[dict[str, Any]],
                     anchor: datetime) -> None:
    """Give the patient a plausible, mostly safe baseline regimen."""
    paediatric = patient["age_years"] < 18
    pool = [d for d in formulary
            if (d["paediatric"] is not None or not paediatric)
            and not (patient["pregnant"] and d["pregnancy"] == "CONTRAINDICATED")
            and d["allergen_group"] not in {a["allergen_group"] for a in patient["allergies"]}]
    target = rng.choices([0, 1, 2, 3, 4, 5, 6, 7], weights=[6, 12, 18, 20, 16, 12, 9, 7], k=1)[0]
    if paediatric:
        target = min(target, 2)
    chosen_classes: set[str] = set()
    picks: list[dict[str, Any]] = []
    for candidate in rng.sample(pool, k=min(len(pool), target * 4)):
        if len(picks) >= target:
            break
        if candidate["drug_class"] in chosen_classes:
            continue
        clearance = dosing_clearance(patient, candidate["renal_dose_basis"])
        band = renal_band_for(candidate["renal_rule_set"], clearance)
        if band[1] == "CONTRAINDICATED":
            continue
        chosen_classes.add(candidate["drug_class"])
        picks.append(candidate)
    for candidate in picks:
        dose, freq = recommended_dose(candidate, patient)
        if dose <= 0:
            continue
        patient["current_medications"].append({
            "drug_id": candidate["drug_id"], "dose_mg": dose, "frequency_per_day": freq,
            "route": candidate["routes"][0],
            "started_on": (anchor - timedelta(days=rng.randint(2, 900))).date().isoformat()})


def recommended_dose(entry: dict[str, Any], patient: dict[str, Any]) -> tuple[float, int]:
    """The renally and age-appropriate starting dose, snapped to an available strength."""
    clearance = dosing_clearance(patient, entry["renal_dose_basis"])
    _, action, fraction, multiplier = renal_band_for(entry["renal_rule_set"], clearance)
    if action == "CONTRAINDICATED":
        return 0.0, 0
    step = min(entry["strengths_mg"])
    ceiling = entry["max_daily_dose_mg"] * fraction / multiplier
    if patient["age_years"] < 18 and entry["paediatric"] is not None:
        paed = entry["paediatric"]
        per_dose = min(paed["mg_per_kg_per_dose"] * patient["weight_kg"], paed["max_dose_mg"],
                       entry["adult_dose"]["usual_dose_mg"])
        freq = max(1, int(round(paed["doses_per_day"] / multiplier)))
        dose = snap_down(per_dose * fraction, step)
    else:
        freq = max(1, int(round(entry["adult_dose"]["frequency_per_day"] / multiplier)))
        dose = snap_down(entry["adult_dose"]["usual_dose_mg"] * fraction, step)
    ceiling = min(ceiling, entry["max_daily_dose_mg"])
    while dose > 0 and dose * freq > ceiling + 1e-9:
        dose = round(dose - step, 4)
    if dose < step:
        return 0.0, 0
    return round(dose, 4), freq


# --------------------------------------------------------------------------- #
# Conservative screening used only to label and verify the seeded scenarios   #
# --------------------------------------------------------------------------- #
class Index:
    """Lookups the scenario builders need."""

    def __init__(self, formulary: list[dict[str, Any]], interactions: list[dict[str, Any]]) -> None:
        self.formulary = formulary
        self.by_id = {d["drug_id"]: d for d in formulary}
        self.by_class: dict[str, list[dict[str, Any]]] = {}
        self.by_tag: dict[str, list[dict[str, Any]]] = {}
        for entry in formulary:
            self.by_class.setdefault(entry["drug_class"], []).append(entry)
            for tag in entry["tags"]:
                self.by_tag.setdefault(tag, []).append(entry)
        self.pair: dict[tuple[str, str], dict[str, Any]] = {}
        for row in interactions:
            self.pair[(row["drug_id_a"], row["drug_id_b"])] = row
            self.pair[(row["drug_id_b"], row["drug_id_a"])] = row
        self.by_severity: dict[str, list[dict[str, Any]]] = {}
        for row in interactions:
            self.by_severity.setdefault(row["severity"], []).append(row)

    def interaction(self, a: str, b: str) -> dict[str, Any] | None:
        return self.pair.get((a, b))


def allergy_groups(patient: dict[str, Any]) -> set[str]:
    direct = {a["allergen_group"] for a in patient["allergies"]}
    extended = set(direct)
    for group in direct:
        for other, _risk, _note in CROSS_REACTIVITY.get(group, []):
            extended.add(other)
    return extended


def conservative_flags(index: Index, patient: dict[str, Any], entry: dict[str, Any], dose: float,
                       freq: int) -> list[str]:
    """A deliberate over-approximation of the service's alerts: used to pick CLEAN orders."""
    flags = []
    if patient["dialysis"]["on_dialysis"]:
        flags.append("DIALYSIS")
    if patient["age_years"] < 18:
        flags.append("PAEDIATRIC")
    if patient["pregnant"] or patient["lactating"]:
        flags.append("PREGNANCY")
    if patient["liver"]["child_pugh_class"] == "C":
        flags.append("HEPATIC")
    if entry["narrow_therapeutic_index"]:
        flags.append("NTI")
    clearance = dosing_clearance(patient, entry["renal_dose_basis"])
    _, action, fraction, multiplier = renal_band_for(entry["renal_rule_set"], clearance)
    if action != "NO_CHANGE":
        flags.append("RENAL")
    if dose * freq > entry["max_daily_dose_mg"] + 1e-9:
        flags.append("MAX_DOSE")
    if entry["allergen_group"] and entry["allergen_group"] in allergy_groups(patient):
        flags.append("ALLERGY")
    meds = [index.by_id[m["drug_id"]] for m in patient["current_medications"]]
    if any(m["drug_id"] == entry["drug_id"] or m["drug_class"] == entry["drug_class"] for m in meds):
        flags.append("DUPLICATE")
    if any(index.interaction(entry["drug_id"], m["drug_id"]) for m in meds):
        flags.append("INTERACTION")
    if entry["qt_risk_tier"] != "NONE" and any(m["qt_risk_tier"] != "NONE" for m in meds):
        flags.append("QT")
    if entry["qt_risk_tier"] != "NONE" and (patient["potassium_mmol_l"] <= 3.5 or patient["qtc_ms"] >= 450
                                            or "HEART_FAILURE" in patient["diagnoses"]
                                            or "SEPSIS" in patient["diagnoses"]):
        flags.append("QT")
    if entry["serotonergic_activity"] > 0 and (
            entry["serotonergic_activity"] + sum(m["serotonergic_activity"] for m in meds)) >= 3:
        flags.append("SEROTONIN")
    if entry["anticholinergic_burden"] > 0 and (
            entry["anticholinergic_burden"] + sum(m["anticholinergic_burden"] for m in meds)) >= 3:
        flags.append("ACB")
    if entry["nephrotoxic"] and (1 + sum(1 for m in meds if m["nephrotoxic"])) >= 2:
        flags.append("NEPHRO")
    if entry["nephrotoxic"] and clearance < 30:
        flags.append("NEPHRO")
    tags = set(entry["tags"]) | {t for m in meds for t in m["tags"]}
    if {"TRIPLE_WHAMMY_RAAS", "TRIPLE_WHAMMY_DIURETIC", "TRIPLE_WHAMMY_NSAID"} <= tags:
        flags.append("TRIPLE_WHAMMY")
    if "POTASSIUM_RAISING" in entry["tags"] and patient["potassium_mmol_l"] >= 5.0:
        flags.append("POTASSIUM")
    if patient["albumin_g_dl"] < 3.0 and entry["protein_bound_fraction"] >= 0.90:
        flags.append("PROTEIN_BINDING")
    return flags


# --------------------------------------------------------------------------- #
# Order generation                                                            #
# --------------------------------------------------------------------------- #
SCENARIOS = ["RENAL_DOSE_EXCESS", "RENAL_CONTRAINDICATED", "MAX_DOSE_EXCEEDED", "DUPLICATE_THERAPY",
             "CONTRAINDICATED_INTERACTION", "MAJOR_INTERACTION", "QT_STACKING", "SEROTONIN_RISK",
             "ALLERGY_CROSS_REACTIVITY", "PAEDIATRIC_WEIGHT_DOSE", "DIALYSIS_TIMING",
             "ANTICHOLINERGIC_BURDEN"]


def ensure_med(index: Index, patient: dict[str, Any], entry: dict[str, Any], anchor: datetime) -> bool:
    if any(m["drug_id"] == entry["drug_id"] for m in patient["current_medications"]):
        return True
    dose, freq = recommended_dose(entry, patient)
    if dose <= 0:
        return False
    patient["current_medications"].append({
        "drug_id": entry["drug_id"], "dose_mg": dose, "frequency_per_day": freq,
        "route": entry["routes"][0], "started_on": (anchor - timedelta(days=30)).date().isoformat()})
    return True


def build_order(rng: random.Random, index: Index, pools: dict[str, list[dict[str, Any]]], scenario: str,
                anchor: datetime) -> tuple[dict[str, Any], dict[str, Any], float, int, datetime] | None:
    """Return (patient, drug, dose, frequency, first dose time) for one seeded scenario."""
    default_dose_time = anchor + timedelta(hours=rng.uniform(1, 20))
    if scenario == "RENAL_DOSE_EXCESS":
        for _ in range(140):
            patient = rng.choice(pools["IMPAIRED"] + pools["SEVERE"])
            entry = rng.choice(index.formulary)
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            _, action, fraction, multiplier = renal_band_for(entry["renal_rule_set"], clearance)
            if action not in ("DOSE_REDUCTION", "INTERVAL_EXTENSION"):
                continue
            step = min(entry["strengths_mg"])
            freq = entry["adult_dose"]["frequency_per_day"]
            dose = snap_down(entry["max_daily_dose_mg"] / freq, step)
            allowed = entry["max_daily_dose_mg"] * fraction / multiplier
            if dose <= 0 or dose * freq <= allowed + 1e-9 or dose * freq > entry["max_daily_dose_mg"] + 1e-9:
                continue
            return patient, entry, dose, freq, default_dose_time
        return None
    if scenario == "RENAL_CONTRAINDICATED":
        for _ in range(140):
            patient = rng.choice(pools["SEVERE"] + pools["DIALYSIS"])
            entry = rng.choice(index.formulary)
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] != "CONTRAINDICATED":
                continue
            freq = entry["adult_dose"]["frequency_per_day"]
            return patient, entry, entry["adult_dose"]["usual_dose_mg"], freq, default_dose_time
        return None
    if scenario == "MAX_DOSE_EXCEEDED":
        for _ in range(140):
            patient = rng.choice(pools["GENERAL"])
            entry = rng.choice(index.formulary)
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] != "NO_CHANGE":
                continue
            step = min(entry["strengths_mg"])
            freq = entry["adult_dose"]["frequency_per_day"]
            dose = snap_up(entry["max_daily_dose_mg"] * 1.5 / freq, step)
            if dose * freq <= entry["max_daily_dose_mg"] + 1e-9:
                continue
            return patient, entry, dose, freq, default_dose_time
        return None
    if scenario == "DUPLICATE_THERAPY":
        classes = [c for c, members in index.by_class.items() if len(members) >= 2]
        for _ in range(140):
            patient = rng.choice(pools["GENERAL"] + pools["ELDERLY_FEMALE"])
            members = index.by_class[rng.choice(classes)]
            first, second = rng.sample(members, k=2)
            clearance = dosing_clearance(patient, second["renal_dose_basis"])
            if renal_band_for(second["renal_rule_set"], clearance)[1] != "NO_CHANGE":
                continue
            if not ensure_med(index, patient, first, anchor):
                continue
            freq = second["adult_dose"]["frequency_per_day"]
            return patient, second, second["adult_dose"]["usual_dose_mg"], freq, default_dose_time
        return None
    if scenario in ("CONTRAINDICATED_INTERACTION", "MAJOR_INTERACTION"):
        wanted = "CONTRAINDICATED" if scenario == "CONTRAINDICATED_INTERACTION" else "MAJOR"
        rows = index.by_severity.get(wanted, [])
        for _ in range(200):
            row = rng.choice(rows)
            partner_id, new_id = (row["drug_id_a"], row["drug_id_b"]) if rng.random() < 0.5 else (
                row["drug_id_b"], row["drug_id_a"])
            partner, entry = index.by_id[partner_id], index.by_id[new_id]
            patient = rng.choice(pools["GENERAL"] + pools["ELDERLY_FEMALE"])
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] != "NO_CHANGE":
                continue
            if entry["allergen_group"] and entry["allergen_group"] in allergy_groups(patient):
                continue
            if not ensure_med(index, patient, partner, anchor):
                continue
            freq = entry["adult_dose"]["frequency_per_day"]
            return patient, entry, entry["adult_dose"]["usual_dose_mg"], freq, default_dose_time
        return None
    if scenario == "QT_STACKING":
        known = [d for d in index.by_tag.get("QT_KNOWN", []) if "ANTIARRHYTHMIC_QT" not in d["tags"]]
        for _ in range(140):
            patient = rng.choice(pools["ELDERLY_FEMALE"])
            partner, entry = rng.sample(known, k=2)
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] != "NO_CHANGE":
                continue
            if entry["allergen_group"] and entry["allergen_group"] in allergy_groups(patient):
                continue
            if not ensure_med(index, patient, partner, anchor):
                continue
            patient["potassium_mmol_l"] = 3.3
            patient["qtc_ms"] = max(patient["qtc_ms"], 462)
            if "HEART_FAILURE" not in patient["diagnoses"]:
                patient["diagnoses"] = sorted(patient["diagnoses"] + ["HEART_FAILURE"])
            freq = entry["adult_dose"]["frequency_per_day"]
            return patient, entry, entry["adult_dose"]["usual_dose_mg"], freq, default_dose_time
        return None
    if scenario == "SEROTONIN_RISK":
        strong = [d for d in index.formulary if d["serotonergic_activity"] == 2]
        light = [d for d in index.formulary if d["serotonergic_activity"] == 1]
        for _ in range(140):
            patient = rng.choice(pools["GENERAL"] + pools["ELDERLY_FEMALE"])
            first, second = rng.sample(strong, k=2)
            entry = rng.choice(light)
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] != "NO_CHANGE":
                continue
            if not ensure_med(index, patient, first, anchor) or not ensure_med(index, patient, second, anchor):
                continue
            freq = entry["adult_dose"]["frequency_per_day"]
            return patient, entry, entry["adult_dose"]["usual_dose_mg"], freq, default_dose_time
        return None
    if scenario == "ALLERGY_CROSS_REACTIVITY":
        cephalosporins = index.by_class["CEPHALOSPORIN"]
        for _ in range(140):
            patient = rng.choice(pools["GENERAL"] + pools["ELDERLY_FEMALE"])
            entry = rng.choice(cephalosporins)
            if any(a["allergen_group"] == "CEPHALOSPORIN" for a in patient["allergies"]):
                continue
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] != "NO_CHANGE":
                continue
            if not any(a["allergen_group"] == "PENICILLIN" for a in patient["allergies"]):
                patient["allergies"].append({
                    "allergen_group": "PENICILLIN", "substance_label": "penicillin",
                    "reaction_type": rng.choice(["RASH", "ANAPHYLAXIS", "GI_INTOLERANCE"]),
                    "reaction_description": "documented on a previous admission",
                    "recorded_year": rng.randint(1996, anchor.year)})
                patient["current_medications"] = [
                    m for m in patient["current_medications"]
                    if index.by_id[m["drug_id"]]["allergen_group"] != "PENICILLIN"]
            freq = entry["adult_dose"]["frequency_per_day"]
            return patient, entry, entry["adult_dose"]["usual_dose_mg"], freq, default_dose_time
        return None
    if scenario == "PAEDIATRIC_WEIGHT_DOSE":
        paed_drugs = [d for d in index.formulary if d["paediatric"] is not None]
        for _ in range(140):
            patient = rng.choice(pools["PAEDIATRIC"])
            entry = rng.choice(paed_drugs)
            if entry["allergen_group"] and entry["allergen_group"] in allergy_groups(patient):
                continue
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] != "NO_CHANGE":
                continue
            paed = entry["paediatric"]
            step = min(entry["strengths_mg"])
            proper = min(paed["mg_per_kg_per_dose"] * patient["weight_kg"], paed["max_dose_mg"])
            freq = paed["doses_per_day"]
            dose = snap_up(proper * 2.2, step)
            if dose * freq > entry["max_daily_dose_mg"] + 1e-9 or dose <= snap_down(proper, step) * 1.25:
                continue
            return patient, entry, dose, freq, default_dose_time
        return None
    if scenario == "DIALYSIS_TIMING":
        dialysable = [d for d in index.formulary if d["dialysis"]["dialysable"]]
        hd = [p for p in pools["DIALYSIS"] if p["dialysis"]["modality"] == "HD"]
        for _ in range(140):
            patient = rng.choice(hd)
            entry = rng.choice(dialysable)
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] == "CONTRAINDICATED":
                continue
            if entry["allergen_group"] and entry["allergen_group"] in allergy_groups(patient):
                continue
            dose, freq = recommended_dose(entry, patient)
            if dose <= 0:
                continue
            session = datetime.fromisoformat(patient["dialysis"]["next_session_at"].replace("Z", "+00:00"))
            return patient, entry, dose, freq, session - timedelta(hours=2)
        return None
    if scenario == "ANTICHOLINERGIC_BURDEN":
        heavy = [d for d in index.formulary if d["anticholinergic_burden"] >= 2]
        for _ in range(140):
            patient = rng.choice(pools["ELDERLY_FEMALE"])
            first, entry = rng.sample(heavy, k=2)
            if first["drug_class"] == entry["drug_class"]:
                continue
            clearance = dosing_clearance(patient, entry["renal_dose_basis"])
            if renal_band_for(entry["renal_rule_set"], clearance)[1] != "NO_CHANGE":
                continue
            if not ensure_med(index, patient, first, anchor):
                continue
            freq = entry["adult_dose"]["frequency_per_day"]
            return patient, entry, entry["adult_dose"]["usual_dose_mg"], freq, default_dose_time
        return None
    return None


def build_clean_order(rng: random.Random, index: Index, pools: dict[str, list[dict[str, Any]]],
                      anchor: datetime) -> tuple[dict[str, Any], dict[str, Any], float, int, datetime] | None:
    for _ in range(400):
        patient = rng.choice(pools["GENERAL"] + pools["ELDERLY_FEMALE"] + pools["IMPAIRED"])
        entry = rng.choice(index.formulary)
        freq = entry["adult_dose"]["frequency_per_day"]
        dose = entry["adult_dose"]["usual_dose_mg"]
        if conservative_flags(index, patient, entry, dose, freq):
            continue
        if datetime.fromisoformat(patient["creatinine_drawn_at"].replace("Z", "+00:00")) < anchor - timedelta(
                hours=48):
            continue
        return patient, entry, dose, freq, anchor + timedelta(hours=rng.uniform(1, 20))
    return None


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    formulary = build_formulary()
    interactions = build_interactions(formulary)
    index = Index(formulary, interactions)

    plan = ["PAEDIATRIC"] * 20 + ["ELDERLY_FEMALE"] * 26 + ["DIALYSIS"] * 14 + ["IMPAIRED"] * 24 \
        + ["SEVERE"] * 12 + ["GENERAL"] * (PATIENT_COUNT - 96)
    patients = [make_patient(rng, i, anchor, plan[i], formulary) for i in range(PATIENT_COUNT)]
    for patient in patients:
        seed_medications(rng, patient, formulary, anchor)
    pools: dict[str, list[dict[str, Any]]] = {}
    for patient in patients:
        pools.setdefault(patient["synthetic_archetype"], []).append(patient)
    for key in ("PAEDIATRIC", "ELDERLY_FEMALE", "DIALYSIS", "IMPAIRED", "SEVERE", "GENERAL"):
        pools.setdefault(key, [])

    per_scenario = max(1, int(count * 0.05))
    queue = [s for s in SCENARIOS for _ in range(per_scenario)]
    rng.shuffle(queue)

    drafts: list[tuple[str, dict[str, Any], dict[str, Any], float, int, datetime]] = []
    for scenario in queue:
        built = build_order(rng, index, pools, scenario, anchor)
        if built is None:
            continue
        drafts.append((scenario, *built))
    # CLEAN orders are drawn last, after every scenario has finished editing regimens.
    while len(drafts) < count:
        built = build_clean_order(rng, index, pools, anchor)
        if built is None:
            break
        drafts.append(("CLEAN", *built))
    while len(drafts) < count and drafts:
        drafts.append(drafts[rng.randrange(len(drafts))])
    rng.shuffle(drafts)

    orders = []
    for position, (scenario, patient, entry, dose, freq, first_dose) in enumerate(drafts[:count]):
        ordered_at = anchor - timedelta(minutes=rng.randint(5, 2880))
        acknowledged = rng.random() < 0.34
        orders.append({
            "order_id": f"ORD-{position + 1:05d}",
            "patient_id": patient["patient_id"],
            "drug_id": entry["drug_id"],
            "dose_mg": round(dose, 4),
            "frequency_per_day": freq,
            "route": entry["routes"][0],
            "indication": rng.choice(INDICATIONS),
            "duration_days": rng.choice([3, 5, 7, 10, 14, 30, 90]),
            "ordered_at": iso_utc(ordered_at),
            "first_dose_at": iso_utc(first_dose),
            "prescriber_id": f"PRS-{rng.randint(100, 399)}",
            "unit": patient["unit"],
            "ward": patient["ward"],
            "status": "ACTIVE" if rng.random() < 0.14 else "PENDING_VERIFICATION",
            "acknowledged": acknowledged,
            "acknowledged_by": f"PHM-{rng.randint(10, 59)}" if acknowledged else None,
            "override_reason": ("specialist team aware, benefit judged to outweigh the risk"
                                if acknowledged and rng.random() < 0.55 else None),
            "synthetic_scenario": scenario,
        })

    cross = [{"allergen_group": group,
              "cross_reactive_group": other,
              "expected_cross_reactivity_rate": rate,
              "note": note}
             for group, entries in sorted(CROSS_REACTIVITY.items()) for other, rate, note in entries]
    for patient in patients:
        patient.pop("synthetic_archetype", None)
    return {"formulary": formulary, "interactions": interactions, "cross_reactivity": cross,
            "patients": patients, "orders": orders}


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, dose sanity, renal band ordering."""
    drug_ids = set()
    for entry in body["formulary"]:
        if entry["drug_id"] in drug_ids:
            raise AssertionError(f"duplicate drug {entry['drug_id']}")
        drug_ids.add(entry["drug_id"])
        adult = entry["adult_dose"]
        if adult["usual_dose_mg"] <= 0 or entry["max_daily_dose_mg"] <= 0:
            raise AssertionError(f"{entry['drug_id']}: non-positive dose")
        if adult["usual_dose_mg"] * adult["frequency_per_day"] > entry["max_daily_dose_mg"] + 1e-9:
            raise AssertionError(f"{entry['drug_id']}: usual regimen exceeds the maximum daily dose")
        if min(entry["strengths_mg"]) <= 0:
            raise AssertionError(f"{entry['drug_id']}: non-positive strength")
        mins = [b["min_clearance_ml_min"] for b in entry["renal_bands"]]
        if mins != sorted(mins, reverse=True) or mins[-1] != 0.0:
            raise AssertionError(f"{entry['drug_id']}: renal bands are not a descending cover")
        if entry["paediatric"] and entry["paediatric"]["max_dose_mg"] <= 0:
            raise AssertionError(f"{entry['drug_id']}: paediatric ceiling missing")
    seen_pairs = set()
    for row in body["interactions"]:
        key = (row["drug_id_a"], row["drug_id_b"])
        if key in seen_pairs:
            raise AssertionError(f"duplicate interaction {key}")
        seen_pairs.add(key)
        if row["drug_id_a"] not in drug_ids or row["drug_id_b"] not in drug_ids:
            raise AssertionError(f"interaction {row['interaction_id']} references an unknown drug")
        if row["severity"] not in SEVERITY_RANK:
            raise AssertionError(f"interaction {row['interaction_id']}: bad severity")
    patient_ids = set()
    for patient in body["patients"]:
        if patient["patient_id"] in patient_ids:
            raise AssertionError(f"duplicate patient {patient['patient_id']}")
        patient_ids.add(patient["patient_id"])
        if patient["weight_kg"] <= 0 or patient["height_cm"] <= 0 or patient["serum_creatinine_mg_dl"] <= 0:
            raise AssertionError(f"{patient['patient_id']}: non-positive measurement")
        if len({m["drug_id"] for m in patient["current_medications"]}) != len(
                patient["current_medications"]):
            raise AssertionError(f"{patient['patient_id']}: the same drug is listed twice")
        for med in patient["current_medications"]:
            if med["drug_id"] not in drug_ids:
                raise AssertionError(f"{patient['patient_id']}: unknown medication {med['drug_id']}")
            if med["dose_mg"] <= 0 or med["frequency_per_day"] <= 0:
                raise AssertionError(f"{patient['patient_id']}: non-positive medication dose")
    order_ids = set()
    for order in body["orders"]:
        if order["order_id"] in order_ids:
            raise AssertionError(f"duplicate order {order['order_id']}")
        order_ids.add(order["order_id"])
        if order["patient_id"] not in patient_ids:
            raise AssertionError(f"{order['order_id']}: unknown patient")
        if order["drug_id"] not in drug_ids:
            raise AssertionError(f"{order['order_id']}: unknown drug")
        if order["dose_mg"] <= 0 or order["frequency_per_day"] <= 0:
            raise AssertionError(f"{order['order_id']}: non-positive dose")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "patient_prescriptions", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["orders"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "patient_count": len(body["patients"]), "formulary_size": len(body["formulary"]),
                         "interaction_pairs": len(body["interactions"]),
                         "dose_unit": "mg", "clearance_unit": "mL/min",
                         "egfr_unit": "mL/min/1.73 m^2",
                         "notes": "Fictional formulary, fictional interaction table and synthetic patients. "
                                  "Doses are milligrams. Not a clinical decision support system and not "
                                  "safe for patient care."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    for order in payload["orders"]:
        counts[order["synthetic_scenario"]] = counts.get(order["synthetic_scenario"], 0) + 1
    dialysis = sum(1 for p in payload["patients"] if p["dialysis"]["on_dialysis"])
    paeds = sum(1 for p in payload["patients"] if p["age_years"] < 18)
    meds = sum(len(p["current_medications"]) for p in payload["patients"])
    return [f"scenarios: {dict(sorted(counts.items()))}",
            f"formulary={len(payload['formulary'])} interactions={len(payload['interactions'])} "
            f"patients={len(payload['patients'])} on_dialysis={dialysis} paediatric={paeds}",
            f"current medications: {meds} ({meds / max(len(payload['patients']), 1):.1f} per patient)"]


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
