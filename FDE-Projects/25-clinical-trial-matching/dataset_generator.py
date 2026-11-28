#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``trial_prescreen.json`` for the Clinical Trial Patient Matching
service.

Sections
--------
* ``geo_areas``: 40 coarse residence areas (synthetic 3-digit-ZIP-level
  centroids around 8 US metros, plus rural areas 170-380 km from the nearest
  metro). Patients reference an area, never an address.
* ``trials``: 30 fictional trials (IDs ``NCT-FICT-0001`` to ``NCT-FICT-0030``,
  every record carries ``"fictional": true``): 20 oncology (NSCLC, breast,
  colorectal, prostate, ovarian, pancreatic and a phase 1 basket) and 10
  cardiometabolic (HFrEF, HFpEF, type 2 diabetes, obesity, CKD, atrial
  fibrillation, post-MI, MASH). Each has structured inclusion and exclusion
  criteria (ICD-10-CM prefix code sets, AJCC stage groups, ECOG, labs with
  absolute or x ULN thresholds and recency windows, CKD-EPI 2021 eGFR,
  biomarkers, lines of therapy, drug classes, washout, pregnancy), a
  recruitment target and 2-4 sites with remaining screening slots.
* ``patients``: 500 de-identified synthetic patients: age (top-coded at 90),
  sex, residence area and travel preference, ICD-10-CM diagnoses with onset
  dates, cancer stage, ECOG, dated labs (creatinine, ANC, platelets,
  hemoglobin, total bilirubin, ALT and AST with the reporting lab's ULN,
  HbA1c, LVEF, NT-proBNP, potassium, UACR), biomarkers (EGFR, ALK, KRAS,
  PD-L1 TPS, HER2, ER, BRCA, MSI), systemic therapies by line and setting,
  chronic medication classes, outside-records flag and pregnancy status.

Ground truth
------------
Each patient is first generated as a complete *true* clinical state. The
recorded chart is then degraded the way real EHR extracts are: labs drawn too
long ago (the old value drifts from the current one), labs never ordered,
biomarkers not tested, missing ECOG or stage, outside treatment lines not yet
received, unknown pregnancy status, and occasionally an exclusionary
condition that is true but not yet coded. ``synthetic_eligible_trials`` lists
the trials the patient is truly eligible for (all criteria evaluated on the
true state; site logistics and trial status are ignored), and
``synthetic_data_issues`` labels each degradation.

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
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "trial_prescreen.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 25_2026
SCHEMA_VERSION = "1.0.0"

METROS = [("CHI", "Chicago, IL", 41.88, -87.63), ("HOU", "Houston, TX", 29.76, -95.37),
          ("BOS", "Boston, MA", 42.36, -71.06), ("SEA", "Seattle, WA", 47.61, -122.33),
          ("ATL", "Atlanta, GA", 33.75, -84.39), ("DEN", "Denver, CO", 39.74, -104.99),
          ("PHX", "Phoenix, AZ", 33.45, -112.07), ("MSP", "Minneapolis, MN", 44.98, -93.27)]
INSTITUTIONS = {
    "CHI": ["Lakeshore Meridian Cancer Institute", "Prairie Bloom Clinical Research Center"],
    "HOU": ["Bayou Lantern Oncology Institute", "Gulfwind Heart and Metabolism Clinic"],
    "BOS": ["Harbor Lantern Trials Unit", "Old Colony Meridian Research Hospital"],
    "SEA": ["Emerald Sound Cancer Center", "Cascade Ridge Cardiometabolic Unit"],
    "ATL": ["Red Clay Lantern Oncology", "Peachtree Meridian Heart Institute"],
    "DEN": ["Front Range Meridian Cancer Center", "Mile High Lantern Research Clinic"],
    "PHX": ["Saguaro Meridian Oncology", "Desert Bloom Heart Clinic"],
    "MSP": ["North Star Lantern Cancer Institute", "Twin Rivers Meridian Research"],
}
SPONSORS = ["Aldervane Therapeutics", "Brightwater Biosciences", "Corvane Pharma", "Duskline Bio",
            "Everpine Cardiometabolic", "Fernhollow Oncology Group"]

UNITS = {"CREATININE": "mg/dL", "ANC": "10^9/L", "PLATELETS": "10^9/L", "HEMOGLOBIN": "g/dL",
         "BILIRUBIN_TOTAL": "mg/dL", "ALT": "U/L", "AST": "U/L", "HBA1C": "%", "LVEF": "%",
         "NT_PROBNP": "pg/mL", "POTASSIUM": "mmol/L", "UACR": "mg/g"}
LONG_WINDOW = {"HBA1C", "LVEF", "NT_PROBNP", "UACR"}

DX = {
    "C34.11": "Malignant neoplasm of upper lobe, right bronchus or lung",
    "C34.12": "Malignant neoplasm of upper lobe, left bronchus or lung",
    "C34.31": "Malignant neoplasm of lower lobe, right bronchus or lung",
    "C34.32": "Malignant neoplasm of lower lobe, left bronchus or lung",
    "C34.90": "Malignant neoplasm of unspecified part of unspecified bronchus or lung",
    "C50.911": "Malignant neoplasm of unspecified site of right female breast",
    "C50.912": "Malignant neoplasm of unspecified site of left female breast",
    "C50.411": "Malignant neoplasm of upper-outer quadrant of right female breast",
    "C50.921": "Malignant neoplasm of unspecified site of right male breast",
    "C18.0": "Malignant neoplasm of cecum", "C18.2": "Malignant neoplasm of ascending colon",
    "C18.7": "Malignant neoplasm of sigmoid colon", "C19": "Malignant neoplasm of rectosigmoid junction",
    "C20": "Malignant neoplasm of rectum", "C61": "Malignant neoplasm of prostate",
    "C56.1": "Malignant neoplasm of right ovary", "C56.2": "Malignant neoplasm of left ovary",
    "C56.9": "Malignant neoplasm of unspecified ovary", "C25.0": "Malignant neoplasm of head of pancreas",
    "C25.1": "Malignant neoplasm of body of pancreas", "C25.9": "Malignant neoplasm of pancreas, unspecified",
    "C78.7": "Secondary malignant neoplasm of liver and intrahepatic bile duct",
    "C79.31": "Secondary malignant neoplasm of brain", "C79.51": "Secondary malignant neoplasm of bone",
    "E11.9": "Type 2 diabetes mellitus without complications",
    "E11.65": "Type 2 diabetes mellitus with hyperglycemia",
    "E11.22": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
    "E10.9": "Type 1 diabetes mellitus without complications",
    "E66.9": "Obesity, unspecified", "E66.01": "Morbid (severe) obesity due to excess calories",
    "E78.5": "Hyperlipidemia, unspecified", "I10": "Essential (primary) hypertension",
    "I50.22": "Chronic systolic (congestive) heart failure",
    "I50.32": "Chronic diastolic (congestive) heart failure",
    "I50.42": "Chronic combined systolic (congestive) and diastolic (congestive) heart failure",
    "I25.10": "Atherosclerotic heart disease of native coronary artery without angina pectoris",
    "I21.4": "Non-ST elevation (NSTEMI) myocardial infarction",
    "I21.3": "ST elevation (STEMI) myocardial infarction of unspecified site",
    "I48.0": "Paroxysmal atrial fibrillation", "I48.91": "Unspecified atrial fibrillation",
    "I63.9": "Cerebral infarction, unspecified", "I70.0": "Atherosclerosis of aorta",
    "N18.31": "Chronic kidney disease, stage 3a", "N18.32": "Chronic kidney disease, stage 3b",
    "N18.4": "Chronic kidney disease, stage 4 (severe)",
    "J84.9": "Interstitial pulmonary disease, unspecified",
    "J44.9": "Chronic obstructive pulmonary disease, unspecified",
    "M06.9": "Rheumatoid arthritis, unspecified", "M32.9": "Systemic lupus erythematosus, unspecified",
    "K50.90": "Crohn's disease, unspecified, without complications",
    "K51.90": "Ulcerative colitis, unspecified, without complications", "L40.0": "Psoriasis vulgaris",
    "B18.1": "Chronic viral hepatitis B without delta-agent", "B18.2": "Chronic viral hepatitis C",
    "G40.909": "Epilepsy, unspecified, not intractable, without status epilepticus",
    "K85.90": "Acute pancreatitis without necrosis or infection, unspecified",
    "K74.60": "Unspecified cirrhosis of liver", "K75.81": "Nonalcoholic steatohepatitis (NASH)",
    "K92.2": "Gastrointestinal hemorrhage, unspecified", "Z94.0": "Kidney transplant status",
    "Z85.3": "Personal history of malignant neoplasm of breast",
    "Z85.46": "Personal history of malignant neoplasm of prostate",
}
AUTOIMMUNE = ["M05", "M06", "M32", "K50", "K51", "L40"]
CRC = ["C18", "C19", "C20"]
SOLID = ["C18", "C19", "C20", "C25", "C34", "C50", "C56", "C61"]
HER2_NEG = ["IHC_0", "IHC_1PLUS", "IHC_2PLUS_ISH_NEG"]
WEIGHTS = {"DIAGNOSIS": 3, "BIOMARKER": 3, "STAGE": 2, "PRIOR_LINES": 2, "PRIOR_DRUG_CLASS": 2}
ONCO_COHORTS = {"NSCLC": 120, "BREAST": 95, "CRC": 60, "PROSTATE": 40, "OVARIAN": 25, "PANCREAS": 20}
CM_COHORTS = {"HFREF": 26, "HFPEF": 16, "T2D_ASCVD": 22, "T2D_OBESITY": 18, "CKD_T2D": 18, "CKD_NONDM": 16,
              "AF": 14, "POST_MI": 12, "NASH": 11}
HIDDEN_CODES = {"NSCLC": ["J84.9", "C79.31"], "DEFAULT": ["C79.31", "M06.9", "B18.2"],
                "CM": ["M06.9", "B18.2", "J84.9"]}


# --------------------------------------------------------------------------- #
# Clinical formulas shared with the truth evaluator                           #
# --------------------------------------------------------------------------- #
def ckd_epi_2021(scr: float, age: int, sex: str) -> float:
    """CKD-EPI 2021 race-free creatinine equation (mL/min/1.73 m2)."""
    female = sex == "F"
    kappa, alpha = (0.7, -0.241) if female else (0.9, -0.302)
    ratio = scr / kappa
    return 142 * min(ratio, 1.0) ** alpha * max(ratio, 1.0) ** -1.200 * 0.9938 ** age * (1.012 if female else 1.0)


def creatinine_for(egfr: float, age: int, sex: str) -> float:
    """Invert the CKD-EPI 2021 equation by bisection (eGFR falls as creatinine rises)."""
    lo, hi = 0.2, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if ckd_epi_2021(mid, age, sex) > egfr:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 2)


def norm_code(code: str) -> str:
    return code.replace(".", "").upper()


def stage_ok(stage: str | None, allowed: list[str]) -> bool:
    if not stage:
        return False
    for a in allowed:
        main_a, sub_a = a.rstrip("ABC"), a[len(a.rstrip("ABC")):]
        main_s, sub_s = stage.rstrip("ABC"), stage[len(stage.rstrip("ABC")):]
        if main_a == main_s and (not sub_a or sub_a == sub_s):
            return True
    return False


# --------------------------------------------------------------------------- #
# Trials                                                                      #
# --------------------------------------------------------------------------- #
def crit(kind: str, ctype: str, text: str, **params: Any) -> dict[str, Any]:
    c = {"kind": kind, "type": ctype, "text": text}
    c.update(params)
    c.setdefault("weight", WEIGHTS.get(ctype, 1))
    return c


def inc(ctype: str, text: str, **params: Any) -> dict[str, Any]:
    return crit("INCLUSION", ctype, text, **params)


def exc(ctype: str, text: str, **params: Any) -> dict[str, Any]:
    return crit("EXCLUSION", ctype, text, **params)


def age_c(lo: int = 18, hi: int | None = None) -> dict[str, Any]:
    text = f"Age {lo} years or older" if hi is None else f"Age {lo} to {hi} years"
    return inc("AGE", text, min_value=lo, max_value=hi)


def dx_c(codes: list[str], text: str, population: bool = True, within_days: int | None = None,
         weight: int = 3) -> dict[str, Any]:
    return inc("DIAGNOSIS", text, codes=codes, population=population, within_days=within_days, weight=weight)


def no_dx(codes: list[str], text: str, within_days: int | None = None) -> dict[str, Any]:
    return exc("DIAGNOSIS_ABSENT", text, codes=codes, within_days=within_days)


def stage_c(stages: list[str], text: str) -> dict[str, Any]:
    return inc("STAGE", text, stages=stages)


def bio(name: str, text: str, results: list[str] | None = None, lo: float | None = None,
        kind: str = "INCLUSION") -> dict[str, Any]:
    return crit(kind, "BIOMARKER", text, biomarker=name, allowed_results=results, min_value=lo)


def lines(lo: int | None, hi: int | None, text: str) -> dict[str, Any]:
    return inc("PRIOR_LINES", text, min_value=lo, max_value=hi)


def has_class(classes: list[str], text: str, within_days: int | None = None) -> dict[str, Any]:
    return inc("PRIOR_DRUG_CLASS", text, drug_classes=classes, within_days=within_days)


def no_class(classes: list[str], text: str, within_days: int | None = None) -> dict[str, Any]:
    return exc("PRIOR_DRUG_CLASS_ABSENT", text, drug_classes=classes, within_days=within_days)


def ecog_c(mx: int) -> dict[str, Any]:
    return inc("ECOG", f"ECOG performance status 0-{mx} (assessed within 30 days)", max_value=mx, max_age_days=30)


def lab(analyte: str, text: str, lo: float | None = None, hi: float | None = None, uln: float | None = None,
        uln_lm: float | None = None, days: int = 28) -> dict[str, Any]:
    return inc("LAB", text, analyte=analyte, min_value=lo, max_value=hi, uln_multiple=uln,
               uln_multiple_liver_mets=uln_lm, max_age_days=days)


def egfr_c(lo: float | None, hi: float | None = None, days: int = 28) -> dict[str, Any]:
    if hi is None:
        text = f"eGFR >= {lo:g} mL/min/1.73 m2 (CKD-EPI 2021) within {days} days"
    else:
        text = f"eGFR {lo:g}-{hi:g} mL/min/1.73 m2 (CKD-EPI 2021) within {days} days"
    return inc("EGFR", text, min_value=lo, max_value=hi, max_age_days=days)


def heme(anc: float = 1.5, plt: float = 100, hgb: float = 9.0, days: int = 28) -> list[dict[str, Any]]:
    return [lab("ANC", f"ANC >= {anc:g} x 10^9/L within {days} days", lo=anc, days=days),
            lab("PLATELETS", f"Platelets >= {plt:g} x 10^9/L within {days} days", lo=plt, days=days),
            lab("HEMOGLOBIN", f"Hemoglobin >= {hgb:g} g/dL within {days} days", lo=hgb, days=days)]


def liver(bili: float = 1.5, alt: float = 2.5, alt_lm: float | None = 5.0) -> list[dict[str, Any]]:
    lm = f" (<= {alt_lm:g} x ULN with liver metastases)" if alt_lm else ""
    return [lab("BILIRUBIN_TOTAL", f"Total bilirubin <= {bili:g} x ULN within 28 days", uln=bili),
            lab("ALT", f"ALT <= {alt:g} x ULN{lm} within 28 days", uln=alt, uln_lm=alt_lm),
            lab("AST", f"AST <= {alt:g} x ULN{lm} within 28 days", uln=alt, uln_lm=alt_lm)]


def lvef_c(lo: float | None = None, hi: float | None = None, days: int = 90) -> dict[str, Any]:
    text = f"LVEF >= {lo:g} % within {days} days" if lo is not None else f"LVEF <= {hi:g} % within {days} days"
    return lab("LVEF", text, lo=lo, hi=hi, days=days)


def preg() -> dict[str, Any]:
    return exc("PREGNANCY", "Pregnant or breastfeeding")


MALIGNANCY_5Y = ("C", "Active malignancy diagnosed within the past 5 years", 1825)


def trial_specs() -> list[tuple]:
    nsclc = dx_c(["C34"], "Lung carcinoma (ICD-10-CM C34); non-small cell histology confirmed at screening")
    adv_lung = stage_c(["IIIB", "IIIC", "IV"], "Stage IIIB-IV (AJCC 8th edition), not amenable to curative therapy")
    breast = dx_c(["C50"], "Breast cancer (ICD-10-CM C50)")
    crc = dx_c(CRC, "Colorectal adenocarcinoma (ICD-10-CM C18-C20)")
    stage4 = stage_c(["IV"], "Stage IV (metastatic) disease")
    ild = no_dx(["J84"], "History of interstitial lung disease or pneumonitis")
    brain = no_dx(["C79.31"], "Known brain metastases")
    auto = no_dx(AUTOIMMUNE, "Active autoimmune disease requiring systemic therapy in the past 2 years")
    pd1 = no_class(["PD1_PDL1_INHIBITOR"], "Prior PD-1 or PD-L1 inhibitor")
    malig = no_dx([MALIGNANCY_5Y[0]], MALIGNANCY_5Y[1], within_days=MALIGNANCY_5Y[2])
    return [
        ("FX-0101 plus a third-generation EGFR TKI versus EGFR TKI alone in untreated EGFR-mutant advanced NSCLC",
         "PHASE_3", "ONCOLOGY", "RECRUITING",
         [age_c(), nsclc, adv_lung, bio("EGFR", "EGFR exon 19 deletion or exon 21 L858R mutation", ["EX19DEL", "L858R"]),
          lines(None, 0, "No prior systemic therapy for advanced disease"), ecog_c(1), *heme(), *liver(), egfr_c(45),
          ild, no_class(["EGFR_TKI"], "Prior EGFR tyrosine kinase inhibitor"), preg()]),
        ("FX-0202 in ALK-positive NSCLC after progression on an ALK inhibitor", "PHASE_2", "ONCOLOGY", "RECRUITING",
         [age_c(), nsclc, stage4, bio("ALK", "ALK rearrangement (FISH, IHC or NGS)", ["POSITIVE"]),
          has_class(["ALK_TKI"], "Progression on at least one ALK tyrosine kinase inhibitor"),
          lines(1, 2, "One or two prior lines for advanced disease"), ecog_c(2), *heme(),
          *liver(alt=3.0), egfr_c(30), preg()]),
        ("FX-0303 plus PD-1 inhibitor versus PD-1 inhibitor in PD-L1-high advanced NSCLC", "PHASE_3", "ONCOLOGY",
         "RECRUITING",
         [age_c(), nsclc, adv_lung, bio("PD_L1_TPS", "PD-L1 tumour proportion score >= 50 %", lo=50),
          bio("EGFR", "No sensitising EGFR mutation (EGFR negative)", ["NEGATIVE"]),
          bio("ALK", "No ALK rearrangement (ALK negative)", ["NEGATIVE"]),
          lines(None, 0, "No prior systemic therapy for advanced disease"), ecog_c(1), *heme(), *liver(), egfr_c(30),
          auto, ild, pd1, preg()]),
        ("FX-0404 in previously treated KRAS G12C-mutant NSCLC", "PHASE_2", "ONCOLOGY", "RECRUITING",
         [age_c(), nsclc, stage4, bio("KRAS", "KRAS G12C mutation", ["G12C"]),
          lines(1, 3, "One to three prior lines for advanced disease"),
          has_class(["PLATINUM"], "Prior platinum-based chemotherapy"), ecog_c(1), *heme(), *liver(), egfr_c(40),
          no_class(["KRAS_G12C_INHIBITOR"], "Prior KRAS G12C inhibitor"), brain, preg()]),
        ("FX-0505 first-in-human dose expansion in NSCLC after immunotherapy", "PHASE_1", "ONCOLOGY", "RECRUITING",
         [age_c(), nsclc, stage4, lines(1, 4, "One to four prior lines for advanced disease"),
          has_class(["PD1_PDL1_INHIBITOR"], "Progression on or after a PD-1 or PD-L1 inhibitor"),
          inc("WASHOUT", "At least 28 days since the last systemic anticancer therapy", min_value=28),
          ecog_c(1), *heme(), *liver(), egfr_c(50), lvef_c(50), ild, brain, preg()]),
        ("FX-0606 antibody-drug conjugate versus physician's choice in HER2-positive metastatic breast cancer",
         "PHASE_3", "ONCOLOGY", "RECRUITING",
         [age_c(), breast, stage4,
          bio("HER2", "HER2-positive (IHC 3+ or IHC 2+ with ISH amplification)", ["IHC_3PLUS", "IHC_2PLUS_ISH_POS"]),
          has_class(["HER2_ANTIBODY"], "Prior HER2-directed monoclonal antibody"),
          lines(1, 3, "One to three prior lines for metastatic disease"), lvef_c(50), ecog_c(1), *heme(), *liver(),
          egfr_c(30), no_class(["HER2_ADC"], "Prior HER2-directed antibody-drug conjugate"),
          no_dx(["I50"], "Symptomatic heart failure"), ild, preg()]),
        ("FX-0707 in HER2-low metastatic breast cancer", "PHASE_3", "ONCOLOGY", "RECRUITING",
         [age_c(), breast, stage4, bio("HER2", "HER2-low (IHC 1+, or IHC 2+ without ISH amplification)",
                                       ["IHC_1PLUS", "IHC_2PLUS_ISH_NEG"]),
          lines(1, 2, "One or two prior lines for metastatic disease"), lvef_c(50), ecog_c(1), *heme(), *liver(),
          egfr_c(30), no_class(["HER2_ADC"], "Prior HER2-directed antibody-drug conjugate"), ild, preg()]),
        ("FX-0808 PI3K-pathway inhibitor plus endocrine therapy after CDK4/6 inhibition in HR+/HER2- breast cancer",
         "PHASE_2", "ONCOLOGY", "RECRUITING",
         [age_c(), breast, stage4, bio("ER", "Oestrogen receptor positive", ["POSITIVE"]),
          bio("HER2", "HER2-negative (IHC 0, 1+, or 2+ without ISH amplification)", HER2_NEG),
          has_class(["CDK4_6_INHIBITOR"], "Progression on a CDK4/6 inhibitor"),
          lines(1, 2, "One or two prior lines for metastatic disease"),
          lab("HBA1C", "HbA1c <= 8.0 % within 90 days", hi=8.0, days=90), ecog_c(1), *heme(), *liver(), egfr_c(40),
          no_dx(["E10"], "Type 1 diabetes mellitus"), preg()]),
        ("FX-0909 PARP inhibitor in germline BRCA-mutated HER2-negative metastatic breast cancer", "PHASE_3",
         "ONCOLOGY", "RECRUITING",
         [age_c(), breast, stage4, bio("BRCA", "Deleterious germline BRCA1 or BRCA2 variant", ["BRCA1", "BRCA2"]),
          bio("HER2", "HER2-negative (IHC 0, 1+, or 2+ without ISH amplification)", HER2_NEG),
          lines(None, 2, "No more than two prior lines for metastatic disease"), ecog_c(1), *heme(hgb=10.0),
          egfr_c(50), no_class(["PARP_INHIBITOR"], "Prior PARP inhibitor"), preg()]),
        ("FX-1010 in platinum-sensitive recurrent ovarian cancer", "PHASE_2", "ONCOLOGY", "RECRUITING",
         [age_c(), dx_c(["C56"], "Epithelial ovarian cancer (ICD-10-CM C56)"),
          stage_c(["III", "IV"], "FIGO/AJCC stage III-IV at diagnosis"),
          has_class(["PLATINUM"], "Prior platinum-based chemotherapy"),
          lines(1, 3, "One to three prior lines"), ecog_c(1), *heme(hgb=10.0), *liver(), egfr_c(40), brain, preg()]),
        ("FX-1111 plus PD-1 inhibitor in untreated MSI-H/dMMR metastatic colorectal cancer", "PHASE_3", "ONCOLOGY",
         "RECRUITING",
         [age_c(), crc, stage4, bio("MSI", "Microsatellite instability-high or mismatch-repair deficient", ["MSI_H"]),
          lines(None, 0, "No prior systemic therapy for metastatic disease"), ecog_c(1), *heme(), *liver(),
          egfr_c(30), auto, pd1, preg()]),
        ("FX-1212 in refractory microsatellite-stable metastatic colorectal cancer", "PHASE_2", "ONCOLOGY",
         "RECRUITING",
         [age_c(), crc, stage4, bio("MSI", "Microsatellite stable", ["MSS"]),
          lines(2, 5, "Two to five prior lines for metastatic disease"),
          has_class(["FLUOROPYRIMIDINE"], "Prior fluoropyrimidine"),
          has_class(["PLATINUM"], "Prior oxaliplatin (platinum)"),
          has_class(["TOPOISOMERASE_I_INHIBITOR"], "Prior irinotecan (topoisomerase I inhibitor)"),
          ecog_c(1), *heme(plt=75), *liver(alt=3.0), egfr_c(30), brain, preg()]),
        ("FX-1313 in KRAS G12C-mutant metastatic colorectal cancer", "PHASE_2", "ONCOLOGY", "RECRUITING",
         [age_c(), crc, stage4, bio("KRAS", "KRAS G12C mutation", ["G12C"]),
          lines(1, 3, "One to three prior lines for metastatic disease"), ecog_c(1), *heme(), *liver(), egfr_c(40),
          no_class(["KRAS_G12C_INHIBITOR"], "Prior KRAS G12C inhibitor"), preg()]),
        ("FX-1414 in metastatic castration-resistant prostate cancer after an androgen-receptor pathway inhibitor",
         "PHASE_3", "ONCOLOGY", "RECRUITING",
         [age_c(), inc("SEX", "Male", sexes=["M"]), dx_c(["C61"], "Prostate adenocarcinoma (ICD-10-CM C61)"), stage4,
          has_class(["AR_PATHWAY_INHIBITOR"], "Progression on an androgen-receptor pathway inhibitor"),
          lines(1, 2, "One or two prior lines for metastatic disease"), ecog_c(2), *heme(), *liver(), egfr_c(30),
          no_dx(["G40"], "History of seizure disorder"),
          no_dx(["I21"], "Myocardial infarction within 6 months", within_days=180)]),
        ("FX-1515 PARP inhibitor in BRCA-mutated metastatic castration-resistant prostate cancer", "PHASE_2",
         "ONCOLOGY", "RECRUITING",
         [age_c(), inc("SEX", "Male", sexes=["M"]), dx_c(["C61"], "Prostate adenocarcinoma (ICD-10-CM C61)"), stage4,
          bio("BRCA", "BRCA1 or BRCA2 alteration", ["BRCA1", "BRCA2"]),
          has_class(["AR_PATHWAY_INHIBITOR"], "Prior androgen-receptor pathway inhibitor"),
          lines(1, 3, "One to three prior lines for metastatic disease"), ecog_c(1), *heme(), egfr_c(40),
          no_class(["PARP_INHIBITOR"], "Prior PARP inhibitor")]),
        ("FX-1616 plus chemotherapy in untreated metastatic pancreatic adenocarcinoma", "PHASE_2", "ONCOLOGY",
         "RECRUITING",
         [age_c(), dx_c(["C25"], "Pancreatic adenocarcinoma (ICD-10-CM C25)"), stage4,
          lines(None, 0, "No prior systemic therapy for metastatic disease"), ecog_c(1), *heme(), *liver(),
          egfr_c(50), no_dx(["I21"], "Myocardial infarction within 6 months", within_days=180), preg()]),
        ("FX-1717 first-in-human basket study in advanced solid tumours", "PHASE_1", "ONCOLOGY", "RECRUITING",
         [age_c(), dx_c(SOLID, "Advanced solid tumour (lung, breast, colorectal, pancreatic, ovarian, prostate)"),
          stage4, lines(2, None, "At least two prior lines for metastatic disease"),
          inc("WASHOUT", "At least 28 days since the last systemic anticancer therapy", min_value=28),
          ecog_c(1), *heme(), *liver(), egfr_c(60), lvef_c(50), brain, no_dx(["I50"], "Heart failure"), preg()]),
        ("FX-1818 consolidation after chemoradiation in unresectable stage III NSCLC", "PHASE_3", "ONCOLOGY",
         "RECRUITING",
         [age_c(), nsclc, stage_c(["III"], "Unresectable stage III disease"),
          has_class(["PLATINUM"], "Platinum-based chemoradiation completed within 90 days", within_days=90),
          lines(None, 0, "No systemic therapy for metastatic disease"), ecog_c(1), *heme(), *liver(), egfr_c(45),
          pd1, ild, auto, preg()]),
        ("FX-1919 adjuvant oral SERD in early HR+/HER2- breast cancer", "PHASE_3", "ONCOLOGY", "RECRUITING",
         [age_c(), breast, stage_c(["I", "II", "IIIA"], "Stage I-IIIA (early) breast cancer"),
          bio("ER", "Oestrogen receptor positive", ["POSITIVE"]),
          bio("HER2", "HER2-negative (IHC 0, 1+, or 2+ without ISH amplification)", HER2_NEG),
          lines(None, 0, "No therapy for metastatic disease"), ecog_c(1), *heme(hgb=10.0),
          *liver(alt_lm=None), egfr_c(45), no_class(["CDK4_6_INHIBITOR"], "Prior CDK4/6 inhibitor"),
          no_dx(["B18.1", "B18.2"], "Chronic hepatitis B or C"), preg()]),
        ("FX-2020 folate-receptor ADC in platinum-resistant ovarian cancer", "PHASE_2", "ONCOLOGY", "SUSPENDED",
         [age_c(), dx_c(["C56"], "Epithelial ovarian cancer (ICD-10-CM C56)"),
          stage_c(["III", "IV"], "FIGO/AJCC stage III-IV at diagnosis"),
          has_class(["PLATINUM"], "Prior platinum-based chemotherapy"), lines(1, 4, "One to four prior lines"),
          ecog_c(1), *heme(), *liver(), egfr_c(30), ild, preg()]),
        ("FX-2121 in chronic heart failure with reduced ejection fraction", "PHASE_3", "CARDIOMETABOLIC",
         "RECRUITING",
         [age_c(), dx_c(["I50.2", "I50.4"], "Chronic heart failure with reduced ejection fraction (I50.2x, I50.4x)"),
          lvef_c(hi=40, days=180), lab("NT_PROBNP", "NT-proBNP >= 600 pg/mL within 90 days", lo=600, days=90),
          egfr_c(25, days=90), lab("POTASSIUM", "Potassium <= 5.0 mmol/L within 30 days", hi=5.0, days=30),
          malig, no_dx(["I21"], "Myocardial infarction within 90 days", within_days=90),
          no_dx(["I63"], "Stroke within 90 days", within_days=90), preg()]),
        ("FX-2222 in heart failure with preserved ejection fraction", "PHASE_3", "CARDIOMETABOLIC", "RECRUITING",
         [age_c(40), dx_c(["I50.3"], "Chronic heart failure with preserved ejection fraction (I50.3x)"),
          lvef_c(50, days=180), lab("NT_PROBNP", "NT-proBNP >= 300 pg/mL within 90 days", lo=300, days=90),
          egfr_c(20, days=90), malig, no_dx(["I21"], "Myocardial infarction within 90 days", within_days=90),
          preg()]),
        ("FX-2323 cardiovascular outcomes trial in type 2 diabetes with established ASCVD", "PHASE_3",
         "CARDIOMETABOLIC", "RECRUITING",
         [age_c(40), dx_c(["E11"], "Type 2 diabetes mellitus (E11)"),
          dx_c(["I21", "I25", "I63", "I70"], "Established atherosclerotic cardiovascular disease",
               population=False, weight=2),
          lab("HBA1C", "HbA1c 7.0-10.5 % within 90 days", lo=7.0, hi=10.5, days=90), egfr_c(30, days=90),
          no_dx(["E10"], "Type 1 diabetes mellitus"),
          no_class(["GLP1_RA"], "GLP-1 receptor agonist within 90 days", within_days=90), malig, preg()]),
        ("FX-2424 weekly incretin agonist in obesity with type 2 diabetes", "PHASE_2", "CARDIOMETABOLIC",
         "RECRUITING",
         [age_c(18, 75), dx_c(["E11"], "Type 2 diabetes mellitus (E11)"), dx_c(["E66"], "Obesity (E66)"),
          lab("HBA1C", "HbA1c 7.0-10.0 % within 90 days", lo=7.0, hi=10.0, days=90), egfr_c(30, days=90),
          no_class(["GLP1_RA"], "GLP-1 receptor agonist within 90 days", within_days=90),
          no_dx(["K85"], "History of pancreatitis"),
          no_dx(["C73", "Z85.85"], "Personal history of thyroid carcinoma"), no_dx(["E10"], "Type 1 diabetes"),
          preg()]),
        ("FX-2525 non-steroidal MRA in CKD with type 2 diabetes", "PHASE_3", "CARDIOMETABOLIC", "RECRUITING",
         [age_c(), dx_c(["E11"], "Type 2 diabetes mellitus (E11)"),
          dx_c(["N18.3", "N18.4"], "Chronic kidney disease stage 3-4 (N18.3x, N18.4)"),
          egfr_c(25, 75, days=90), lab("UACR", "UACR >= 200 mg/g within 90 days", lo=200, days=90),
          lab("POTASSIUM", "Potassium <= 4.8 mmol/L within 30 days", hi=4.8, days=30),
          has_class(["RAAS_INHIBITOR"], "On an ACE inhibitor or ARB (active within 30 days)", within_days=30),
          no_dx(["I50.2"], "Heart failure with reduced ejection fraction"),
          no_dx(["Z94.0"], "Kidney transplant recipient"), preg()]),
        ("FX-2626 in non-diabetic proteinuric chronic kidney disease", "PHASE_2", "CARDIOMETABOLIC", "RECRUITING",
         [age_c(18, 80), dx_c(["N18.3", "N18.4"], "Chronic kidney disease stage 3-4 (N18.3x, N18.4)"),
          egfr_c(20, 60, days=90), lab("UACR", "UACR >= 300 mg/g within 90 days", lo=300, days=90),
          lab("POTASSIUM", "Potassium <= 5.0 mmol/L within 30 days", hi=5.0, days=30),
          no_dx(["E10", "E11"], "Diabetes mellitus (type 1 or 2)"), no_dx(["Z94.0"], "Kidney transplant recipient"),
          preg()]),
        ("FX-2727 factor XI inhibitor for stroke prevention in atrial fibrillation", "PHASE_3", "CARDIOMETABOLIC",
         "RECRUITING",
         [age_c(55), dx_c(["I48"], "Atrial fibrillation (I48)"), egfr_c(15, days=90), *heme(anc=1.0, hgb=10.0, days=90)[1:],
          no_dx(["K92.2"], "Gastrointestinal bleeding within 6 months", within_days=180),
          no_dx(["I63"], "Ischaemic stroke within 30 days", within_days=30), preg()]),
        ("FX-2828 anti-inflammatory therapy after acute myocardial infarction", "PHASE_2", "CARDIOMETABOLIC",
         "RECRUITING",
         [age_c(18, 85), dx_c(["I21"], "Acute myocardial infarction within 90 days", within_days=90),
          lvef_c(hi=45, days=90), egfr_c(30, days=90), malig, preg()]),
        ("FX-2929 in MASH (NASH) with fibrosis", "PHASE_3", "CARDIOMETABOLIC", "RECRUITING",
         [age_c(18, 75), dx_c(["K75.81"], "Nonalcoholic steatohepatitis (K75.81)"),
          lab("ALT", "ALT <= 5 x ULN within 90 days", uln=5.0, days=90),
          lab("PLATELETS", "Platelets >= 150 x 10^9/L within 90 days", lo=150, days=90),
          lab("HBA1C", "HbA1c <= 9.5 % within 90 days", hi=9.5, days=90),
          no_dx(["K74"], "Cirrhosis"), no_dx(["B18"], "Chronic viral hepatitis"), preg()]),
        ("FX-3030 cardioprotection during anthracycline or HER2-directed breast cancer therapy", "PHASE_2",
         "CARDIOMETABOLIC", "RECRUITING",
         [age_c(), breast, lvef_c(50, days=90),
          has_class(["ANTHRACYCLINE", "HER2_ANTIBODY"], "Anthracycline or HER2-directed antibody within 12 months",
                    within_days=365),
          egfr_c(30), no_dx(["I50"], "Heart failure"), preg()]),
    ]


def build_trials(rng: random.Random, institutions: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    trials = []
    all_sites = [s for group in institutions.values() for s in group]
    for n, (title, phase, area, status, criteria) in enumerate(trial_specs(), start=1):
        trial_id = f"NCT-FICT-{n:04d}"
        inc_n = exc_n = 0
        for c in criteria:
            if c["kind"] == "INCLUSION":
                inc_n += 1
                c["criterion_id"] = f"I{inc_n}"
            else:
                exc_n += 1
                c["criterion_id"] = f"E{exc_n}"
        pool = [s for s in all_sites if (s["focus"] == area) or rng.random() < 0.25]
        chosen = rng.sample(pool, k=min(len(pool), rng.randint(2, 4)))
        sites = []
        for s in sorted(chosen, key=lambda x: x["site_id"]):
            total = rng.randint(3, 12)
            roll = rng.random()
            remaining = 0 if roll < 0.10 else (1 if roll < 0.22 else rng.randint(1, total))
            sites.append({"site_id": s["site_id"], "name": s["name"], "city": s["city"], "lat": s["lat"],
                          "lon": s["lon"], "status": "CLOSED" if rng.random() < 0.08 else "OPEN",
                          "slots_total": total, "slots_remaining": remaining})
        target = {"PHASE_1": rng.randint(30, 60), "PHASE_2": rng.randint(80, 220), "PHASE_3": rng.randint(300, 900)}[phase]
        trials.append({
            "trial_id": trial_id, "fictional": True, "title": title, "phase": phase, "therapeutic_area": area,
            "sponsor": SPONSORS[(n * 7) % len(SPONSORS)], "status": status, "recruitment_target": target,
            "enrolled": int(target * rng.uniform(0.1, 0.85)), "sites": sites,
            "criteria": [{k: v for k, v in c.items() if v is not None} for c in criteria],
        })
    return trials


# --------------------------------------------------------------------------- #
# Patients: true clinical state                                               #
# --------------------------------------------------------------------------- #
def lognorm(rng: random.Random, median: float, sigma: float) -> float:
    return median * math.exp(rng.gauss(0, sigma))


def clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def pick(rng: random.Random, weighted: dict[str, float]) -> str:
    return rng.choices(list(weighted), weights=list(weighted.values()), k=1)[0]


def therapy(cls: str, setting: str, line: int | None, start: date, end: date | None) -> dict[str, Any]:
    return {"drug_class": cls, "setting": setting, "line": line, "start_date": start, "end_date": end}


def metastatic_lines(rng: random.Random, as_of: date, regimens: list[list[str]], n: int) -> list[dict[str, Any]]:
    """Lay out n treatment lines back from as_of; the most recent may be ongoing."""
    out: list[dict[str, Any]] = []
    cursor = as_of
    ongoing = rng.random() < 0.45
    for k in range(n, 0, -1):
        if k == n and ongoing:
            end = None
            start = cursor - timedelta(days=rng.randint(30, 300))
        else:
            end = cursor - timedelta(days=rng.randint(10, 120) if k == n else rng.randint(7, 45))
            start = end - timedelta(days=rng.randint(60, 420))
        for cls in regimens[min(k, len(regimens)) - 1]:
            out.append(therapy(cls, "METASTATIC", k, start, end))
        cursor = start
    return out


def onco_state(rng: random.Random, cohort: str, as_of: date) -> dict[str, Any]:
    t: dict[str, Any] = {"cohort": cohort, "dx": [], "bio": {}, "therapies": [], "liver_mets": False}
    if cohort == "NSCLC":
        t["sex"] = "M" if rng.random() < 0.5 else "F"
        age = rng.gauss(67, 9)
        primary = rng.choice(["C34.11", "C34.12", "C34.31", "C34.32", "C34.90"])
        stage = pick(rng, {"IIB": 7, "IIIA": 8, "IIIB": 10, "IIIC": 5, "IVA": 35, "IVB": 35})
        driver = pick(rng, {"EX19DEL": 9, "L858R": 7, "EX20INS": 2, "ALK": 8, "G12C": 13, "NONE": 61})
        t["bio"]["EGFR"] = (driver if driver in ("EX19DEL", "L858R", "EX20INS") else "NEGATIVE", None)
        t["bio"]["ALK"] = ("POSITIVE" if driver == "ALK" else "NEGATIVE", None)
        t["bio"]["KRAS"] = ("G12C" if driver == "G12C" else pick(rng, {"WILDTYPE": 70, "G12V": 15, "G12D": 15}), None)
        tps = rng.choice([0, 0, 0, rng.randint(1, 49), rng.randint(1, 49), rng.randint(50, 100), rng.randint(50, 100)])
        t["bio"]["PD_L1_TPS"] = ("REPORTED", float(tps))
        if driver in ("EX19DEL", "L858R"):
            regimens = [["EGFR_TKI"], ["PLATINUM", "ANTIFOLATE"], ["TAXANE"], ["PD1_PDL1_INHIBITOR"]]
        elif driver == "ALK":
            regimens = [["ALK_TKI"], ["ALK_TKI"], ["PLATINUM", "ANTIFOLATE"], ["TAXANE"]]
        else:
            third = ["KRAS_G12C_INHIBITOR"] if driver == "G12C" and rng.random() < 0.5 else ["GEMCITABINE"]
            regimens = [["PLATINUM", "PD1_PDL1_INHIBITOR"], ["TAXANE", "ANTI_VEGF"], third, ["TOPOISOMERASE_I_INHIBITOR"]]
        if stage.startswith("III") or stage == "IIB":
            n_lines = 0 if rng.random() < 0.85 else 1
            crt_end = as_of - timedelta(days=rng.randint(15, 260))
            if stage != "IIB" or rng.random() < 0.5:
                t["therapies"].append(therapy("PLATINUM", "CHEMORADIATION", None, crt_end - timedelta(days=45), crt_end))
                if rng.random() < 0.4:
                    t["therapies"].append(therapy("PD1_PDL1_INHIBITOR", "MAINTENANCE", None,
                                                  crt_end + timedelta(days=14), None))
        else:
            n_lines = pick(rng, {"0": 32, "1": 30, "2": 20, "3": 11, "4": 7})
            n_lines = int(n_lines)
        if n_lines:
            t["therapies"] += metastatic_lines(rng, as_of, regimens, n_lines)
        if rng.random() < 0.3:
            t["dx"].append(("J44.9", as_of - timedelta(days=rng.randint(800, 5000))))
        if rng.random() < 0.03:
            t["dx"].append(("J84.9", as_of - timedelta(days=rng.randint(200, 3000))))
        if stage.startswith("IV") and rng.random() < 0.12:
            t["dx"].append(("C79.31", as_of - timedelta(days=rng.randint(20, 400))))
        if stage.startswith("IV") and rng.random() < 0.15:
            t["dx"].append(("C78.7", as_of - timedelta(days=rng.randint(20, 400))))
    elif cohort == "BREAST":
        t["sex"] = "F" if rng.random() < 0.99 else "M"
        age = rng.gauss(58, 12)
        primary = "C50.921" if t["sex"] == "M" else rng.choice(["C50.911", "C50.912", "C50.411"])
        stage = pick(rng, {"IA": 10, "IIA": 12, "IIB": 10, "IIIA": 8, "IV": 60})
        subtype = pick(rng, {"HR_POS": 62, "HER2_POS": 22, "TNBC": 16})
        if subtype == "HR_POS":
            t["bio"]["ER"] = ("POSITIVE", None)
            t["bio"]["HER2"] = (pick(rng, {"IHC_0": 40, "IHC_1PLUS": 35, "IHC_2PLUS_ISH_NEG": 25}), None)
            regimens = [["CDK4_6_INHIBITOR", "AROMATASE_INHIBITOR"], ["SERD"], ["FLUOROPYRIMIDINE"], ["TAXANE"]]
        elif subtype == "HER2_POS":
            t["bio"]["ER"] = ("POSITIVE" if rng.random() < 0.5 else "NEGATIVE", None)
            t["bio"]["HER2"] = ("IHC_3PLUS" if rng.random() < 0.8 else "IHC_2PLUS_ISH_POS", None)
            regimens = [["HER2_ANTIBODY", "TAXANE"], ["HER2_ADC"], ["HER2_TKI", "FLUOROPYRIMIDINE"], ["ANTHRACYCLINE"]]
        else:
            t["bio"]["ER"] = ("NEGATIVE", None)
            t["bio"]["HER2"] = ("IHC_0" if rng.random() < 0.6 else "IHC_1PLUS", None)
            regimens = [["TAXANE", "PD1_PDL1_INHIBITOR"], ["TROP2_ADC"], ["FLUOROPYRIMIDINE"], ["PLATINUM"]]
        t["bio"]["BRCA"] = (pick(rng, {"BRCA1": 5, "BRCA2": 5, "NEGATIVE": 90}) if subtype != "TNBC"
                            else pick(rng, {"BRCA1": 15, "BRCA2": 5, "NEGATIVE": 80}), None)
        if stage == "IV":
            n_lines = int(pick(rng, {"0": 25, "1": 32, "2": 22, "3": 13, "4": 8}))
            if n_lines:
                t["therapies"] += metastatic_lines(rng, as_of, regimens, n_lines)
            if rng.random() < 0.15:
                t["dx"].append(("C78.7", as_of - timedelta(days=rng.randint(20, 400))))
            if rng.random() < 0.4:
                t["dx"].append(("C79.51", as_of - timedelta(days=rng.randint(20, 600))))
        else:
            start = as_of - timedelta(days=rng.randint(30, 420))
            if subtype != "HR_POS" or rng.random() < 0.5:
                t["therapies"].append(therapy("ANTHRACYCLINE", "ADJUVANT", None, start, start + timedelta(days=84)))
                t["therapies"].append(therapy("TAXANE", "ADJUVANT", None, start + timedelta(days=84),
                                              start + timedelta(days=168)))
            if subtype == "HER2_POS":
                t["therapies"].append(therapy("HER2_ANTIBODY", "ADJUVANT", None, start, None))
            if subtype == "HR_POS" and rng.random() < 0.7:
                t["therapies"].append(therapy("AROMATASE_INHIBITOR", "ADJUVANT", None, start + timedelta(days=170), None))
            t["therapies"] = [th for th in t["therapies"] if th["start_date"] <= as_of]
            for th in t["therapies"]:
                if th["end_date"] is not None and th["end_date"] > as_of:
                    th["end_date"] = None
    elif cohort == "CRC":
        t["sex"] = "M" if rng.random() < 0.55 else "F"
        age = rng.gauss(64, 11)
        primary = rng.choice(["C18.0", "C18.2", "C18.7", "C19", "C20"])
        stage = pick(rng, {"IIIB": 10, "IIIC": 8, "IVA": 30, "IVB": 30, "IVC": 22})
        msi = "MSI_H" if rng.random() < 0.10 else "MSS"
        t["bio"]["MSI"] = (msi, None)
        t["bio"]["KRAS"] = (pick(rng, {"G12C": 5, "G12D": 15, "G12V": 10, "OTHER": 15, "WILDTYPE": 55}), None)
        regimens = [["FLUOROPYRIMIDINE", "PLATINUM", "ANTI_VEGF"],
                    ["FLUOROPYRIMIDINE", "TOPOISOMERASE_I_INHIBITOR", "ANTI_VEGF"],
                    ["KRAS_G12C_INHIBITOR"] if t["bio"]["KRAS"][0] == "G12C" and rng.random() < 0.5 else ["FLUOROPYRIMIDINE"],
                    ["MULTIKINASE_INHIBITOR"]]
        if msi == "MSI_H" and rng.random() < 0.6:
            regimens[0] = ["PD1_PDL1_INHIBITOR"]
        line_weights = {"0": 45, "1": 25, "2": 15, "3": 10, "4": 5} if msi == "MSI_H" else \
            {"0": 25, "1": 25, "2": 25, "3": 15, "4": 10}
        n_lines = int(pick(rng, line_weights)) if stage.startswith("IV") else 0
        if n_lines:
            t["therapies"] += metastatic_lines(rng, as_of, regimens, n_lines)
        if not stage.startswith("IV"):
            end = as_of - timedelta(days=rng.randint(20, 300))
            t["therapies"].append(therapy("FLUOROPYRIMIDINE", "ADJUVANT", None, end - timedelta(days=170), end))
            t["therapies"].append(therapy("PLATINUM", "ADJUVANT", None, end - timedelta(days=170), end))
        if stage.startswith("IV") and rng.random() < 0.45:
            t["dx"].append(("C78.7", as_of - timedelta(days=rng.randint(20, 400))))
    elif cohort == "PROSTATE":
        t["sex"] = "M"
        age = rng.gauss(71, 8)
        primary = "C61"
        stage = pick(rng, {"IVA": 30, "IVB": 70})
        t["bio"]["BRCA"] = (pick(rng, {"BRCA2": 11, "BRCA1": 3, "NEGATIVE": 86}), None)
        brca = t["bio"]["BRCA"][0] != "NEGATIVE"
        regimens = [["AR_PATHWAY_INHIBITOR"], ["TAXANE"], ["PARP_INHIBITOR"] if brca else ["TAXANE"],
                    ["RADIOLIGAND"]]
        n_lines = int(pick(rng, {"0": 18, "1": 34, "2": 26, "3": 14, "4": 8}))
        t["therapies"].append(therapy("ADT", "METASTATIC", None, as_of - timedelta(days=rng.randint(400, 2000)), None))
        if n_lines:
            t["therapies"] += metastatic_lines(rng, as_of, regimens, n_lines)
        if rng.random() < 0.03:
            t["dx"].append(("G40.909", as_of - timedelta(days=rng.randint(1000, 9000))))
        t["dx"].append(("C79.51", as_of - timedelta(days=rng.randint(30, 900))))
    elif cohort == "OVARIAN":
        t["sex"] = "F"
        age = rng.gauss(62, 10)
        primary = rng.choice(["C56.1", "C56.2", "C56.9"])
        stage = pick(rng, {"IIIC": 40, "IVA": 25, "IVB": 35})
        t["bio"]["BRCA"] = (pick(rng, {"BRCA1": 10, "BRCA2": 6, "NEGATIVE": 84}), None)
        first = ["PLATINUM", "TAXANE"] + (["PARP_INHIBITOR"] if rng.random() < (0.7 if t["bio"]["BRCA"][0] != "NEGATIVE" else 0.25) else [])
        regimens = [first, ["PLATINUM", "ANTI_VEGF"], ["ANTHRACYCLINE"], ["TOPOISOMERASE_I_INHIBITOR"]]
        n_lines = int(pick(rng, {"1": 40, "2": 30, "3": 18, "4": 12}))
        t["therapies"] += metastatic_lines(rng, as_of, regimens, n_lines)
    else:  # PANCREAS
        t["sex"] = "M" if rng.random() < 0.52 else "F"
        age = rng.gauss(68, 9)
        primary = rng.choice(["C25.0", "C25.1", "C25.9"])
        stage = pick(rng, {"III": 25, "IV": 75})
        t["bio"]["KRAS"] = (pick(rng, {"G12D": 45, "G12V": 32, "G12C": 2, "OTHER": 13, "WILDTYPE": 8}), None)
        t["bio"]["BRCA"] = (pick(rng, {"BRCA1": 2, "BRCA2": 4, "NEGATIVE": 94}), None)
        regimens = [["FLUOROPYRIMIDINE", "PLATINUM", "TOPOISOMERASE_I_INHIBITOR"] if rng.random() < 0.55
                    else ["GEMCITABINE", "TAXANE"], ["FLUOROPYRIMIDINE", "TOPOISOMERASE_I_INHIBITOR"], ["GEMCITABINE"]]
        n_lines = int(pick(rng, {"0": 40, "1": 38, "2": 22})) if stage == "IV" else 0
        if n_lines:
            t["therapies"] += metastatic_lines(rng, as_of, regimens, n_lines)
        if stage == "IV" and rng.random() < 0.5:
            t["dx"].append(("C78.7", as_of - timedelta(days=rng.randint(20, 300))))
    t["age"] = int(clip(age, 28, 95))
    t["stage"] = stage
    earliest = min([th["start_date"] for th in t["therapies"]] + [as_of - timedelta(days=rng.randint(40, 200))])
    t["dx"].insert(0, (primary, earliest - timedelta(days=rng.randint(10, 60))))
    t["ecog"] = int(pick(rng, {"0": 30, "1": 45, "2": 18, "3": 7}))
    # Comorbidities.
    for code, p in (("I10", 0.35), ("E11.9", 0.15), ("E78.5", 0.3), ("N18.31", 0.06), ("I48.91", 0.05),
                    ("I50.22", 0.03), ("B18.1", 0.01), ("B18.2", 0.01), ("I21.4", 0.02)):
        if rng.random() < p:
            t["dx"].append((code, as_of - timedelta(days=rng.randint(60 if code == "I21.4" else 365, 6000))))
    if rng.random() < 0.05:
        t["dx"].append((rng.choice(["M06.9", "M32.9", "K50.90", "K51.90", "L40.0"]),
                        as_of - timedelta(days=rng.randint(400, 7000))))
    if any(c.startswith("E11") for c, _ in t["dx"]):
        t["therapies"].append(therapy("METFORMIN", "CHRONIC", None, as_of - timedelta(days=rng.randint(200, 3000)), None))
    t["liver_mets"] = any(c == "C78.7" for c, _ in t["dx"])
    return t


def cm_state(rng: random.Random, cohort: str, as_of: date) -> dict[str, Any]:
    t: dict[str, Any] = {"cohort": cohort, "dx": [], "bio": {}, "therapies": [], "stage": None, "ecog": None,
                         "liver_mets": False}

    def add(code: str, lo: int = 365, hi: int = 5000) -> None:
        t["dx"].append((code, as_of - timedelta(days=rng.randint(lo, hi))))

    def meds(classes: list[tuple[str, float]]) -> None:
        for cls, p in classes:
            if rng.random() < p:
                t["therapies"].append(therapy(cls, "CHRONIC", None, as_of - timedelta(days=rng.randint(60, 3000)), None))

    male_p, age_mu = 0.55, 66
    if cohort == "HFREF":
        male_p, age_mu = 0.7, 67
        add(rng.choice(["I50.22", "I50.22", "I50.42"]), 120, 3000)
        for code, p in (("I10", 0.6), ("E11.9", 0.35), ("N18.31", 0.25), ("I48.91", 0.25), ("I25.10", 0.5)):
            if rng.random() < p:
                add(code)
        meds([("BETA_BLOCKER", 0.9), ("ARNI", 0.5), ("MRA", 0.6), ("SGLT2_INHIBITOR", 0.5)])
    elif cohort == "HFPEF":
        male_p, age_mu = 0.45, 72
        add("I50.32", 120, 3000)
        for code, p in (("I10", 0.85), ("E66.9", 0.5), ("E11.9", 0.4), ("I48.91", 0.3)):
            if rng.random() < p:
                add(code)
        meds([("SGLT2_INHIBITOR", 0.4), ("RAAS_INHIBITOR", 0.6)])
    elif cohort == "T2D_ASCVD":
        add(rng.choice(["E11.9", "E11.65"]), 700, 7000)
        if rng.random() < 0.85:
            add(rng.choice(["I25.10", "I25.10", "I63.9", "I70.0"]), 200, 4000)
        add("E78.5")
        meds([("METFORMIN", 0.85), ("SGLT2_INHIBITOR", 0.35), ("GLP1_RA", 0.25), ("INSULIN", 0.2), ("STATIN", 0.9)])
    elif cohort == "T2D_OBESITY":
        age_mu = 56
        add(rng.choice(["E11.9", "E11.65"]), 400, 6000)
        add(rng.choice(["E66.9", "E66.01"]), 400, 6000)
        if rng.random() < 0.04:
            add("K85.90", 300, 3000)
        meds([("METFORMIN", 0.85), ("GLP1_RA", 0.3), ("SGLT2_INHIBITOR", 0.25)])
    elif cohort == "CKD_T2D":
        add("E11.22", 700, 6000)
        add(rng.choice(["N18.31", "N18.32", "N18.4"]), 200, 3000)
        if rng.random() < 0.1:
            add("I50.22", 200, 3000)
        if rng.random() < 0.04:
            add("Z94.0", 400, 3000)
        meds([("RAAS_INHIBITOR", 0.85), ("METFORMIN", 0.5), ("SGLT2_INHIBITOR", 0.4)])
    elif cohort == "CKD_NONDM":
        age_mu = 60
        add(rng.choice(["N18.31", "N18.32", "N18.4"]), 200, 3000)
        add("I10")
        if rng.random() < 0.06:
            add("Z94.0", 400, 3000)
        meds([("RAAS_INHIBITOR", 0.8)])
    elif cohort == "AF":
        age_mu = 74
        add(rng.choice(["I48.0", "I48.91"]), 100, 4000)
        if rng.random() < 0.06:
            add("I63.9", 5, 60)
        if rng.random() < 0.07:
            add("K92.2", 20, 170)
        if rng.random() < 0.5:
            add("I10")
        meds([("ANTICOAGULANT_DOAC", 0.7), ("BETA_BLOCKER", 0.6)])
    elif cohort == "POST_MI":
        male_p, age_mu = 0.72, 63
        add(rng.choice(["I21.4", "I21.3"]), 8, 140)
        add("I25.10", 8, 140)
        meds([("STATIN", 0.95), ("BETA_BLOCKER", 0.85), ("P2Y12_INHIBITOR", 0.9)])
    else:  # NASH
        age_mu = 54
        add("K75.81", 200, 3000)
        if rng.random() < 0.5:
            add("E11.9")
        if rng.random() < 0.15:
            add("K74.60", 100, 2000)
        if rng.random() < 0.04:
            add("B18.2", 400, 4000)
        if rng.random() < 0.5:
            add("E66.9")
    if rng.random() < 0.05:
        add(rng.choice(["Z85.3", "Z85.46"]), 2500, 6000)
    if cohort != "POST_MI" and rng.random() < 0.08:
        add("I21.4", 30, 900)
    t["sex"] = "M" if rng.random() < male_p else "F"
    if t["sex"] == "F":
        t["dx"] = [(c if c != "Z85.46" else "Z85.3", d) for c, d in t["dx"]]
    t["age"] = int(clip(rng.gauss(age_mu, 10), 30, 95))
    return t


def true_labs(rng: random.Random, t: dict[str, Any]) -> dict[str, tuple[float, float | None]]:
    onco = t["cohort"] in ONCO_COHORTS
    cohort = t["cohort"]
    diabetic = any(c.startswith("E11") for c, _ in t["dx"])
    ckd = any(c.startswith("N18") for c, _ in t["dx"])
    age, sex = min(t["age"], 90), t["sex"]
    if cohort in ("CKD_T2D", "CKD_NONDM") or ckd:
        target = rng.uniform(16, 70)
    elif cohort in ("HFREF", "HFPEF"):
        target = clip(rng.gauss(58, 18), 15, 110)
    else:
        target = clip(rng.gauss(90 - 0.45 * (age - 50), 16), 25, 125)
    labs: dict[str, tuple[float, float | None]] = {"CREATININE": (creatinine_for(target, age, sex), None)}
    labs["ANC"] = (round(clip(lognorm(rng, 4.0 if onco else 4.3, 0.6 if onco else 0.35), 0.2, 20), 2), None)
    labs["PLATELETS"] = (float(int(clip(rng.gauss(240 if onco else 245, 80 if onco else 60), 20, 700))), None)
    if cohort == "NASH":
        labs["PLATELETS"] = (float(int(clip(rng.gauss(205, 55), 60, 450))), None)
    labs["HEMOGLOBIN"] = (round(clip(rng.gauss(11.8 if onco else 13.2, 1.7 if onco else 1.5), 6.5, 17.5), 1), None)
    lm = 1.8 if t["liver_mets"] else 1.0
    bili_uln = rng.choice([1.0, 1.2])
    labs["BILIRUBIN_TOTAL"] = (round(clip(lognorm(rng, 0.6 * lm, 0.45), 0.1, 12), 1), bili_uln)
    alt_uln = float(rng.choice([33, 40, 45, 55]))
    ast_uln = float(rng.choice([32, 40, 48]))
    alt_med = 75 if cohort == "NASH" else 24 * lm
    labs["ALT"] = (float(int(clip(lognorm(rng, alt_med, 0.6), 5, 900))), alt_uln)
    labs["AST"] = (float(int(clip(lognorm(rng, alt_med * 0.95, 0.6), 5, 900))), ast_uln)
    labs["HBA1C"] = (round(clip(rng.gauss(8.1, 1.3), 6.0, 13.5), 1) if diabetic
                     else round(clip(rng.gauss(5.5, 0.35), 4.5, 6.4), 1), None)
    if cohort == "HFREF":
        lvef = rng.randint(15, 40)
    elif cohort == "HFPEF":
        lvef = rng.randint(50, 68)
    elif cohort == "POST_MI":
        lvef = rng.randint(30, 60)
    elif any(th["drug_class"] in ("ANTHRACYCLINE", "HER2_ANTIBODY") for th in t["therapies"]):
        lvef = int(clip(rng.gauss(57, 6), 38, 72))
    else:
        lvef = int(clip(rng.gauss(60, 5), 42, 75))
    labs["LVEF"] = (float(lvef), None)
    bnp_med = {"HFREF": 1500, "HFPEF": 650, "AF": 600, "POST_MI": 500}.get(cohort, 120)
    labs["NT_PROBNP"] = (float(int(clip(lognorm(rng, bnp_med, 0.8), 10, 35000))), None)
    labs["POTASSIUM"] = (round(clip(rng.gauss(4.7 if ckd else 4.4, 0.45 if ckd else 0.4), 3.0, 6.2), 1), None)
    uacr_med = 450 if cohort in ("CKD_T2D", "CKD_NONDM") else (40 if diabetic else 12)
    labs["UACR"] = (float(int(clip(lognorm(rng, uacr_med, 1.0), 2, 6000))), None)
    return labs


# --------------------------------------------------------------------------- #
# Truth evaluator (complete, current information)                             #
# --------------------------------------------------------------------------- #
def truth_criterion(t: dict[str, Any], c: dict[str, Any], as_of: date) -> bool:
    ty = c["type"]
    lo, hi = c.get("min_value"), c.get("max_value")

    def within(v: float) -> bool:
        return (lo is None or v >= lo) and (hi is None or v <= hi)

    if ty == "AGE":
        return within(min(t["age"], 90))
    if ty == "SEX":
        return t["sex"] in c["sexes"]
    if ty in ("DIAGNOSIS", "DIAGNOSIS_ABSENT"):
        hit = any(norm_code(code).startswith(norm_code(p)) and
                  (c.get("within_days") is None or (as_of - onset).days <= c["within_days"])
                  for code, onset in t["dx"] for p in c["codes"])
        return hit if ty == "DIAGNOSIS" else not hit
    if ty == "STAGE":
        return stage_ok(t["stage"], c["stages"])
    if ty == "ECOG":
        return t["ecog"] is not None and t["ecog"] <= hi
    if ty == "LAB":
        value, uln = t["labs"][c["analyte"]]
        if c.get("uln_multiple") is not None:
            mult = c["uln_multiple"]
            if t["liver_mets"] and c.get("uln_multiple_liver_mets") is not None:
                mult = c["uln_multiple_liver_mets"]
            if value > mult * uln:
                return False
        return within(value)
    if ty == "EGFR":
        return within(ckd_epi_2021(t["labs"]["CREATININE"][0], min(t["age"], 90), t["sex"]))
    if ty == "BIOMARKER":
        b = t["bio"].get(c["biomarker"])
        if b is None:
            return False
        result, value = b
        if c.get("allowed_results") and result not in c["allowed_results"]:
            return False
        if lo is not None or hi is not None:
            return value is not None and within(value)
        return True
    if ty == "PRIOR_LINES":
        return within(len({th["line"] for th in t["therapies"] if th["setting"] == "METASTATIC" and th["line"]}))
    if ty in ("PRIOR_DRUG_CLASS", "PRIOR_DRUG_CLASS_ABSENT"):
        wd = c.get("within_days")
        hit = any(th["drug_class"] in c["drug_classes"] and
                  (wd is None or th["end_date"] is None or (as_of - th["end_date"]).days <= wd)
                  for th in t["therapies"] if th["start_date"] <= as_of)
        return hit if ty == "PRIOR_DRUG_CLASS" else not hit
    if ty == "WASHOUT":
        systemic = [th for th in t["therapies"] if th["setting"] != "CHRONIC" and th["drug_class"] != "ADT"]
        if not systemic:
            return True
        if any(th["end_date"] is None for th in systemic):
            return False
        return (as_of - max(th["end_date"] for th in systemic)).days >= lo
    if ty == "PREGNANCY":
        return t["pregnancy"] not in ("PREGNANT", "LACTATING")
    raise ValueError(f"unknown criterion type {ty}")


def truly_eligible(t: dict[str, Any], trial: dict[str, Any], as_of: date) -> bool:
    return all(truth_criterion(t, c, as_of) for c in trial["criteria"])


# --------------------------------------------------------------------------- #
# Recorded chart (degraded)                                                   #
# --------------------------------------------------------------------------- #
def order_probability(t: dict[str, Any], analyte: str) -> float:
    onco = t["cohort"] in ONCO_COHORTS
    cohort = t["cohort"]
    diabetic = any(c.startswith("E11") for c, _ in t["dx"])
    ckd = any(c.startswith("N18") for c, _ in t["dx"])
    heart = cohort in ("HFREF", "HFPEF", "POST_MI", "AF")
    if onco:
        table = {"CREATININE": 0.97, "ANC": 0.95, "PLATELETS": 0.95, "HEMOGLOBIN": 0.95, "BILIRUBIN_TOTAL": 0.93,
                 "ALT": 0.93, "AST": 0.93, "HBA1C": 0.85 if diabetic else 0.25,
                 "LVEF": 0.8 if cohort == "BREAST" else 0.35, "NT_PROBNP": 0.1, "POTASSIUM": 0.9,
                 "UACR": 0.4 if diabetic else 0.08}
    else:
        table = {"CREATININE": 0.98, "ANC": 0.6, "PLATELETS": 0.8, "HEMOGLOBIN": 0.85, "BILIRUBIN_TOTAL": 0.7,
                 "ALT": 0.98 if cohort == "NASH" else 0.75, "AST": 0.98 if cohort == "NASH" else 0.75,
                 "HBA1C": 0.95 if diabetic else 0.5, "LVEF": 0.95 if heart else 0.4,
                 "NT_PROBNP": 0.95 if cohort in ("HFREF", "HFPEF") else (0.5 if heart else 0.25),
                 "POTASSIUM": 0.95, "UACR": 0.92 if (ckd or diabetic) else 0.3}
    return table[analyte]


def record_chart(rng: random.Random, t: dict[str, Any], as_of: date) -> tuple[dict[str, Any], list[str]]:
    issues: list[str] = []
    labs = []
    for analyte in UNITS:
        value, uln = t["labs"][analyte]
        if rng.random() >= order_probability(t, analyte):
            issues.append(f"MISSING_LAB:{analyte}")
            continue
        long = analyte in LONG_WINDOW
        if rng.random() < 0.10:
            age = rng.randint(190, 420) if analyte == "LVEF" else (rng.randint(100, 300) if long else rng.randint(35, 180))
            drift = rng.uniform(0.75, 1.3)
            value = round(value * drift, 2 if analyte in ("CREATININE", "ANC") else 1)
            if analyte in ("PLATELETS", "ALT", "AST", "LVEF", "NT_PROBNP", "UACR"):
                value = float(int(value))
            issues.append(f"STALE_LAB:{analyte}")
        else:
            age = rng.randint(5, 85) if long else rng.randint(1, 26)
        labs.append({"analyte": analyte, "value": value, "unit": UNITS[analyte], "uln": uln,
                     "collected_on": (as_of - timedelta(days=age)).isoformat()})
    ecog = None
    if t["ecog"] is not None:
        roll = rng.random()
        if roll < 0.04:
            issues.append("MISSING_ECOG")
        elif roll < 0.12:
            ecog = {"score": max(0, min(4, t["ecog"] + rng.choice([-1, 0, 0, 1]))),
                    "assessed_on": (as_of - timedelta(days=rng.randint(40, 150))).isoformat()}
            issues.append("STALE_ECOG")
        else:
            ecog = {"score": t["ecog"], "assessed_on": (as_of - timedelta(days=rng.randint(1, 28))).isoformat()}
    biomarkers = []
    for name, (result, value) in t["bio"].items():
        if rng.random() < 0.08:
            issues.append(f"MISSING_BIOMARKER:{name}")
            continue
        biomarkers.append({"name": name, "result": result, "value": value,
                           "tested_on": (as_of - timedelta(days=rng.randint(30, 700))).isoformat()})
    stage = t["stage"]
    if stage is not None and rng.random() < 0.03:
        stage = None
        issues.append("MISSING_STAGE")
    therapies = [dict(th) for th in t["therapies"]]
    outside = False
    n_lines = max([th["line"] for th in therapies if th["line"]] or [0])
    if n_lines and rng.random() < 0.12:
        outside = True
        issues.append("INCOMPLETE_HISTORY")
        if rng.random() < 0.7:
            drop = rng.randint(1, n_lines)
            therapies = [th for th in therapies if not (th["line"] and th["line"] <= drop)]
            for th in therapies:
                if th["line"]:
                    th["line"] -= drop
    pregnancy = t["pregnancy"]
    if t["sex"] == "F" and t["age"] < 50:
        if pregnancy in ("PREGNANT", "LACTATING") and rng.random() < 0.4:
            pregnancy = "UNKNOWN"
            issues.append("HIDDEN_PREGNANCY")
        elif pregnancy == "NOT_PREGNANT" and rng.random() < 0.3:
            pregnancy = "UNKNOWN"
            issues.append("UNKNOWN_PREGNANCY")
    diagnoses = [{"code": code, "description": DX[code], "onset_date": onset.isoformat()}
                 for code, onset in t["dx"] if code not in t.get("hidden", set())]
    for code in sorted(t.get("hidden", set())):
        issues.append(f"HIDDEN_EXCLUSION:{code}")
    chart = {
        "diagnoses": diagnoses, "cancer_stage": stage, "ecog": ecog, "labs": labs, "biomarkers": biomarkers,
        "therapies": [{"drug_class": th["drug_class"], "setting": th["setting"], "line": th["line"],
                       "start_date": th["start_date"].isoformat(),
                       "end_date": th["end_date"].isoformat() if th["end_date"] else None} for th in therapies],
        "outside_records_pending": outside, "pregnancy_status": pregnancy,
    }
    return chart, issues


def build_areas(rng: random.Random) -> list[dict[str, Any]]:
    areas = []
    for code, city, lat, lon in METROS:
        for k in range(1, 5):
            alat, alon = offset_point(rng, lat, lon, 60)
            areas.append({"area_id": f"GA-{code}-{k}", "label": f"{city} metro area {k}",
                          "lat": round(alat, 2), "lon": round(alon, 2), "rural": False})
    for k in range(1, 9):
        code, city, lat, lon = METROS[(k * 3) % len(METROS)]
        r, theta = rng.uniform(170, 380), rng.uniform(0, 2 * math.pi)
        alat = lat + (r / 111.32) * math.cos(theta)
        alon = lon + (r / (111.32 * math.cos(math.radians(lat)))) * math.sin(theta)
        areas.append({"area_id": f"GA-RUR-{k:02d}", "label": f"Rural area about {int(r)} km from {city}",
                      "lat": round(alat, 2), "lon": round(alon, 2), "rural": True})
    return areas


def build_institutions(rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for code, city, lat, lon in METROS:
        out[code] = []
        for k, name in enumerate(INSTITUTIONS[code], start=1):
            slat, slon = offset_point(rng, lat, lon, 15)
            out[code].append({"site_id": f"SITE-{code}-{k:02d}", "name": name, "city": city, "lat": slat, "lon": slon,
                              "focus": "ONCOLOGY" if k == 1 else "CARDIOMETABOLIC"})
    return out


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    as_of = anchor.date()
    areas = build_areas(rng)
    trials = build_trials(rng, build_institutions(rng))
    cohorts = {**ONCO_COHORTS, **CM_COHORTS}
    metro_areas = [a for a in areas if not a["rural"]]
    rural_areas = [a for a in areas if a["rural"]]
    patients = []
    seen_ids: set[str] = set()
    for _ in range(count):
        cohort = pick(rng, cohorts)
        t = onco_state(rng, cohort, as_of) if cohort in ONCO_COHORTS else cm_state(rng, cohort, as_of)
        t["labs"] = true_labs(rng, t)
        t["pregnancy"] = "NOT_APPLICABLE"
        if t["sex"] == "F" and t["age"] < 50:
            roll = rng.random()
            t["pregnancy"] = "PREGNANT" if roll < 0.03 else ("LACTATING" if roll < 0.045 else "NOT_PREGNANT")
        t["hidden"] = set()
        if rng.random() < 0.03:
            pool = HIDDEN_CODES["NSCLC"] if cohort == "NSCLC" else (
                HIDDEN_CODES["CM"] if cohort in CM_COHORTS else HIDDEN_CODES["DEFAULT"])
            code = rng.choice(pool)
            if not any(c == code for c, _ in t["dx"]):
                t["dx"].append((code, as_of - timedelta(days=rng.randint(3, 40))))
                t["hidden"].add(code)
        chart, issues = record_chart(rng, t, as_of)
        pid = f"PT-{rng.getrandbits(40):010X}"
        while pid in seen_ids:
            pid = f"PT-{rng.getrandbits(40):010X}"
        seen_ids.add(pid)
        area = rng.choice(rural_areas if rng.random() < 0.15 else metro_areas)
        patients.append({
            "patient_id": pid, "age": min(t["age"], 90), "sex": t["sex"], "area_id": area["area_id"],
            "max_travel_km": float(rng.choices([50, 80, 100, 120, 160, 200, 300, 400],
                                               weights=[8, 12, 18, 18, 16, 12, 10, 6], k=1)[0]),
            **chart,
            "synthetic_cohort": cohort,
            "synthetic_eligible_trials": [tr["trial_id"] for tr in trials if truly_eligible(t, tr, as_of)],
            "synthetic_data_issues": issues,
        })
    return {"geo_areas": areas, "trials": trials, "patients": patients}


def validate(body: dict[str, Any]) -> None:
    area_ids = {a["area_id"] for a in body["geo_areas"]}
    trial_ids = {t["trial_id"] for t in body["trials"]}
    if len(trial_ids) != len(body["trials"]):
        raise AssertionError("duplicate trial id")
    for t in body["trials"]:
        ids = [c["criterion_id"] for c in t["criteria"]]
        if len(ids) != len(set(ids)) or not any(c.get("population") for c in t["criteria"]):
            raise AssertionError(f"{t['trial_id']}: bad criteria")
        for s in t["sites"]:
            if not 0 <= s["slots_remaining"] <= s["slots_total"]:
                raise AssertionError(f"{t['trial_id']}: bad slots")
    seen = set()
    for p in body["patients"]:
        if p["patient_id"] in seen or p["area_id"] not in area_ids:
            raise AssertionError(f"{p['patient_id']}: duplicate id or unknown area")
        seen.add(p["patient_id"])
        if not set(p["synthetic_eligible_trials"]) <= trial_ids:
            raise AssertionError(f"{p['patient_id']}: unknown trial in ground truth")
        for code in (d["code"] for d in p["diagnoses"]):
            if code not in DX:
                raise AssertionError(f"{p['patient_id']}: undescribed code {code}")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    pairs = sum(len(p["synthetic_eligible_trials"]) for p in body["patients"])
    return {"metadata": {"dataset": "trial_prescreen", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["patients"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "trial_count": len(body["trials"]), "true_eligible_pairs": pairs,
                         "notes": "Fully synthetic, de-identified patients; fictional trials, sponsors, sites and "
                                  "investigational products. Not for clinical use."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    per_trial: dict[str, int] = {t["trial_id"]: 0 for t in payload["trials"]}
    issues: dict[str, int] = {}
    cohorts: dict[str, int] = {}
    for p in payload["patients"]:
        cohorts[p["synthetic_cohort"]] = cohorts.get(p["synthetic_cohort"], 0) + 1
        for tid in p["synthetic_eligible_trials"]:
            per_trial[tid] += 1
        for i in p["synthetic_data_issues"]:
            key = i.split(":")[0]
            issues[key] = issues.get(key, 0) + 1
    return [f"cohorts: {dict(sorted(cohorts.items()))}",
            f"true eligible pairs: {payload['metadata']['true_eligible_pairs']}",
            f"truly eligible per trial: {per_trial}",
            f"data issues: {dict(sorted(issues.items()))}"]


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
