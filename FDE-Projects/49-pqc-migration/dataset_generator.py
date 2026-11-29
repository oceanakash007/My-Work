#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``crypto_inventory.json`` for the Post-Quantum Cryptography Migration
& Crypto-Agility service.

Sections
--------
* ``programme``: the migration programme's policy -- the year a
  cryptographically relevant quantum computer is assumed, the strength floors,
  the target NIST security category for each data classification, the
  crypto-periods from SP 800-57, the handshake and congestion-window budget,
  the hybrid policy and the published milestones.
* ``algorithms``: the algorithm catalogue, classical and post-quantum, with
  the wire sizes from FIPS 203/204/205 and SP 800-208, the classical and
  quantum strength of each, and its NIST status.
* ``hardware_security_modules``: 36 HSMs with their firmware, their throughput
  for classical and post-quantum operations, and their key-slot capacity.
* ``libraries``: 44 software components with the version each ships
  post-quantum support in.
* ``systems``: 400 systems with their criticality, data classification, how
  long the data they protect must stay confidential, the HSM and library they
  use, and the systems they depend on (an acyclic graph).
* ``assets``: the 4,000 cryptographic assets (the record set) -- certificates,
  keys, protocol endpoints and signing material -- each with its algorithm,
  key size, rotation history, issuing chain, protocol sizing and the effort to
  migrate it.

Seeded scenarios (``synthetic_scenario``): CLEAN, ALREADY_PQC,
HYBRID_DEPLOYED, SHOR_BROKEN_TLS, HNDL_LONG_RETENTION, MOSCA_BREACH,
LONG_LIVED_FIRMWARE, DEPRECATED_ALGORITHM, DISALLOWED_ALGORITHM,
WEAK_KEY_SIZE, EXPIRED_CERTIFICATE, EXPIRING_CERTIFICATE,
CRYPTO_PERIOD_LAPSED, CHAIN_WEAK_ISSUER, HANDSHAKE_BLOAT, LATENCY_BUDGET,
CONSTRAINED_DEVICE, HSM_NO_PQC_FIRMWARE, HSM_SATURATED, LIBRARY_NOT_READY,
NO_SUCCESSOR (ground truth for tests; the service never reads these fields).

``synthetic_expected_flags`` is not a label copied from the scenario. Every
flag is derived from the record's own numbers against the published policy, by
the same arithmetic the service performs independently.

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

DATASET_FILENAME = "crypto_inventory.json"
DEFAULT_COUNT = 4000
DEFAULT_SEED = 492026
SCHEMA_VERSION = "1.0.0"

SYSTEM_COUNT = 400
HSM_COUNT = 36
LIBRARY_COUNT = 44
PLATFORM_SYSTEMS = 40

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
CRQ_HORIZON_YEARS = 9          # Z in Mosca's inequality, measured from the anchor
WORKING_DAYS_PER_YEAR = 220
MIN_CLASSICAL_STRENGTH_BITS = 112
MIN_QUANTUM_STRENGTH_BITS = 128
HYBRID_HORIZON_YEARS = 6
CERT_EXPIRY_WARNING_DAYS = 90
INITCWND_SEGMENTS = 10
TCP_IP_OVERHEAD_BYTES = 40
CERTIFICATE_OVERHEAD_BYTES = 420
HANDSHAKE_FIXED_OVERHEAD_BYTES = 640
HSM_SLOTS_PER_PQC_KEY = 2

# NIST security categories expressed as the classical-equivalent bits they claim.
CATEGORY_BITS = {1: 128, 2: 128, 3: 192, 5: 256}
TARGET_CATEGORY_BY_CLASSIFICATION = {"PUBLIC": 1, "INTERNAL": 2, "CONFIDENTIAL": 3, "SECRET": 5}

# SP 800-57 Part 1 crypto-periods, in days, by what the key is used for.
CRYPTO_PERIOD_DAYS = {
    "TLS_SERVER_CERTIFICATE": 398,
    "MTLS_CLIENT_CERTIFICATE": 398,
    "CODE_SIGNING_KEY": 1095,
    "FIRMWARE_SIGNING_KEY": 2190,
    "DOCUMENT_SIGNING_KEY": 1095,
    "TOKEN_SIGNING_KEY": 180,
    "SSH_HOST_KEY": 730,
    "VPN_TUNNEL_KEY": 365,
    "DATABASE_TDE_KEY": 730,
    "BACKUP_ENCRYPTION_KEY": 1095,
    "OBJECT_STORE_KEY": 730,
    "MESSAGE_AUTHENTICATION_KEY": 365,
    "PASSWORD_AUTHENTICATED_KEY_EXCHANGE": 730,
}

# Which asset types protect confidentiality (harvest-now-decrypt-later applies)
# and which only prove authenticity (it does not, but a long-lived signature is
# its own problem).
CONFIDENTIALITY_KINDS = ("KEM", "KEX", "SYMMETRIC")
SIGNATURE_KINDS = ("SIGNATURE", "MAC")

# What a kind becomes after the migration. Ephemeral Diffie-Hellman has no post-quantum
# analogue: key establishment moves to a key-encapsulation mechanism, which changes the
# shape of the handshake and not only the name of the algorithm. A password-authenticated
# key exchange has no standardised successor at all.
SUCCESSOR_KIND = {
    "KEX": "KEM", "KEM": "KEM", "SIGNATURE": "SIGNATURE",
    "SYMMETRIC": "SYMMETRIC", "MAC": "MAC", "HASH": "HASH", "PAKE": None,
}

# --------------------------------------------------------------------------- #
# The algorithm catalogue                                                     #
# --------------------------------------------------------------------------- #
# id, family, kind, standard, status, classical bits, quantum bits, category,
# public key bytes, private key bytes, output bytes (signature or ciphertext),
# reference operations per second on one core.
ALGORITHM_TABLE = [
    ("RSA-1024", "RSA", "SIGNATURE", "FIPS 186-5", "DISALLOWED", 80, 0, None, 140, 640, 128, 1800),
    ("RSA-2048", "RSA", "SIGNATURE", "FIPS 186-5", "APPROVED", 112, 0, None, 272, 1216, 256, 900),
    ("RSA-3072", "RSA", "SIGNATURE", "FIPS 186-5", "APPROVED", 128, 0, None, 400, 1792, 384, 340),
    ("RSA-4096", "RSA", "SIGNATURE", "FIPS 186-5", "APPROVED", 152, 0, None, 528, 2368, 512, 140),
    ("RSA-2048-KEM", "RSA", "KEM", "SP 800-56B", "DEPRECATED", 112, 0, None, 272, 1216, 256, 900),
    ("DSA-2048", "DSA", "SIGNATURE", "FIPS 186-4", "DISALLOWED", 112, 0, None, 276, 32, 64, 1400),
    ("ECDSA-P256", "ECDSA", "SIGNATURE", "FIPS 186-5", "APPROVED", 128, 0, None, 65, 32, 72, 14000),
    ("ECDSA-P384", "ECDSA", "SIGNATURE", "FIPS 186-5", "APPROVED", 192, 0, None, 97, 48, 104, 6200),
    ("ECDSA-P521", "ECDSA", "SIGNATURE", "FIPS 186-5", "APPROVED", 256, 0, None, 133, 66, 139, 3100),
    ("Ed25519", "EdDSA", "SIGNATURE", "FIPS 186-5", "APPROVED", 128, 0, None, 32, 32, 64, 22000),
    ("Ed448", "EdDSA", "SIGNATURE", "FIPS 186-5", "APPROVED", 224, 0, None, 57, 57, 114, 8400),
    ("X25519", "ECDH", "KEX", "SP 800-56A", "APPROVED", 128, 0, None, 32, 32, 32, 26000),
    ("ECDH-P256", "ECDH", "KEX", "SP 800-56A", "APPROVED", 128, 0, None, 65, 32, 65, 15000),
    ("ECDH-P384", "ECDH", "KEX", "SP 800-56A", "APPROVED", 192, 0, None, 97, 48, 97, 6800),
    ("FFDHE-2048", "DH", "KEX", "SP 800-56A", "DEPRECATED", 112, 0, None, 256, 256, 256, 640),
    ("FFDHE-3072", "DH", "KEX", "SP 800-56A", "APPROVED", 128, 0, None, 384, 384, 384, 240),
    ("SRP-3072", "SRP", "PAKE", "RFC 5054", "APPROVED", 128, 0, None, 384, 384, 384, 210),
    ("ML-KEM-512", "ML-KEM", "KEM", "FIPS 203", "PQC_STANDARD", 128, 128, 1, 800, 1632, 768, 31000),
    ("ML-KEM-768", "ML-KEM", "KEM", "FIPS 203", "PQC_STANDARD", 192, 192, 3, 1184, 2400, 1088, 21000),
    ("ML-KEM-1024", "ML-KEM", "KEM", "FIPS 203", "PQC_STANDARD", 256, 256, 5, 1568, 3168, 1568, 15000),
    ("ML-DSA-44", "ML-DSA", "SIGNATURE", "FIPS 204", "PQC_STANDARD", 128, 128, 2, 1312, 2560, 2420, 9400),
    ("ML-DSA-65", "ML-DSA", "SIGNATURE", "FIPS 204", "PQC_STANDARD", 192, 192, 3, 1952, 4032, 3309, 5600),
    ("ML-DSA-87", "ML-DSA", "SIGNATURE", "FIPS 204", "PQC_STANDARD", 256, 256, 5, 2592, 4896, 4627, 3900),
    ("SLH-DSA-SHA2-128S", "SLH-DSA", "SIGNATURE", "FIPS 205", "PQC_STANDARD", 128, 128, 1, 32, 64, 7856, 6),
    ("SLH-DSA-SHA2-128F", "SLH-DSA", "SIGNATURE", "FIPS 205", "PQC_STANDARD", 128, 128, 1, 32, 64, 17088, 190),
    ("SLH-DSA-SHA2-192S", "SLH-DSA", "SIGNATURE", "FIPS 205", "PQC_STANDARD", 192, 192, 3, 48, 96, 16224, 4),
    ("SLH-DSA-SHA2-256S", "SLH-DSA", "SIGNATURE", "FIPS 205", "PQC_STANDARD", 256, 256, 5, 64, 128, 29792, 2),
    ("LMS-SHA256-M32-H10-W8", "LMS", "SIGNATURE", "SP 800-208", "PQC_STANDARD_STATEFUL",
     128, 128, 2, 56, 64, 1452, 2600),
    ("FN-DSA-512", "FN-DSA", "SIGNATURE", "FIPS 206 (draft)", "PQC_DRAFT", 128, 128, 1, 897, 1281, 666, 5900),
    ("HQC-128", "HQC", "KEM", "FIPS 207 (draft)", "PQC_DRAFT", 128, 128, 1, 2249, 2305, 4433, 7000),
    ("3DES-168", "3DES", "SYMMETRIC", "SP 800-67", "DISALLOWED", 112, 56, None, 0, 24, 0, 120000),
    ("AES-128-GCM", "AES", "SYMMETRIC", "FIPS 197", "APPROVED", 128, 64, None, 0, 16, 0, 900000),
    ("AES-192-GCM", "AES", "SYMMETRIC", "FIPS 197", "APPROVED", 192, 96, None, 0, 24, 0, 800000),
    ("AES-256-GCM", "AES", "SYMMETRIC", "FIPS 197", "APPROVED", 256, 128, None, 0, 32, 0, 740000),
    ("MD5", "MD5", "HASH", "none", "DISALLOWED", 64, 64, None, 0, 0, 16, 1500000),
    ("SHA-1", "SHA1", "HASH", "FIPS 180-4", "DISALLOWED", 80, 80, None, 0, 0, 20, 1200000),
    ("SHA-256", "SHA2", "HASH", "FIPS 180-4", "APPROVED", 128, 128, None, 0, 0, 32, 1100000),
    ("SHA-384", "SHA2", "HASH", "FIPS 180-4", "APPROVED", 192, 192, None, 0, 0, 48, 760000),
    ("SHA-512", "SHA2", "HASH", "FIPS 180-4", "APPROVED", 256, 256, None, 0, 0, 64, 740000),
    ("SHA3-256", "SHA3", "HASH", "FIPS 202", "APPROVED", 128, 128, None, 0, 0, 32, 620000),
    ("HMAC-SHA1", "HMAC", "MAC", "FIPS 198-1", "DEPRECATED", 80, 80, None, 0, 20, 20, 1000000),
    ("HMAC-SHA256", "HMAC", "MAC", "FIPS 198-1", "APPROVED", 256, 128, None, 0, 32, 32, 900000),
]

# Which algorithms a Shor-capable machine breaks outright, by family.
SHOR_FAMILIES = ("RSA", "DSA", "ECDSA", "EdDSA", "ECDH", "DH", "SRP")

ASSET_TYPES = [
    # asset type, algorithm kind it uses, protocol, is it a certificate
    ("TLS_SERVER_CERTIFICATE", "SIGNATURE", "TLS1.3", True),
    ("MTLS_CLIENT_CERTIFICATE", "SIGNATURE", "TLS1.3", True),
    ("CODE_SIGNING_KEY", "SIGNATURE", None, False),
    ("FIRMWARE_SIGNING_KEY", "SIGNATURE", None, False),
    ("DOCUMENT_SIGNING_KEY", "SIGNATURE", None, False),
    ("TOKEN_SIGNING_KEY", "SIGNATURE", None, False),
    ("SSH_HOST_KEY", "SIGNATURE", "SSH2", False),
    ("VPN_TUNNEL_KEY", "KEX", "IKEv2", False),
    ("DATABASE_TDE_KEY", "SYMMETRIC", None, False),
    ("BACKUP_ENCRYPTION_KEY", "SYMMETRIC", None, False),
    ("OBJECT_STORE_KEY", "SYMMETRIC", None, False),
    ("MESSAGE_AUTHENTICATION_KEY", "MAC", None, False),
    ("PASSWORD_AUTHENTICATED_KEY_EXCHANGE", "PAKE", "TLS1.2", False),
]

SCENARIO_WEIGHTS = [
    ("CLEAN", 150), ("ALREADY_PQC", 40), ("HYBRID_DEPLOYED", 32),
    ("SHOR_BROKEN_TLS", 90), ("HNDL_LONG_RETENTION", 70), ("MOSCA_BREACH", 60),
    ("LONG_LIVED_FIRMWARE", 38), ("DEPRECATED_ALGORITHM", 34),
    ("DISALLOWED_ALGORITHM", 34), ("WEAK_KEY_SIZE", 30),
    ("EXPIRED_CERTIFICATE", 28), ("EXPIRING_CERTIFICATE", 28),
    ("CRYPTO_PERIOD_LAPSED", 36), ("CHAIN_WEAK_ISSUER", 32),
    ("HANDSHAKE_BLOAT", 40), ("LATENCY_BUDGET", 30), ("CONSTRAINED_DEVICE", 34),
    ("HSM_NO_PQC_FIRMWARE", 30), ("HSM_SATURATED", 26), ("LIBRARY_NOT_READY", 30),
    ("NO_SUCCESSOR", 22),
]

BUSINESS_UNITS = ["retail-banking", "capital-markets", "payments", "insurance", "wealth",
                  "treasury", "corporate-it", "manufacturing", "logistics", "telemetry",
                  "identity", "public-web"]
CLASSIFICATIONS = ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "SECRET"]
CRITICALITIES = ["TIER_1", "TIER_2", "TIER_3", "TIER_4"]
REGIMES = ["PCI-DSS", "GDPR", "HIPAA", "SOX", "DORA", "FedRAMP", "NIS2", "CNSA-2.0"]
SYSTEM_WORDS = ["ledger", "gateway", "broker", "vault", "registry", "settlement", "clearing",
                "onboarding", "scoring", "custody", "reporting", "telemetry", "ingest",
                "notification", "directory", "issuance", "reconciliation", "archive",
                "mesh", "edge", "firmware", "meter", "terminal", "switch"]
HSM_MODELS = [
    ("Thorne nShield 9100", 4, True), ("Thorne nShield 7500", 3, True),
    ("Castellan CX-820", 3, True), ("Castellan CX-410", 3, False),
    ("Pellucid KMS-2200", 3, True), ("Pellucid KMS-900", 2, False),
    ("Orbis SafeCore 600", 3, False), ("Orbis SafeCore 1200", 4, True),
]
LIBRARY_NAMES = [
    ("openssl", "3.5.0"), ("boringssl", "2025.06"), ("wolfssl", "5.7.0"),
    ("bouncycastle-java", "1.80"), ("go-crypto", "1.24"), ("rustls", "0.23.18"),
    ("dotnet-crypto", "10.0"), ("nss", "3.105"), ("gnutls", "3.8.8"),
    ("mbedtls", "3.6.2"), ("libsodium", "1.0.21"), ("liboqs", "0.12.0"),
]
LOCATIONS = ["eu-west-1", "eu-central-1", "us-east-1", "us-west-2", "ap-southeast-1",
             "on-prem-frankfurt", "on-prem-london", "on-prem-singapore"]


# --------------------------------------------------------------------------- #
# Catalogue helpers                                                           #
# --------------------------------------------------------------------------- #
def build_algorithms() -> list[dict[str, Any]]:
    out = []
    for (aid, family, kind, standard, status, classical, quantum, category,
         pub, priv, output, ops) in ALGORITHM_TABLE:
        out.append({
            "algorithm_id": aid,
            "family": family,
            "kind": kind,
            "standard": standard,
            "nist_status": status,
            "classical_strength_bits": classical,
            "quantum_strength_bits": quantum,
            "nist_security_category": category,
            "public_key_bytes": pub,
            "private_key_bytes": priv,
            "output_bytes": output,
            "reference_ops_per_second": ops,
            "shor_broken": family in SHOR_FAMILIES,
            "note": quantum_note(family, classical, quantum),
        })
    return out


def quantum_note(family: str, classical: int, quantum: int) -> str:
    if family in SHOR_FAMILIES:
        return ("Shor's algorithm recovers the private key from the public one in polynomial "
                "time, so the quantum strength is nil however large the key is.")
    if quantum < classical:
        return (f"Grover's algorithm halves the effective search space, so {classical} classical "
                f"bits are worth {quantum} against a quantum adversary.")
    if quantum == classical and classical >= MIN_QUANTUM_STRENGTH_BITS:
        return "No known quantum speed-up beyond generic search; the strength is unchanged."
    return "Collision resistance is already half the digest length and is the binding constraint."


def select_successor(algorithms: dict[str, dict[str, Any]], kind: str, target_bits: int,
                     size_budget: int | None = None, allow_stateful: bool = False) -> str | None:
    """The smallest-on-the-wire standardised post-quantum algorithm that is strong enough.

    One rule covers every kind: same kind, a finished NIST standard, quantum strength at or
    above the target, and of those the one that puts the fewest bytes on the wire. Stateful
    hash-based signatures are only offered where the caller says state can be managed safely,
    which in practice means firmware signing on a device that cannot take a lattice signature.
    """
    allowed = {"PQC_STANDARD"}
    if allow_stateful:
        allowed.add("PQC_STANDARD_STATEFUL")
    candidates = [a for a in algorithms.values()
                  if a["kind"] == kind and a["nist_status"] in allowed
                  and a["quantum_strength_bits"] >= target_bits]
    if size_budget is not None:
        candidates = [a for a in candidates if a["output_bytes"] <= size_budget]
    if not candidates:
        return None
    candidates.sort(key=lambda a: (a["output_bytes"] + a["public_key_bytes"], a["algorithm_id"]))
    return candidates[0]["algorithm_id"]


def select_classical_successor(algorithms: dict[str, dict[str, Any]], kind: str,
                               floor_bits: int) -> str | None:
    """For symmetric and hash algorithms there is no post-quantum replacement to pick.

    A longer key is the whole remedy: the smallest approved algorithm of the same kind whose
    strength survives Grover.
    """
    candidates = [a for a in algorithms.values()
                  if a["kind"] == kind and a["nist_status"] == "APPROVED"
                  and a["quantum_strength_bits"] >= floor_bits]
    if not candidates:
        return None
    candidates.sort(key=lambda a: (a["quantum_strength_bits"], a["algorithm_id"]))
    return candidates[0]["algorithm_id"]


# --------------------------------------------------------------------------- #
# Scenario distribution                                                       #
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


# --------------------------------------------------------------------------- #
# Supporting entities                                                         #
# --------------------------------------------------------------------------- #
def build_hsms(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    for index in range(HSM_COUNT):
        model, fips_level, pqc_capable = HSM_MODELS[index % len(HSM_MODELS)]
        firmware_has_pqc = pqc_capable and rng.random() < 0.82
        classical_ops = rng.choice([9600, 19200, 38400, 76800])
        out.append({
            "hsm_id": f"HSM-{index + 101}",
            "model": model,
            "firmware_version": f"{rng.randint(12, 14)}.{rng.randint(0, 9)}.{rng.randint(0, 40)}",
            "fips_140_3_level": fips_level,
            "pqc_capable_hardware": pqc_capable,
            "pqc_firmware_installed": firmware_has_pqc,
            "pqc_firmware_available": pqc_capable,
            "max_classical_ops_per_second": classical_ops,
            "max_pqc_ops_per_second": int(classical_ops * (rng.uniform(0.35, 0.8)
                                                           if pqc_capable else 0.0)),
            "key_slots": rng.choice([64, 128, 256, 512]),
            "key_slots_used": 0,
            "location": rng.choice(LOCATIONS),
            "note": "Post-quantum key material needs more slots than a classical key of the "
                    "same purpose." if pqc_capable else
                    "This generation has no post-quantum firmware path; it is a replacement, "
                    "not an upgrade.",
        })
    return out


def build_libraries(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    for index in range(LIBRARY_COUNT):
        name, pqc_version = LIBRARY_NAMES[index % len(LIBRARY_NAMES)]
        ready = rng.random() < 0.68
        major = int(pqc_version.split(".")[0]) if pqc_version.split(".")[0].isdigit() else 3
        out.append({
            "library_id": f"LIB-{index + 201}",
            "name": name,
            "installed_version": pqc_version if ready else f"{max(1, major - 1)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}",
            "pqc_support": "SUPPORTED" if ready else rng.choice(["NONE", "EXPERIMENTAL"]),
            "first_pqc_version": pqc_version,
            "upgrade_effort_days": rng.randint(3, 45),
            "note": "Carries ML-KEM and ML-DSA in the installed build."
            if ready else "The installed build has no finished post-quantum support; the "
                          "component has to be upgraded before anything on it can move.",
        })
    return out


def build_systems(rng: random.Random, hsms: list[dict[str, Any]],
                  libraries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    systems: list[dict[str, Any]] = []
    for index in range(SYSTEM_COUNT):
        classification = rng.choices(CLASSIFICATIONS, weights=[14, 44, 30, 12], k=1)[0]
        criticality = rng.choices(CRITICALITIES, weights=[12, 30, 38, 20], k=1)[0]
        retention = {
            "PUBLIC": rng.choice([1, 2, 3]),
            "INTERNAL": rng.choice([3, 5, 7]),
            "CONFIDENTIAL": rng.choice([7, 10, 12]),
            "SECRET": rng.choice([15, 20, 25, 30]),
        }[classification]
        systems.append({
            "system_id": f"SYS-{index + 1001}",
            "name": f"{rng.choice(SYSTEM_WORDS)}-{rng.choice(SYSTEM_WORDS)}-{index + 1:03d}",
            "business_unit": rng.choice(BUSINESS_UNITS),
            "criticality": criticality,
            "data_classification": classification,
            "data_retention_years": retention,
            "internet_facing": rng.random() < 0.38,
            "regulated_by": sorted(set(rng.sample(REGIMES, k=rng.randint(0, 3)))),
            "hsm_id": rng.choice(hsms)["hsm_id"] if rng.random() < 0.55 else None,
            "library_id": rng.choice(libraries)["library_id"],
            "parallel_migration_teams": rng.choice([1, 1, 2, 2, 3]),
            "depends_on": [],
        })
    # Acyclic by construction, and shaped like a real estate rather than a chain of 400:
    # a platform core that depends shallowly on itself, and everything else hanging off it.
    # A single long chain would put every migration path beyond the programme's horizon and
    # say nothing about which systems are actually the problem.
    for index, system in enumerate(systems):
        if index < PLATFORM_SYSTEMS:
            if index < 6:
                continue
            for _ in range(rng.randint(0, 2)):
                upstream = systems[rng.randrange(0, index)]
                if upstream["system_id"] not in system["depends_on"]:
                    system["depends_on"].append(upstream["system_id"])
            continue
        for _ in range(rng.randint(0, 3)):
            upstream = systems[rng.randrange(0, PLATFORM_SYSTEMS)]
            if upstream["system_id"] not in system["depends_on"]:
                system["depends_on"].append(upstream["system_id"])
    return systems


# --------------------------------------------------------------------------- #
# Asset construction                                                          #
# --------------------------------------------------------------------------- #
def pick_algorithm(rng: random.Random, algorithms: dict[str, dict[str, Any]], kind: str,
                   scenario: str) -> str:
    """The algorithm an asset is deployed with today, steered by its scenario."""
    pool = [a for a in algorithms.values() if a["kind"] == kind]
    if scenario == "ALREADY_PQC":
        pqc = [a for a in pool if a["nist_status"] == "PQC_STANDARD"]
        if pqc:
            return rng.choice(pqc)["algorithm_id"]
        strong = [a for a in pool if a["nist_status"] == "APPROVED"
                  and a["quantum_strength_bits"] >= MIN_QUANTUM_STRENGTH_BITS]
        if strong:
            return rng.choice(strong)["algorithm_id"]
    if scenario == "DISALLOWED_ALGORITHM":
        banned = [a for a in pool if a["nist_status"] == "DISALLOWED"]
        if banned:
            return rng.choice(banned)["algorithm_id"]
    if scenario == "DEPRECATED_ALGORITHM":
        old = [a for a in pool if a["nist_status"] == "DEPRECATED"]
        if old:
            return rng.choice(old)["algorithm_id"]
    if scenario == "WEAK_KEY_SIZE":
        weak = [a for a in pool if a["classical_strength_bits"] < MIN_CLASSICAL_STRENGTH_BITS]
        if weak:
            return rng.choice(weak)["algorithm_id"]
    if scenario in ("HNDL_LONG_RETENTION", "MOSCA_BREACH", "SHOR_BROKEN_TLS",
                    "LONG_LIVED_FIRMWARE"):
        exposed = [a for a in pool if a["nist_status"] == "APPROVED"
                   and a["quantum_strength_bits"] < MIN_QUANTUM_STRENGTH_BITS]
        if exposed:
            return rng.choice(exposed)["algorithm_id"]
    classical = [a for a in pool if a["nist_status"] == "APPROVED"]
    if not classical:
        classical = pool
    return rng.choice(classical)["algorithm_id"]


def build_chain(rng: random.Random, algorithms: dict[str, dict[str, Any]], leaf_id: str,
                scenario: str) -> list[str]:
    """The issuing chain above a certificate, leaf excluded, root last."""
    signing = [a for a in algorithms.values()
               if a["kind"] == "SIGNATURE" and a["nist_status"] in ("APPROVED", "PQC_STANDARD")]
    strong = [a["algorithm_id"] for a in signing
              if a["classical_strength_bits"] >= algorithms[leaf_id]["classical_strength_bits"]
              and a["quantum_strength_bits"] >= algorithms[leaf_id]["quantum_strength_bits"]]
    weak = [a["algorithm_id"] for a in signing
            if a["classical_strength_bits"] < algorithms[leaf_id]["classical_strength_bits"]
            or a["quantum_strength_bits"] < algorithms[leaf_id]["quantum_strength_bits"]]
    depth = rng.choice([1, 2, 2, 3])
    if scenario == "CHAIN_WEAK_ISSUER" and weak:
        chain = [rng.choice(weak)]
        while len(chain) < depth:
            chain.append(rng.choice(strong or weak))
        return chain
    pool = strong or [leaf_id]
    return [rng.choice(pool) for _ in range(depth)]


def build_asset(rng: random.Random, index: int, scenario: str, system: dict[str, Any],
                algorithms: dict[str, dict[str, Any]], anchor: datetime) -> dict[str, Any]:
    if scenario == "NO_SUCCESSOR":
        asset_type, kind, protocol, is_certificate = (
            "PASSWORD_AUTHENTICATED_KEY_EXCHANGE", "PAKE", "TLS1.2", False)
    elif scenario in ("CONSTRAINED_DEVICE", "LONG_LIVED_FIRMWARE"):
        asset_type, kind, protocol, is_certificate = "FIRMWARE_SIGNING_KEY", "SIGNATURE", None, False
    elif scenario in ("SHOR_BROKEN_TLS", "HANDSHAKE_BLOAT", "LATENCY_BUDGET",
                      "CHAIN_WEAK_ISSUER", "EXPIRED_CERTIFICATE", "EXPIRING_CERTIFICATE"):
        asset_type, kind, protocol, is_certificate = (
            "TLS_SERVER_CERTIFICATE", "SIGNATURE", "TLS1.3", True)
    elif scenario in ("DEPRECATED_ALGORITHM", "DISALLOWED_ALGORITHM"):
        wanted = "DEPRECATED" if scenario == "DEPRECATED_ALGORITHM" else "DISALLOWED"
        kinds = {a["kind"] for a in algorithms.values() if a["nist_status"] == wanted}
        choices = [t for t in ASSET_TYPES if t[1] in kinds] or ASSET_TYPES
        asset_type, kind, protocol, is_certificate = rng.choice(choices)
    elif scenario == "HYBRID_DEPLOYED":
        asset_type, kind, protocol, is_certificate = "VPN_TUNNEL_KEY", "KEX", "IKEv2", False
    elif scenario == "HNDL_LONG_RETENTION":
        asset_type, kind, protocol, is_certificate = rng.choice([
            ("VPN_TUNNEL_KEY", "KEX", "IKEv2", False),
            ("BACKUP_ENCRYPTION_KEY", "SYMMETRIC", None, False),
            ("DATABASE_TDE_KEY", "SYMMETRIC", None, False)])
    else:
        asset_type, kind, protocol, is_certificate = rng.choice(ASSET_TYPES)

    if kind == "PAKE":
        algorithm_id = "SRP-3072"
    else:
        algorithm_id = pick_algorithm(rng, algorithms, kind, scenario)
    algorithm = algorithms[algorithm_id]

    # ---- rotation history -------------------------------------------------
    period = CRYPTO_PERIOD_DAYS[asset_type]
    if scenario == "CRYPTO_PERIOD_LAPSED":
        age_days = period + rng.randint(60, 900)
    else:
        age_days = rng.randint(5, max(10, int(period * 0.8)))
    last_rotated = anchor - timedelta(days=age_days)
    created = last_rotated - timedelta(days=rng.randint(0, 1500))

    expires = None
    if is_certificate:
        if scenario == "EXPIRED_CERTIFICATE":
            expires = anchor - timedelta(days=rng.randint(3, 240))
        elif scenario == "EXPIRING_CERTIFICATE":
            expires = anchor + timedelta(days=rng.randint(3, CERT_EXPIRY_WARNING_DAYS - 5))
        else:
            expires = anchor + timedelta(days=rng.randint(CERT_EXPIRY_WARNING_DAYS + 40, 760))

    chain = build_chain(rng, algorithms, algorithm_id, scenario) if is_certificate else []

    # ---- protocol sizing ---------------------------------------------------
    mtu = rng.choice([1280, 1420, 1500, 1500, 9000]) if protocol else 1500
    if scenario in ("HANDSHAKE_BLOAT", "LATENCY_BUDGET"):
        mtu = rng.choice([1280, 1420, 1500])
    kex_algorithm_id = None
    if protocol:
        kex_pool = [a["algorithm_id"] for a in algorithms.values()
                    if a["kind"] == "KEX" and a["nist_status"] == "APPROVED"]
        kex_algorithm_id = rng.choice(kex_pool)
    round_trip_ms = round(rng.triangular(2.0, 260.0, 28.0), 2)
    if scenario == "LATENCY_BUDGET":
        round_trip_ms = round(rng.uniform(90.0, 240.0), 2)
    latency_budget_ms = None
    if protocol:
        latency_budget_ms = round(round_trip_ms * (rng.uniform(1.4, 2.1)
                                                   if scenario == "LATENCY_BUDGET"
                                                   else rng.uniform(4.0, 14.0)), 2)

    # ---- load and effort ---------------------------------------------------
    peak_ops = int(rng.triangular(1, 120, 12))
    if scenario == "HSM_SATURATED":
        peak_ops = int(rng.triangular(900, 7000, 2600))
    effort = rng.randint(2, 40)
    if scenario == "MOSCA_BREACH":
        effort = rng.randint(120, 400)

    embedded = scenario == "CONSTRAINED_DEVICE" or (
        asset_type == "FIRMWARE_SIGNING_KEY" and rng.random() < 0.5)
    signature_budget = None
    if embedded:
        signature_budget = (rng.choice([1600, 1800, 2000])
                            if scenario == "CONSTRAINED_DEVICE"
                            else rng.choice([4096, 8192, 16384, 32768]))

    trust_horizon = 0
    if kind in SIGNATURE_KINDS:
        if scenario == "LONG_LIVED_FIRMWARE":
            trust_horizon = rng.randint(CRQ_HORIZON_YEARS + 2, 25)
        elif asset_type in ("FIRMWARE_SIGNING_KEY", "CODE_SIGNING_KEY", "DOCUMENT_SIGNING_KEY"):
            trust_horizon = rng.randint(2, 14)
        else:
            trust_horizon = rng.randint(1, 4)

    hybrid = scenario == "HYBRID_DEPLOYED" and kind in ("KEM", "KEX")
    if hybrid:
        algorithm_id = rng.choice([a["algorithm_id"] for a in algorithms.values()
                                   if a["kind"] == "KEM" and a["nist_status"] == "PQC_STANDARD"])
        algorithm = algorithms[algorithm_id]

    return {
        "asset_id": f"CRY-{index + 100001}",
        "system_id": system["system_id"],
        "asset_type": asset_type,
        "algorithm_id": algorithm_id,
        "algorithm_kind": algorithm["kind"],
        "hybrid_with": "X25519" if hybrid else None,
        "subject": f"{system['name']}.{rng.choice(['svc', 'api', 'edge', 'int'])}.example",
        "created_utc": iso_utc(created),
        "last_rotated_utc": iso_utc(last_rotated),
        "expires_utc": iso_utc(expires) if expires is not None else None,
        "rotation_period_days": period,
        "issuing_chain": chain,
        "protocol": protocol,
        "kex_algorithm_id": kex_algorithm_id,
        "path_mtu_bytes": mtu,
        "round_trip_ms": round_trip_ms,
        "handshake_latency_budget_ms": latency_budget_ms,
        "hsm_operations_per_second_peak": peak_ops,
        "remediation_effort_days": effort,
        "embedded_device": embedded,
        "signature_size_budget_bytes": signature_budget,
        "signature_trust_horizon_years": trust_horizon,
        "owner": f"{rng.choice(['a', 'b', 'c', 'd', 'e'])}.{rng.choice(SYSTEM_WORDS)}",
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": [],
    }


# --------------------------------------------------------------------------- #
# Derived truth: the same arithmetic the service performs                     #
# --------------------------------------------------------------------------- #
def handshake_bytes(algorithms: dict[str, dict[str, Any]], certificate_chain: list[str],
                    kex_id: str | None, hybrid_partner_id: str | None) -> int:
    """Bytes on the wire for one full handshake: key exchange plus the certificate chain.

    A hybrid key exchange carries both shares, which is the point of it and also the cost.
    Each certificate carries its subject public key, the issuer's signature over it, and the
    names, validity and extensions that go with it.
    """
    total = HANDSHAKE_FIXED_OVERHEAD_BYTES
    for share in (kex_id, hybrid_partner_id):
        if share is None:
            continue
        algorithm = algorithms[share]
        total += algorithm["public_key_bytes"] + max(algorithm["output_bytes"],
                                                     algorithm["public_key_bytes"])
    for link in certificate_chain:
        algorithm = algorithms[link]
        total += (CERTIFICATE_OVERHEAD_BYTES + algorithm["public_key_bytes"]
                  + algorithm["output_bytes"])
    return total


def migrate_signature(algorithms: dict[str, dict[str, Any]], algorithm_id: str,
                      target_bits: int) -> str:
    """What a signing algorithm in a chain becomes, with no size budget to respect."""
    algorithm = algorithms[algorithm_id]
    if algorithm["nist_status"] in ("PQC_STANDARD", "PQC_STANDARD_STATEFUL") \
            and algorithm["quantum_strength_bits"] >= target_bits:
        return algorithm_id
    return select_successor(algorithms, "SIGNATURE", target_bits) or algorithm_id


def migrated_handshake(algorithms: dict[str, dict[str, Any]], asset: dict[str, Any],
                       target_bits: int, hybrid_required: bool,
                       target_id: str | None) -> tuple[int, int, list[str]]:
    """Handshake bytes before and after the migration, and the chain it would present."""
    kind = algorithms[asset["algorithm_id"]]["kind"]
    before_chain = ([asset["algorithm_id"]] + list(asset["issuing_chain"])
                    if asset["issuing_chain"] else [])
    before = handshake_bytes(algorithms, before_chain, asset["kex_algorithm_id"],
                             asset["hybrid_with"])

    kex_after: str | None = asset["kex_algorithm_id"]
    hybrid_after: str | None = asset["hybrid_with"]
    if kind in ("KEM", "KEX"):
        # The asset is itself the key exchange.
        kex_after = target_id or asset["algorithm_id"]
        hybrid_after = (asset["algorithm_id"] if hybrid_required and kex_after
                        != asset["algorithm_id"] else asset["hybrid_with"])
    elif asset["kex_algorithm_id"] is not None:
        # The asset is a certificate; the key exchange beside it migrates as well.
        replacement = select_successor(algorithms, "KEM", target_bits)
        if replacement is not None:
            kex_after = replacement
            hybrid_after = asset["kex_algorithm_id"] if hybrid_required else None

    after_chain: list[str] = []
    if asset["issuing_chain"]:
        leaf_after = target_id if (kind == "SIGNATURE" and target_id) else asset["algorithm_id"]
        after_chain = [leaf_after] + [migrate_signature(algorithms, link, target_bits)
                                      for link in asset["issuing_chain"]]
    after = handshake_bytes(algorithms, after_chain, kex_after, hybrid_after)
    return before, after, after_chain


def extra_round_trips(wire_bytes: int, initcwnd_bytes: int) -> int:
    """How many round trips the handshake costs beyond the first congestion window."""
    if initcwnd_bytes <= 0:
        return 0
    return max(0, math.ceil(wire_bytes / initcwnd_bytes) - 1)


def system_path_days(systems: dict[str, dict[str, Any]], effort: dict[str, float],
                     system_id: str, memo: dict[str, float]) -> float:
    """Longest path through the dependency graph: nothing moves before what it stands on."""
    if system_id in memo:
        return memo[system_id]
    upstream = 0.0
    for dependency in systems[system_id]["depends_on"]:
        upstream = max(upstream, system_path_days(systems, effort, dependency, memo))
    memo[system_id] = upstream + effort.get(system_id, 0.0)
    return memo[system_id]


def target_algorithm_for(algorithms: dict[str, dict[str, Any]], asset: dict[str, Any],
                         system: dict[str, Any]) -> tuple[str | None, bool]:
    """The algorithm this asset should carry after the migration, and whether it needs one."""
    algorithm = algorithms[asset["algorithm_id"]]
    kind = algorithm["kind"]
    target_category = TARGET_CATEGORY_BY_CLASSIFICATION[system["data_classification"]]
    target_bits = CATEGORY_BITS[target_category]
    if kind in ("SYMMETRIC", "HASH", "MAC"):
        if algorithm["quantum_strength_bits"] >= MIN_QUANTUM_STRENGTH_BITS \
                and algorithm["nist_status"] == "APPROVED":
            return asset["algorithm_id"], False
        return select_classical_successor(algorithms, kind, MIN_QUANTUM_STRENGTH_BITS), True
    if algorithm["nist_status"] in ("PQC_STANDARD", "PQC_STANDARD_STATEFUL") \
            and algorithm["quantum_strength_bits"] >= target_bits:
        return asset["algorithm_id"], False
    successor_kind = SUCCESSOR_KIND.get(kind)
    if successor_kind is None:
        return None, True
    budget = (asset["signature_size_budget_bytes"]
              if asset["embedded_device"] and kind == "SIGNATURE" else None)
    chosen = select_successor(algorithms, successor_kind, target_bits, size_budget=budget)
    if chosen is None and budget is not None:
        # A device that cannot hold a lattice signature may still manage a stateful
        # hash-based one, which SP 800-208 approves for exactly this case.
        chosen = select_successor(algorithms, successor_kind, target_bits,
                                  size_budget=budget, allow_stateful=True)
    return chosen, True


def has_any_successor(algorithms: dict[str, dict[str, Any]], asset: dict[str, Any],
                      system: dict[str, Any]) -> bool:
    """Whether the standards offer anything at all for this kind at this strength.

    This is a different question from whether a particular device can hold it: a firmware
    key on a part with two kilobytes of signature room has a successor, it just does not
    fit, and the two need different answers.
    """
    algorithm = algorithms[asset["algorithm_id"]]
    kind = algorithm["kind"]
    target_bits = CATEGORY_BITS[TARGET_CATEGORY_BY_CLASSIFICATION[system["data_classification"]]]
    if kind in ("SYMMETRIC", "HASH", "MAC"):
        return select_classical_successor(algorithms, kind, MIN_QUANTUM_STRENGTH_BITS) is not None
    successor_kind = SUCCESSOR_KIND.get(kind)
    if successor_kind is None:
        return False
    return (select_successor(algorithms, successor_kind, target_bits) is not None
            or select_successor(algorithms, successor_kind, target_bits,
                                allow_stateful=True) is not None)


def derive_flags(algorithms: dict[str, dict[str, Any]], systems: dict[str, dict[str, Any]],
                 hsms: dict[str, dict[str, Any]], libraries: dict[str, dict[str, Any]],
                 asset: dict[str, Any], anchor: datetime, path_days: dict[str, float],
                 hsm_overloaded: set[str], hsm_slots_exhausted: set[str],
                 hybrid_until_year: int) -> list[str]:
    flags: list[str] = []
    system = systems[asset["system_id"]]
    algorithm = algorithms[asset["algorithm_id"]]
    kind = algorithm["kind"]
    target_id, needs_migration = target_algorithm_for(algorithms, asset, system)

    # ---- the algorithm itself ---------------------------------------------
    if algorithm["nist_status"] == "DISALLOWED":
        flags.append("ALGORITHM_DISALLOWED")
    elif algorithm["nist_status"] == "DEPRECATED":
        flags.append("ALGORITHM_DEPRECATED")
    if algorithm["classical_strength_bits"] < MIN_CLASSICAL_STRENGTH_BITS:
        flags.append("KEY_SIZE_BELOW_MINIMUM")
    if algorithm["shor_broken"]:
        flags.append("SHOR_BROKEN")
    elif algorithm["quantum_strength_bits"] < MIN_QUANTUM_STRENGTH_BITS:
        flags.append("GROVER_WEAKENED")

    # ---- harvest now, decrypt later ---------------------------------------
    quantum_exposed = algorithm["quantum_strength_bits"] < MIN_QUANTUM_STRENGTH_BITS
    if kind in CONFIDENTIALITY_KINDS and quantum_exposed \
            and system["data_retention_years"] >= CRQ_HORIZON_YEARS:
        flags.append("HNDL_EXPOSED")
    if kind in SIGNATURE_KINDS and algorithm["shor_broken"] \
            and asset["signature_trust_horizon_years"] >= CRQ_HORIZON_YEARS:
        flags.append("LONG_LIVED_SIGNATURE")

    # ---- Mosca's inequality -----------------------------------------------
    if quantum_exposed:
        secrecy_years = (system["data_retention_years"] if kind in CONFIDENTIALITY_KINDS
                         else asset["signature_trust_horizon_years"])
        migration_years = path_days.get(asset["system_id"], 0.0) / WORKING_DAYS_PER_YEAR
        if secrecy_years + migration_years > CRQ_HORIZON_YEARS:
            flags.append("MOSCA_BREACH")

    # ---- certificate hygiene ----------------------------------------------
    if asset["expires_utc"] is not None:
        expires = datetime.fromisoformat(asset["expires_utc"].replace("Z", "+00:00"))
        if expires <= anchor:
            flags.append("CERTIFICATE_EXPIRED")
        elif (expires - anchor).days <= CERT_EXPIRY_WARNING_DAYS:
            flags.append("CERTIFICATE_EXPIRING_SOON")
    rotated = datetime.fromisoformat(asset["last_rotated_utc"].replace("Z", "+00:00"))
    if (anchor - rotated).days > asset["rotation_period_days"]:
        flags.append("CRYPTO_PERIOD_EXCEEDED")

    # ---- the chain is only as strong as its weakest link -------------------
    if asset["issuing_chain"]:
        leaf_quantum = algorithm["quantum_strength_bits"]
        leaf_classical = algorithm["classical_strength_bits"]
        for link in asset["issuing_chain"]:
            issuer = algorithms[link]
            if issuer["quantum_strength_bits"] < leaf_quantum \
                    or issuer["classical_strength_bits"] < leaf_classical:
                flags.append("CHAIN_WEAKER_THAN_LEAF")
                break

    # ---- what the migration does to the wire -------------------------------
    if asset["protocol"] is not None:
        target_bits = CATEGORY_BITS[
            TARGET_CATEGORY_BY_CLASSIFICATION[system["data_classification"]]]
        hybrid_required = anchor.year < hybrid_until_year
        initcwnd = INITCWND_SEGMENTS * (asset["path_mtu_bytes"] - TCP_IP_OVERHEAD_BYTES)
        _before, after_bytes, _chain = migrated_handshake(
            algorithms, asset, target_bits, hybrid_required, target_id)
        if after_bytes > initcwnd:
            flags.append("HANDSHAKE_EXCEEDS_INITCWND")
        if asset["handshake_latency_budget_ms"] is not None:
            trips = 1 + extra_round_trips(after_bytes, initcwnd)
            if trips * asset["round_trip_ms"] > asset["handshake_latency_budget_ms"]:
                flags.append("LATENCY_BUDGET_EXCEEDED")

    # ---- the device, the module and the library ----------------------------
    if asset["embedded_device"] and asset["signature_size_budget_bytes"] is not None \
            and kind == "SIGNATURE" and needs_migration:
        if target_id is None or algorithms[target_id]["output_bytes"] \
                > asset["signature_size_budget_bytes"]:
            flags.append("CONSTRAINED_DEVICE_SIGNATURE_TOO_LARGE")
    if needs_migration and not has_any_successor(algorithms, asset, system):
        flags.append("NO_PQC_SUCCESSOR")
    if needs_migration and system["hsm_id"] is not None:
        hsm = hsms[system["hsm_id"]]
        if not hsm["pqc_capable_hardware"]:
            flags.append("HSM_REPLACEMENT_REQUIRED")
        else:
            if not hsm["pqc_firmware_installed"]:
                flags.append("HSM_FIRMWARE_LACKS_PQC")
            if system["hsm_id"] in hsm_overloaded:
                flags.append("HSM_CAPACITY_EXCEEDED")
            if system["hsm_id"] in hsm_slots_exhausted:
                flags.append("HSM_SLOTS_EXHAUSTED")
    if needs_migration and libraries[system["library_id"]]["pqc_support"] != "SUPPORTED":
        flags.append("LIBRARY_LACKS_PQC")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    algorithm_rows = build_algorithms()
    algorithms = {a["algorithm_id"]: a for a in algorithm_rows}
    hsm_rows = build_hsms(rng)
    library_rows = build_libraries(rng)
    system_rows = build_systems(rng, hsm_rows, library_rows)
    hsms = {h["hsm_id"]: h for h in hsm_rows}
    libraries = {lib["library_id"]: lib for lib in library_rows}
    systems = {s["system_id"]: s for s in system_rows}

    # Systems that will host the scenarios needing a particular neighbour.
    no_pqc_firmware = [h["hsm_id"] for h in hsm_rows if not h["pqc_firmware_installed"]]
    stale_libraries = [lib["library_id"] for lib in library_rows
                       if lib["pqc_support"] != "SUPPORTED"]
    systems_no_firmware = [s for s in system_rows if s["hsm_id"] in set(no_pqc_firmware)]
    systems_stale_library = [s for s in system_rows if s["library_id"] in set(stale_libraries)]
    systems_with_hsm = [s for s in system_rows if s["hsm_id"] is not None]
    systems_long_retention = [s for s in system_rows
                              if s["data_retention_years"] >= CRQ_HORIZON_YEARS]

    scenarios = scenario_list(count)
    rng.shuffle(scenarios)
    assets = []
    for index, scenario in enumerate(scenarios):
        if scenario == "HSM_NO_PQC_FIRMWARE":
            system = rng.choice(systems_no_firmware or systems_with_hsm or system_rows)
        elif scenario == "HSM_SATURATED":
            system = rng.choice(systems_with_hsm or system_rows)
        elif scenario == "LIBRARY_NOT_READY":
            system = rng.choice(systems_stale_library or system_rows)
        elif scenario in ("HNDL_LONG_RETENTION", "MOSCA_BREACH"):
            system = rng.choice(systems_long_retention or system_rows)
        else:
            system = rng.choice(system_rows)
        assets.append(build_asset(rng, index, scenario, system, algorithms, anchor))

    # ---- what each system costs, and the longest path to it ----------------
    effort: dict[str, float] = {}
    for asset in assets:
        effort[asset["system_id"]] = effort.get(asset["system_id"], 0.0) \
            + asset["remediation_effort_days"]
    for system_id, days in list(effort.items()):
        effort[system_id] = days / systems[system_id]["parallel_migration_teams"]
    memo: dict[str, float] = {}
    path_days = {s["system_id"]: system_path_days(systems, effort, s["system_id"], memo)
                 for s in system_rows}

    # ---- what each module is being asked to carry after the migration ------
    hsm_load: dict[str, float] = {}
    hsm_pqc_keys: dict[str, int] = {}
    for asset in assets:
        system = systems[asset["system_id"]]
        if system["hsm_id"] is None:
            continue
        _target, needs = target_algorithm_for(algorithms, asset, system)
        hsm_pqc_keys[system["hsm_id"]] = hsm_pqc_keys.get(system["hsm_id"], 0) + 1
        if needs:
            hsm_load[system["hsm_id"]] = hsm_load.get(system["hsm_id"], 0.0) \
                + asset["hsm_operations_per_second_peak"]
    for hsm in hsm_rows:
        hsm["key_slots_used"] = hsm_pqc_keys.get(hsm["hsm_id"], 0)
    hsm_overloaded = {hid for hid, load in hsm_load.items()
                      if hsms[hid]["pqc_capable_hardware"]
                      and load > hsms[hid]["max_pqc_ops_per_second"]}
    hsm_slots_exhausted = {
        hsm["hsm_id"] for hsm in hsm_rows
        if hsm["pqc_capable_hardware"]
        and hsm["key_slots_used"] * HSM_SLOTS_PER_PQC_KEY > hsm["key_slots"]}

    for asset in assets:
        asset["synthetic_expected_flags"] = derive_flags(
            algorithms, systems, hsms, libraries, asset, anchor, path_days,
            hsm_overloaded, hsm_slots_exhausted, anchor.year + HYBRID_HORIZON_YEARS)

    programme = {
        "name": "Northwind Group cryptographic modernisation",
        "standard": "NIST FIPS 203/204/205, SP 800-208, SP 800-57 Part 1 Rev 5, NSA CNSA 2.0, "
                    "NIST IR 8547 (transition to post-quantum cryptography standards).",
        "as_of_utc": iso_utc(anchor),
        "crq_year_estimate": anchor.year + CRQ_HORIZON_YEARS,
        "crq_horizon_years": CRQ_HORIZON_YEARS,
        "crq_basis": "The year a cryptographically relevant quantum computer is assumed to "
                     "exist. It is an assumption, not a forecast; the whole plan is a function "
                     "of it, so it is published rather than buried.",
        "minimum_classical_strength_bits": MIN_CLASSICAL_STRENGTH_BITS,
        "minimum_quantum_strength_bits": MIN_QUANTUM_STRENGTH_BITS,
        "working_days_per_year": WORKING_DAYS_PER_YEAR,
        "hybrid_required_until_year": anchor.year + HYBRID_HORIZON_YEARS,
        "certificate_expiry_warning_days": CERT_EXPIRY_WARNING_DAYS,
        "initial_congestion_window_segments": INITCWND_SEGMENTS,
        "tcp_ip_overhead_bytes": TCP_IP_OVERHEAD_BYTES,
        "certificate_overhead_bytes": CERTIFICATE_OVERHEAD_BYTES,
        "handshake_fixed_overhead_bytes": HANDSHAKE_FIXED_OVERHEAD_BYTES,
        "hsm_slots_per_pqc_key": HSM_SLOTS_PER_PQC_KEY,
        "security_category_bits": {str(k): v for k, v in CATEGORY_BITS.items()},
        "target_security_category_by_classification": TARGET_CATEGORY_BY_CLASSIFICATION,
        "crypto_period_days_by_asset_type": CRYPTO_PERIOD_DAYS,
        "confidentiality_kinds": list(CONFIDENTIALITY_KINDS),
        "successor_kind": {k: v for k, v in SUCCESSOR_KIND.items()},
        "signature_kinds": list(SIGNATURE_KINDS),
        "milestones": [
            {"milestone_id": "M1", "name": "Inventory complete and signed off",
             "deadline_year": anchor.year + 1,
             "note": "You cannot migrate what you cannot see."},
            {"milestone_id": "M2", "name": "Browser-facing TLS on hybrid key exchange",
             "deadline_year": anchor.year + 2,
             "note": "Key establishment first: it is the part a harvester can use."},
            {"milestone_id": "M3", "name": "All tier-one signing on ML-DSA",
             "deadline_year": anchor.year + 4, "note": "Authenticity follows confidentiality."},
            {"milestone_id": "M4", "name": "CNSA 2.0 exclusive use for national security systems",
             "deadline_year": anchor.year + 7,
             "note": "The published deadline the plan is measured against."},
        ],
        "notes": "Synthetic estate. Every system, key and module is fictional.",
    }

    return {
        "programme": programme,
        "algorithms": algorithm_rows,
        "hardware_security_modules": hsm_rows,
        "libraries": library_rows,
        "systems": system_rows,
        "assets": assets,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, an acyclic dependency graph."""
    algorithms = {a["algorithm_id"]: a for a in body["algorithms"]}
    if len(algorithms) != len(body["algorithms"]):
        raise AssertionError("duplicate algorithm_id")
    systems = {s["system_id"]: s for s in body["systems"]}
    if len(systems) != len(body["systems"]):
        raise AssertionError("duplicate system_id")
    hsms = {h["hsm_id"] for h in body["hardware_security_modules"]}
    libraries = {lib["library_id"] for lib in body["libraries"]}
    order = {sid: index for index, sid in enumerate(systems)}
    for system in body["systems"]:
        if system["hsm_id"] is not None and system["hsm_id"] not in hsms:
            raise AssertionError(f"{system['system_id']}: unknown hsm")
        if system["library_id"] not in libraries:
            raise AssertionError(f"{system['system_id']}: unknown library")
        for dependency in system["depends_on"]:
            if dependency not in systems:
                raise AssertionError(f"{system['system_id']}: unknown dependency")
            if order[dependency] >= order[system["system_id"]]:
                raise AssertionError(f"{system['system_id']}: the dependency graph has a cycle")
    seen = set()
    for asset in body["assets"]:
        aid = asset["asset_id"]
        if aid in seen:
            raise AssertionError(f"duplicate asset_id {aid}")
        seen.add(aid)
        if asset["system_id"] not in systems:
            raise AssertionError(f"{aid}: unknown system")
        if asset["algorithm_id"] not in algorithms:
            raise AssertionError(f"{aid}: unknown algorithm")
        if asset["algorithm_kind"] != algorithms[asset["algorithm_id"]]["kind"]:
            raise AssertionError(f"{aid}: the kind does not match the algorithm")
        for link in asset["issuing_chain"]:
            if link not in algorithms:
                raise AssertionError(f"{aid}: unknown issuer algorithm")
        if asset["kex_algorithm_id"] is not None \
                and asset["kex_algorithm_id"] not in algorithms:
            raise AssertionError(f"{aid}: unknown key-exchange algorithm")
        if asset["protocol"] is None and asset["handshake_latency_budget_ms"] is not None:
            raise AssertionError(f"{aid}: a latency budget without a protocol")
        if asset["rotation_period_days"] <= 0:
            raise AssertionError(f"{aid}: a non-positive crypto-period")
        if asset["remediation_effort_days"] <= 0:
            raise AssertionError(f"{aid}: a non-positive remediation effort")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "crypto_inventory", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["assets"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Synthetic cryptographic inventory. Key sizes and wire sizes "
                                  "are the real figures from the standards named; the estate "
                                  "itself is invented."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    assets = payload["assets"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for asset in assets:
        scenarios[asset["synthetic_scenario"]] = scenarios.get(asset["synthetic_scenario"], 0) + 1
        for flag in asset["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    quantum_exposed = sum(1 for a in assets if "SHOR_BROKEN" in a["synthetic_expected_flags"]
                          or "GROVER_WEAKENED" in a["synthetic_expected_flags"])
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"expected flags: {dict(sorted(flags.items()))}",
            f"{len(assets)} assets over {len(payload['systems'])} systems, "
            f"{len(payload['algorithms'])} algorithms, "
            f"{len(payload['hardware_security_modules'])} HSMs, "
            f"{len(payload['libraries'])} libraries; "
            f"{quantum_exposed} assets are quantum-exposed today"]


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
