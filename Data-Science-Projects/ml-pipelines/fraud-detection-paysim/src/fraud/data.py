"""Loading the PaySim log and generating a schema-identical synthetic sample."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]
DTYPES = {
    "step": "int32", "type": "category", "amount": "float64",
    "nameOrig": "string", "oldbalanceOrg": "float64", "newbalanceOrig": "float64",
    "nameDest": "string", "oldbalanceDest": "float64", "newbalanceDest": "float64",
    "isFraud": "int8", "isFlaggedFraud": "int8",
}
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def load_transactions(raw_path: str | Path, cache_parquet: bool = True) -> pd.DataFrame:
    """Read the PaySim CSV with explicit dtypes, sorted chronologically.

    The full log is 6.36M rows (~470 MB CSV). With these dtypes it needs
    roughly 1.5 GB of RAM; the parquet cache makes later runs load in seconds.
    """
    raw_path = Path(raw_path)
    cache = raw_path.with_suffix(".parquet")
    if cache_parquet and cache.exists() and cache.stat().st_mtime >= raw_path.stat().st_mtime:
        df = pd.read_parquet(cache)
    else:
        if not raw_path.exists():
            raise FileNotFoundError(
                f"{raw_path} not found. Run `make sample` for a synthetic sample, "
                "or download PaySim from Kaggle (see README)."
            )
        df = pd.read_csv(raw_path, dtype=DTYPES, usecols=COLUMNS)
        if cache_parquet:
            df.to_parquet(cache, index=False)
    validate(df)
    # Stable sort keeps the file order inside each hour.
    return df.sort_values("step", kind="stable").reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    """Fail fast on schema or content problems."""
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[COLUMNS].isna().any().any():
        raise ValueError("Unexpected missing values in the transaction log")
    if (df["amount"] < 0).any():
        raise ValueError("Negative transaction amounts")
    unknown = set(df["type"].astype(str).unique()) - set(TYPES)
    if unknown:
        raise ValueError(f"Unknown transaction types: {sorted(unknown)}")
    if not set(df["isFraud"].unique()) <= {0, 1}:
        raise ValueError("isFraud must be binary")


def make_synthetic_paysim(n_rows: int = 300_000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic log with the PaySim schema.

    This exists ONLY to test that the code runs end to end without the real
    file. It imitates PaySim's broad structure (type mix, fraud confined to
    TRANSFER / CASH_OUT, many frauds draining the account) but its numbers say
    nothing about real fraud, and metrics measured on it are not findings.
    """
    rng = np.random.default_rng(seed)
    n = n_rows
    step = np.sort(rng.integers(1, 745, size=n)).astype("int32")
    ttype = rng.choice(TYPES, size=n, p=[0.22, 0.35, 0.01, 0.34, 0.08])

    amount = np.round(rng.lognormal(mean=11.0, sigma=1.4, size=n), 2)
    old_org = np.round(rng.lognormal(mean=11.5, sigma=1.8, size=n), 2)
    old_org[rng.random(n) < 0.30] = 0.0

    name_orig = np.char.add("C", rng.integers(10**8, 10**9, size=n).astype(str))
    dest_pool = rng.integers(10**8, 10**9, size=max(n // 6, 10))
    name_dest = np.char.add("C", rng.choice(dest_pool, size=n).astype(str))
    is_payment = ttype == "PAYMENT"
    name_dest[is_payment] = np.char.add(
        "M", rng.integers(10**8, 10**9, size=is_payment.sum()).astype(str))

    # Fraud: only TRANSFER / CASH_OUT, more likely at night and for big balances.
    eligible = np.isin(ttype, ["TRANSFER", "CASH_OUT"]) & (old_org > 0)
    hour = step % 24
    p = 0.012 * np.where((hour >= 1) & (hour <= 6), 2.5, 1.0)
    p = p * np.clip(np.log10(old_org + 10) / 5.0, 0.3, 2.0)
    fraud = eligible & (rng.random(n) < p)

    drains = fraud & (rng.random(n) < 0.80)          # most frauds empty the account
    amount[drains] = old_org[drains]
    partial = fraud & ~drains
    amount[partial] = np.round(old_org[partial] * rng.uniform(0.2, 0.9, partial.sum()), 2)
    # Legitimate look-alikes so the task is not trivially separable.
    lookalike = eligible & ~fraud & (rng.random(n) < 0.01)
    amount[lookalike] = old_org[lookalike]

    mule_pool = rng.integers(10**8, 10**9, size=max(n // 2000, 5))
    to_mule = fraud & (rng.random(n) < 0.6)
    name_dest[to_mule] = np.char.add("C", rng.choice(mule_pool, size=to_mule.sum()).astype(str))

    inflow = ttype == "CASH_IN"
    new_org = np.where(inflow, old_org + amount, np.maximum(old_org - amount, 0.0))
    old_dest = np.round(rng.lognormal(mean=12.0, sigma=1.8, size=n), 2)
    old_dest[is_payment | (rng.random(n) < 0.25)] = 0.0
    new_dest = np.where(inflow, np.maximum(old_dest - amount, 0.0), old_dest + amount)
    new_dest[is_payment] = 0.0
    quirk = fraud & (rng.random(n) < 0.5)             # PaySim-style unreconciled balances
    old_dest[quirk] = 0.0
    new_dest[quirk] = 0.0

    flagged = (ttype == "TRANSFER") & (amount > 200_000) & fraud & (rng.random(n) < 0.1)

    df = pd.DataFrame({
        "step": step, "type": ttype, "amount": amount, "nameOrig": name_orig,
        "oldbalanceOrg": old_org, "newbalanceOrig": np.round(new_org, 2),
        "nameDest": name_dest, "oldbalanceDest": old_dest,
        "newbalanceDest": np.round(new_dest, 2),
        "isFraud": fraud.astype("int8"), "isFlaggedFraud": flagged.astype("int8"),
    })
    return df[COLUMNS]
