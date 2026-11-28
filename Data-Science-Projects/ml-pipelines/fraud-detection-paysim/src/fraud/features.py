"""Feature engineering with an explicit information boundary.

Two feature sets are defined by WHEN the information exists:

* ``pre_auth``  - known before the transaction is executed. This is the only
  set a real-time blocking model may use.
* ``post_hoc``  - additionally uses post-transaction balances
  (``newbalanceOrig`` / ``newbalanceDest``). Valid only for after-the-fact
  monitoring; using it for blocking would be target leakage.

History features count activity in strictly earlier time steps, so a row never
sees its own hour or the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TYPES

HISTORY = [
    "dest_prior_count", "dest_prior_amount", "orig_prior_count", "orig_prior_amount",
]
PRE_AUTH_BASE = [
    *[f"type_{t}" for t in TYPES],
    "log_amount", "hour", "day_of_week",
    "log_oldbalanceOrg", "log_oldbalanceDest",
    "amount_to_orig_balance", "amount_to_dest_balance",
    "drains_account", "orig_balance_zero", "dest_balance_zero", "dest_is_merchant",
]
PRE_AUTH = PRE_AUTH_BASE + HISTORY
POST_ONLY = ["log_newbalanceOrig", "log_newbalanceDest", "err_balance_orig", "err_balance_dest"]
FEATURE_SETS = {
    "pre_auth": PRE_AUTH,
    "pre_auth_no_history": PRE_AUTH_BASE,
    "post_hoc": PRE_AUTH + POST_ONLY,
}


def _prior_activity(df: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    """Count and amount of the account's transactions in strictly earlier steps."""
    per_step = (
        df.groupby([key, "step"], sort=False, observed=True)["amount"]
        .agg(n="size", s="sum")
        .reset_index()
        .sort_values([key, "step"], kind="stable")
    )
    grp = per_step.groupby(key, sort=False, observed=True)
    per_step[f"{prefix}_prior_count"] = grp["n"].cumsum() - per_step["n"]
    per_step[f"{prefix}_prior_amount"] = grp["s"].cumsum() - per_step["s"]
    return per_step.drop(columns=["n", "s"])


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach causal per-account history. Row order and index are preserved."""
    out = df
    for key, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        hist = _prior_activity(df, key, prefix)
        merged = df[[key, "step"]].merge(hist, on=[key, "step"], how="left")
        merged.index = df.index
        out = out.assign(**{c: merged[c] for c in merged.columns if "_prior_" in c})
    return out


def build_features(df: pd.DataFrame, feature_set: str = "pre_auth") -> pd.DataFrame:
    """Return the model matrix for ``feature_set``.

    If the history columns are already present (e.g. supplied by a feature
    store at serving time) they are used as-is; otherwise they are computed.
    """
    cols = FEATURE_SETS[feature_set]
    if any(c in HISTORY for c in cols) and not set(HISTORY) <= set(df.columns):
        df = add_history_features(df)

    X = pd.DataFrame(index=df.index)
    ttype = df["type"].astype(str)
    for t in TYPES:
        X[f"type_{t}"] = (ttype == t).astype("int8")
    X["log_amount"] = np.log1p(df["amount"])
    X["hour"] = (df["step"] % 24).astype("int16")
    X["day_of_week"] = ((df["step"] // 24) % 7).astype("int16")
    X["log_oldbalanceOrg"] = np.log1p(df["oldbalanceOrg"])
    X["log_oldbalanceDest"] = np.log1p(df["oldbalanceDest"])
    X["amount_to_orig_balance"] = np.log1p(df["amount"] / (df["oldbalanceOrg"] + 1.0))
    X["amount_to_dest_balance"] = np.log1p(df["amount"] / (df["oldbalanceDest"] + 1.0))
    X["drains_account"] = ((df["oldbalanceOrg"] > 0) & (df["amount"] >= df["oldbalanceOrg"])).astype("int8")
    X["orig_balance_zero"] = (df["oldbalanceOrg"] == 0).astype("int8")
    X["dest_balance_zero"] = (df["oldbalanceDest"] == 0).astype("int8")
    X["dest_is_merchant"] = df["nameDest"].astype(str).str.startswith("M").astype("int8")
    for c in HISTORY:
        if c in cols:
            v = df[c].astype("float64")
            X[c] = np.log1p(v) if c.endswith("amount") else v
    if feature_set == "post_hoc":
        X["log_newbalanceOrig"] = np.log1p(df["newbalanceOrig"])
        X["log_newbalanceDest"] = np.log1p(df["newbalanceDest"])
        X["err_balance_orig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
        X["err_balance_dest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    return X[cols].astype("float32")
