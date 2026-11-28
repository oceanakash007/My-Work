"""Global chronological split and the evaluation set built from it.

Why not leave-one-out: holding out each user's last item lets the model train
on interactions that happened after another user's test item, so it learns
from the future (for example, which items became popular later). A single
global cutoff reproduces what a deployed system actually knows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse


def cutoffs(df: pd.DataFrame, train_frac: float, val_frac: float,
            explicit: list[int] | None = None) -> tuple[int, int]:
    """Timestamps t1 < t2: train is before t1, validation is [t1, t2), test is from t2."""
    if explicit:
        t1, t2 = (int(x) for x in explicit)
    else:
        if not 0 < train_frac < train_frac + val_frac < 1:
            raise ValueError("Need 0 < train_frac < train_frac + val_frac < 1")
        t1, t2 = (int(x) for x in df["timestamp"].quantile([train_frac, train_frac + val_frac]))
    if not df["timestamp"].min() < t1 < t2 <= df["timestamp"].max():
        raise ValueError("Cutoffs must fall inside the data's time range, in order")
    return t1, t2


@dataclass
class EvalSet:
    X: sparse.csr_matrix        # (users, items) history known when recommending
    T: sparse.csr_matrix        # (users, items) held-out interactions on known items
    n_targets: np.ndarray       # held-out interactions per user, INCLUDING unknown (new) items
    users: np.ndarray           # row indices of the users that are scored
    user_ids: np.ndarray
    item_ids: np.ndarray
    stats: dict


def build_eval(history: pd.DataFrame, future: pd.DataFrame, max_users: int | None,
               seed: int) -> EvalSet:
    """Index users and items from ``history`` only, and attach ``future`` as targets.

    Users with no history cannot be personalised and are excluded (their share
    is reported). Held-out items that did not exist in the history cannot be
    recommended by any model here; they stay in each user's target count, so
    they lower recall for every model equally instead of being hidden.
    """
    u_codes, user_ids = pd.factorize(history["user_id"], sort=True)
    i_codes, item_ids = pd.factorize(history["item_id"], sort=True)
    shape = (len(user_ids), len(item_ids))
    X = sparse.csr_matrix((np.ones(len(history), dtype="float32"), (u_codes, i_codes)), shape=shape)
    X.data[:] = 1.0

    fu = pd.Index(user_ids).get_indexer(future["user_id"])
    fi = pd.Index(item_ids).get_indexer(future["item_id"])
    known_user = fu >= 0
    n_targets = np.bincount(fu[known_user], minlength=shape[0])
    both = known_user & (fi >= 0)
    T = sparse.csr_matrix((np.ones(both.sum(), dtype="float32"), (fu[both], fi[both])), shape=shape)
    T.data[:] = 1.0

    users = np.flatnonzero(n_targets > 0)
    sampled = False
    if max_users and len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
        sampled = True
    stats = {
        "history_interactions": int(len(history)), "future_interactions": int(len(future)),
        "users_in_history": shape[0], "items_in_history": shape[1],
        "share_future_from_new_users": float(1 - known_user.mean()) if len(future) else 0.0,
        "share_targets_on_new_items": float(1 - both.sum() / max(known_user.sum(), 1)),
        "eval_users": int(len(users)), "eval_users_sampled": sampled,
    }
    return EvalSet(X, T, n_targets, users, np.asarray(user_ids), np.asarray(item_ids), stats)
