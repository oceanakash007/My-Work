"""Seeds, timing and software versions for the reproducibility record."""
from __future__ import annotations

import importlib
import platform
import random
import time
from contextlib import contextmanager

import numpy as np

PACKAGES = ["numpy", "pandas", "scipy", "sklearn", "statsmodels", "lightgbm", "lifelines", "sksurv",
            "linearmodels", "arch", "hmmlearn", "nltk", "matplotlib"]


def seed_everything(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in PACKAGES:
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            pass
    return out


@contextmanager
def timer(store: dict, key: str):
    t0 = time.time()
    yield
    store[key] = round(time.time() - t0, 2)
