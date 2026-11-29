"""Parse the mixed first-appearance date formats ('Aug-62' for Marvel, '1985, February' for DC)."""
from __future__ import annotations

import re

import numpy as np


def first_year(s, pivot: int = 39):
    if not isinstance(s, str):
        return np.nan
    s = s.strip()
    m = re.match(r"^(\d{4})", s)
    if m:
        return int(m.group(1))
    m = re.match(r"^[A-Za-z]{3}-(\d{2})$", s)
    if m:
        yy = int(m.group(1))
        return 1900 + yy if yy >= pivot else 2000 + yy
    return np.nan
