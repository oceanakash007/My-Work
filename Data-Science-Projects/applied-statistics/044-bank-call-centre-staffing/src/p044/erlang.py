"""Erlang C queueing formulas for call-centre staffing."""
from __future__ import annotations

import numpy as np


def erlang_b(n: int, a: float) -> float:
    """Blocking probability with n servers and offered load a (Erlangs), stable recursion."""
    b = 1.0
    for k in range(1, n + 1):
        b = a * b / (k + a * b)
    return b


def erlang_c(n: int, a: float) -> float:
    """Probability an arriving call waits (M/M/n). Returns 1 if the system is unstable (n <= a)."""
    if n <= a:
        return 1.0
    b = erlang_b(n, a)
    return n * b / (n - a * (1 - b))


def service_level(n: int, a: float, aht: float, t: float) -> float:
    """Fraction of calls answered within t seconds."""
    if n <= a:
        return 0.0
    return 1.0 - erlang_c(n, a) * np.exp(-(n - a) * t / aht)


def agents_needed(calls: float, interval_s: float, aht: float, t: float, target: float) -> int:
    """Smallest number of agents meeting the service-level target for the given call volume."""
    a = calls * aht / interval_s
    if a <= 0:
        return 0
    n = max(1, int(np.floor(a)) + 1)
    while service_level(n, a, aht, t) < target:
        n += 1
    return n
