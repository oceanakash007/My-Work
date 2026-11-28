import numpy as np

from p057 import sensitivity as S


def test_rv_known_values():
    # Cinelli & Hazlett (2020) Darfur example: t = 4.18, dof = 783 -> RV ~ 0.139, RV_alpha ~ 0.076
    assert abs(S.robustness_value(4.18, 783) - 0.139) < 0.003
    assert abs(S.robustness_value(4.18, 783, alpha=0.05) - 0.076) < 0.003


def test_rv_monotone_and_zero_when_insignificant():
    assert S.robustness_value(10, 1000) > S.robustness_value(5, 1000)
    assert S.robustness_value(1.0, 1000, alpha=0.05) == 0.0
    assert abs(S.partial_r2(4.18, 783) - 0.022) < 0.001
