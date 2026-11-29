import numpy as np

from p069 import football as F


def test_score_matrix_and_outcomes():
    M = F.score_matrix(1.5, 1.0, 0.0)
    assert np.isclose(M.sum(), 1)
    p = F.outcome_probs(M)
    assert np.isclose(p.sum(), 1) and p[0] > p[2]
    Md = F.score_matrix(1.5, 1.0, -0.1)
    assert F.outcome_probs(Md)[1] > p[1]  # negative rho raises 0-0 and 1-1


def test_rps_bounds():
    assert F.rps(np.array([1, 0, 0]), 0) == 0
    assert F.rps(np.array([0, 0, 1]), 0) == 1
    assert np.isclose(F.rps(np.array([1 / 3] * 3), 1), (1 / 9 + 1 / 9) / 2)


def test_elo_symmetry():
    assert np.isclose(F.elo_expect(1500, 1500, 0), 0.5) and F.elo_expect(1500, 1500, 70) > 0.5
