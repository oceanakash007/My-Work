import numpy as np

from p044 import erlang as E, forecast as F


def test_erlang_c_known_value():
    # classic textbook example: A = 10 Erlangs, 12 agents -> P(wait) ~ 0.449
    assert abs(E.erlang_c(12, 10.0) - 0.449) < 0.002


def test_service_level_increases_with_agents():
    sl = [E.service_level(n, 20.0, 180, 20) for n in range(21, 30)]
    assert all(np.diff(sl) > 0) and E.service_level(20, 20.0, 180, 20) == 0.0


def test_agents_needed_meets_target_minimally():
    n = E.agents_needed(600, 1800, 240, 20, 0.8)
    a = 600 * 240 / 1800
    assert E.service_level(n, a, 240, 20) >= 0.8 > E.service_level(n - 1, a, 240, 20)


def test_nb_quantile_reduces_to_poissonish():
    q = F.nb_quantile(np.array([100.0]), 1e-8, 0.5)
    assert abs(q[0] - 100) <= 1


def test_glm_recovers_profile():
    rng = np.random.default_rng(0)
    prof = 50 + 30 * np.sin(np.linspace(0, np.pi, 24))
    wd = np.tile(np.arange(5), 6)
    hist = rng.poisson(np.outer(np.ones(len(wd)), prof))
    mu, alpha, disp = F.glm_forecast(hist.astype(float), wd, 0)
    assert np.mean(np.abs(mu - prof) / prof) < 0.08 and disp < 1.3
