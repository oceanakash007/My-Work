import numpy as np
import pandas as pd

from p078.trend import eb_shrink, nb_trend


def test_nb_trend_recovers_decline():
    rng = np.random.default_rng(0)
    years = np.arange(1970, 2018)
    hours = rng.uniform(100, 300, len(years))
    mu = hours * 0.5 * np.exp(-0.2 * (years - 2000) / 10)
    df = pd.DataFrame({"year": years, "hours": hours, "count": rng.negative_binomial(5, 5 / (5 + mu))})
    b, se = nb_trend(df)
    assert abs(b + 0.2) < 3 * se + 0.05


def test_eb_shrinks_noisy_more():
    post, tau = eb_shrink([1.0, 1.0, -1.0, 0.0, 0.5], [0.1, 1.0, 0.1, 0.1, 0.1])
    assert abs(post[1]) < abs(post[0]) and tau > 0
