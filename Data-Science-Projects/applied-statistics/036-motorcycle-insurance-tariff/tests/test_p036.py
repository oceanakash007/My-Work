import numpy as np
import pandas as pd
import pytest

from p036 import tariff as T


def test_classes_bins():
    raw = pd.DataFrame({"agarald": [0, 17, 18, 70], "kon": "M", "zon": 1, "mcklass": 3, "fordald": [0, 1, 2, 30], "bonuskl": [1, 3, 5, 7],
                        "duration": 1.0, "antskad": 0, "skadkost": 0})
    d = T.classes(raw, [0, 18, 25, 35, 45, 55, 65, 200], [0, 2, 5, 9, 15, 200])
    assert d.age_g.tolist() == ["0-17", "0-17", "18-24", "65+"]
    assert d.vehage_g.tolist() == ["0-1", "0-1", "2-4", "15+"]
    assert d.bonus_g.tolist() == ["1-2", "3-4", "5-7", "5-7"]


def test_buhlmann_straub_shrinkage():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 50)
    true = np.exp(rng.normal(0, 0.2, 30))[g]
    E = np.full(len(g), 2.0)
    E[g < 5] = 0.05  # sparse groups
    O = rng.poisson(true * E)
    cr = T.buhlmann_straub(O, E, g)
    assert cr.Z.loc[0] < cr.Z.loc[20]
    assert 0 < cr.Z.min() and cr.Z.max() < 1
    # credibility estimates are closer to the truth on average than raw ratios
    tr = pd.Series(np.exp(np.log(true)), index=g).groupby(level=0).first()
    assert np.mean((cr.cred_ratio - tr) ** 2) < np.mean((cr.ratio - tr) ** 2)
