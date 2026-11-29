import numpy as np

from p070.lmdi import factors, kaya_lmdi


def test_lmdi_exact_sum():
    f0 = factors(10.0, 100.0, 50.0, 20.0)
    f1 = factors(12.0, 150.0, 60.0, 18.0)
    parts = kaya_lmdi(20.0, 18.0, f0, f1)
    assert np.isclose(sum(parts.values()), -2.0)
    assert parts["Population"] > 0 and parts["Carbon intensity (CO2 per energy)"] < 0
