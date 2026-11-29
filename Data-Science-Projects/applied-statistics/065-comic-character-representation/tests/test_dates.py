import numpy as np

from p065.dates import first_year


def test_formats():
    assert first_year("Aug-62") == 1962
    assert first_year("Jan-10") == 2010
    assert first_year("Mar-41") == 1941
    assert first_year("1985, February") == 1985
    assert np.isnan(first_year(None)) and np.isnan(first_year("unknown"))
