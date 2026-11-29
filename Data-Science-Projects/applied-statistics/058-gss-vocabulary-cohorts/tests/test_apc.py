import numpy as np
import pandas as pd

from p058 import apc as A


def test_cohort_and_identity():
    d = pd.DataFrame({"year": [1990, 2000, 2010], "age": [30, 47, 22]})
    c = A.add_cohort(d, 5)
    assert c.birth.tolist() == [1960, 1953, 1988] and c.cohort.tolist() == [1960, 1950, 1985]
    assert A.linear_dependence(c) < 1e-8
