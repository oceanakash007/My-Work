import pandas as pd

from p060 import calendar as C


def test_special_days():
    d = pd.date_range("1987-01-01", "1987-12-31")
    X = C.features(d, 2)
    assert X.loc["1987-11-26", "thanksgiving"] == 1 and X.thanksgiving.sum() == 1
    assert X.loc["1987-02-13", "fri13"] == 1 and X.loc["1987-11-13", "fri13"] == 1 and X.fri13.sum() == 3
    assert X.loc["1987-07-04", "july4"] == 1 and X.christmas.sum() == 1
