import pandas as pd

from p055 import sun as S

LAT, LON = 44.98, -93.27


def local(ts):
    return ts.tz_localize("UTC").tz_convert("America/Chicago")


def test_minneapolis_summer_and_winter_sunset():
    s = local(S.sunset_utc("2017-06-21", LAT, LON))
    assert s.hour == 21 and s.minute <= 10      # about 21:03 CDT
    w = local(S.sunset_utc("2017-12-21", LAT, LON))
    assert w.hour == 16 and 25 <= w.minute <= 40  # about 16:33 CST


def test_dusk_after_sunset_by_about_half_an_hour():
    gap = (S.dusk_utc("2017-03-20", LAT, LON) - S.sunset_utc("2017-03-20", LAT, LON)).total_seconds() / 60
    assert 25 < gap < 40
