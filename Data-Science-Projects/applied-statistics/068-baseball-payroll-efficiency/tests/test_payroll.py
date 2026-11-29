import numpy as np
import pandas as pd

from p068.payroll import team_payroll


def test_relative_payroll_mean_one():
    sal = pd.DataFrame({"yearID": [2000] * 4, "teamID": ["A", "A", "B", "B"], "salary": [1, 1, 3, 3]})
    teams = pd.DataFrame({"yearID": [2000, 2000], "teamID": ["A", "B"], "lgID": ["AL", "AL"], "franchID": ["A", "B"],
                          "W": [81, 81], "L": [81, 81], "R": [700, 800], "RA": [700, 700]})
    t = team_payroll(sal, teams)
    assert np.isclose(t.rel_pay.mean(), 1) and np.isclose(t.rel_pay.iloc[1], 1.5) and np.isclose(t.wpct.iloc[0], 0.5)
