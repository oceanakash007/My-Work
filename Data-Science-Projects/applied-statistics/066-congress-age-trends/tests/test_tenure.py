import pandas as pd

from p066.tenure import add_service


def test_service_counts():
    d = pd.DataFrame({"bioguide": ["a", "a", "a", "b", "b"], "congress": [80, 81, 82, 81, 83], "chamber": ["house"] * 5})
    x = add_service(d).set_index(["bioguide", "congress"])
    assert x.loc[("a", 82), "prior"] == 2 and x.loc[("b", 83), "prior"] == 1
    assert x.loc[("a", 80), "newcomer"] == 1 and x.loc[("a", 80), "left_censored"] == 1 and x.loc[("b", 81), "left_censored"] == 0
