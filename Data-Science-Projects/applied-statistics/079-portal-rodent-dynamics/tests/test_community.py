import numpy as np
import pandas as pd

from p079.community import plot_year, shannon


def test_shannon():
    assert shannon([10, 0]) == 0 and np.isclose(shannon([5, 5]), np.log(2))


def test_plot_year():
    s = pd.DataFrame({"record_id": range(5), "plot_id": 1, "year": 1980, "species_id": ["DM", "DM", "PP", "PP", "PE"]})
    r = plot_year(s, ["DM"]).iloc[0]
    assert r.krat == 2 and r.other == 3 and r.richness == 3
