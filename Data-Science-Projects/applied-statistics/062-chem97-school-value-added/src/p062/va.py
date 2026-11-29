"""Random-intercept school effects (BLUPs) with posterior standard deviations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def school_effects(df: pd.DataFrame, formula: str, group: str = "school"):
    fit = smf.mixedlm(formula, df, groups=df[group]).fit(reml=True)
    tau2 = float(fit.cov_re.iloc[0, 0])
    s2 = float(fit.scale)
    n = df.groupby(group).size()
    u = pd.Series({k: float(v.iloc[0]) for k, v in fit.random_effects.items()})
    sd = np.sqrt(tau2 * s2 / (n.reindex(u.index) * tau2 + s2))
    return fit, pd.DataFrame({"u": u, "sd": sd, "n": n.reindex(u.index)}), tau2, s2
