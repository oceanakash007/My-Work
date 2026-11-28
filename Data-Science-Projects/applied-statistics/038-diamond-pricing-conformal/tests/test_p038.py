import numpy as np
import pytest

from p038 import conformal as C


def test_qhat_finite_sample():
    s = np.arange(1, 10, dtype=float)  # n = 9
    assert C.qhat(s, 0.1) == 9.0       # ceil(10 * 0.9) = 9th
    assert C.qhat(s, 0.5) == 5.0


def test_marginal_coverage_heteroskedastic():
    rng = np.random.default_rng(0)
    covs = {"split": [], "norm": [], "cqr": []}
    for r in range(30):
        x = rng.uniform(0, 1, 4000)
        y = 2 * x + rng.normal(0, 0.1 + x, 4000)
        f = 2 * x
        s = 0.1 + x
        cal, te = slice(0, 2000), slice(2000, 4000)
        lo, hi = C.split_conformal(y[cal], f[cal], f[te], 0.1)
        covs["split"].append(C.coverage(y[te], lo, hi))
        lo, hi = C.normalised_conformal(y[cal], f[cal], s[cal], f[te], s[te], 0.1)
        covs["norm"].append(C.coverage(y[te], lo, hi))
        lo, hi = C.cqr(y[cal], f[cal] - s[cal], f[cal] + s[cal], f[te] - s[te], f[te] + s[te], 0.1)
        covs["cqr"].append(C.coverage(y[te], lo, hi))
    for v in covs.values():
        assert np.mean(v) == pytest.approx(0.9, abs=0.01)
