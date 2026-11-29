import numpy as np
import pandas as pd

from p080.fw import env_index, fw


def test_fw_recovers_slopes():
    rng = np.random.default_rng(0)
    envs = [f"e{i}" for i in range(30)]
    e = dict(zip(envs, rng.normal(0, 2, 30)))
    rows = [{"gen": g, "env": en, "y": 10 + b * e[en] + rng.normal(0, 0.2)} for g, b in [("A", 1.0), ("B", 0.5), ("C", 1.5)] for en in envs]
    cell = pd.DataFrame(rows)
    idx = env_index(cell)
    assert abs(fw(cell, idx, "C")["slope"] / fw(cell, idx, "B")["slope"] - 3) < 0.3
