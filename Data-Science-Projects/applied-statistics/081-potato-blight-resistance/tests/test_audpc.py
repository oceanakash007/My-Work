import numpy as np

from p081.audpc import audpc


def test_audpc():
    assert audpc([0, 10], [9, 9]) == 0
    assert np.isclose(audpc([0, 10, 20], [9, 5, 1]), 4.0)
    assert np.isclose(audpc([20, 0, 10], [1, 9, 5]), 4.0)
