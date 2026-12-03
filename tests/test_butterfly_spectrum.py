import numpy as np

from glycoshift.gui.plots import _sticks_xy


def test_sticks_xy_positive_sign() -> None:
    mz = np.array([100.0, 200.0], dtype=float)
    y = np.array([10.0, 20.0], dtype=float)
    _x, out = _sticks_xy(mz, y, sign=1.0)
    assert float(np.nanmax(out)) == 20.0
    assert float(np.nanmin(out)) == 0.0


def test_sticks_xy_negative_sign() -> None:
    mz = np.array([100.0, 200.0], dtype=float)
    y = np.array([10.0, 20.0], dtype=float)
    _x, out = _sticks_xy(mz, y, sign=-1.0)
    assert float(np.nanmin(out)) == -20.0
    assert float(np.nanmax(out)) == 0.0
