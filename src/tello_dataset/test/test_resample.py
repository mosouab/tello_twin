import math

import numpy as np

from tello_dataset.resample import hold, interp_with_gaps, savgol, savgol_window


def test_interp_bridges_short_gaps_only():
    ts = np.array([0.0, 0.01, 0.02, 0.04, 0.20, 0.21])             # 20 ms gap bridged, 160 ms gap not
    vals = ts * 10.0
    grid = np.array([0.005, 0.03, 0.10, 0.205, 0.30, -0.1, 0.21])
    out, ok = interp_with_gaps(ts, vals, grid, max_gap=0.05)
    assert ok.tolist() == [True, True, False, True, False, False, True]
    assert np.allclose(out[ok], grid[ok] * 10.0) and np.all(np.isnan(out[~ok]))


def test_interp_two_dimensional_and_empty():
    out, ok = interp_with_gaps([0.0, 1.0], np.array([[0.0, 2.0], [1.0, 4.0]]), [0.5], max_gap=2.0)
    assert ok[0] and np.allclose(out, [[0.5, 3.0]])
    out, ok = interp_with_gaps([], np.empty(0), [0.0, 1.0], 1.0)
    assert not ok.any() and np.all(np.isnan(out))


def test_hold_with_max_age_and_objects():
    out, ok = hold([0.0, 1.0], np.array([5.0, 6.0]), [-1.0, 0.5, 1.0, 1.2, 3.0], max_age=1.0)
    assert ok.tolist() == [False, True, True, True, False]
    assert out[1] == 5.0 and out[2] == 6.0 and math.isnan(out[0]) and math.isnan(out[4])
    labels, ok = hold([0.0, 1.0], np.array(["a", "b"], dtype=object), [0.5, 2.0])
    assert labels.tolist() == ["a", "b"] and ok.all()


def test_savgol_differentiates_a_quadratic_exactly():
    dt = 0.01
    t = np.arange(0.0, 2.0, dt)
    x = 3.0 * t ** 2 + 2.0 * t
    w = savgol_window(0.15, 100.0, 2)
    assert w == 15
    v = savgol(x, w, 2, 1, dt)
    a = savgol(x, w, 2, 2, dt)
    inner = slice(w // 2, -(w // 2))
    assert np.allclose(v[inner], 6.0 * t[inner] + 2.0) and np.allclose(a[inner], 6.0)
    assert np.isnan(v[0]) and np.isnan(v[-1])                       # no extrapolation at the edges
    x[100] = np.nan
    assert np.isnan(savgol(x, w, 2, 1, dt)[95:106]).all()           # nor across a gap
