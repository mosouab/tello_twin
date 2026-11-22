"""Resampling helpers for the builder: gap-aware interpolation, zero-order hold, Savitzky-Golay filters."""
from __future__ import annotations

import math

import numpy as np


def interp_with_gaps(ts, values, grid, max_gap: float):
    """Linear interpolation of `values` (n, or n x m) at `grid`; NaN where the bracketing samples are more than
    `max_gap` apart or the grid point is outside the samples. `ts` must be increasing. Returns (out, valid)."""
    ts = np.asarray(ts, dtype=float)
    values = np.asarray(values, dtype=float)
    grid = np.asarray(grid, dtype=float)
    two_d = values.ndim == 2
    vals = values if two_d else values[:, None]
    if ts.size == 0:
        out = np.full((grid.size, vals.shape[1]), np.nan)
        return (out if two_d else out[:, 0]), np.zeros(grid.size, dtype=bool)
    idx = np.searchsorted(ts, grid)
    i0, i1 = np.clip(idx - 1, 0, ts.size - 1), np.clip(idx, 0, ts.size - 1)
    exact = (idx < ts.size) & (ts[i1] == grid)
    gap = ts[i1] - ts[i0]
    valid = ((idx > 0) & (idx < ts.size) & (gap <= max_gap)) | exact
    w = np.where(gap > 0, (grid - ts[i0]) / np.where(gap > 0, gap, 1.0), 0.0)
    out = vals[i0] + (vals[i1] - vals[i0]) * w[:, None]
    out[exact] = vals[i1[exact]]
    out[~valid] = np.nan
    return (out if two_d else out[:, 0]), valid


def unwrap_finite(values) -> np.ndarray:
    """np.unwrap over the finite values only: a NaN (a missing SDK field) stays NaN and does not spread into
    the rest of the signal, as it does with np.unwrap."""
    v = np.array(values, dtype=float)
    ok = np.isfinite(v)
    v[ok] = np.unwrap(v[ok])
    return v


def hold(ts, values, grid, max_age: float = math.inf):
    """Zero-order hold: at each grid time, the last sample at or before it, if not older than `max_age`.
    NaN before the first sample and beyond max_age. `ts` must be increasing. Returns (out, valid)."""
    ts = np.asarray(ts, dtype=float)
    values = np.asarray(values)
    grid = np.asarray(grid, dtype=float)
    if ts.size == 0:
        return np.full(grid.size, np.nan), np.zeros(grid.size, dtype=bool)
    idx = np.searchsorted(ts, grid, side="right") - 1
    j = np.clip(idx, 0, ts.size - 1)
    ok = (idx >= 0) & (grid - ts[j] <= max_age)
    out = values[j]
    if out.dtype.kind == "f":
        out = np.where(ok, out, np.nan)
    return out, ok


def savgol_window(seconds: float, rate: float, order: int) -> int:
    """Odd window length in samples for `seconds` at `rate`, at least order + 2."""
    w = max(int(round(seconds * rate)), order + 2)
    return w if w % 2 else w + 1


def savgol(x, window: int, order: int, deriv: int, dt: float) -> np.ndarray:
    """Savitzky-Golay smoothing (deriv 0) or derivative of a regularly sampled signal. NaN within half a
    window of the edges and wherever the window touches a NaN: no extrapolation across gaps."""
    x = np.asarray(x, dtype=float)
    h = window // 2
    k = np.arange(-h, h + 1, dtype=float)
    coeffs = np.linalg.pinv(np.vander(k, order + 1, increasing=True))[deriv] * math.factorial(deriv) / dt ** deriv
    padded = np.concatenate([np.full(h, np.nan), x, np.full(h, np.nan)])
    return np.lib.stride_tricks.sliding_window_view(padded, window) @ coeffs
