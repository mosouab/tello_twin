"""Telemetry for the builder (spec 6.4 step 3 and 9.2 step 7): delay estimate, shift, then onto the grid.

The delay is found by cross-correlating, over the flight window, three Vicon/telemetry pairs:
yaw rate (Vicon yaw rate against the derivative of the telemetry yaw), vertical speed, and height (Vicon z
against the SDK `h`). The peaks are combined, weighted by their sharpness. Telemetry is then shifted earlier by
the estimate, interpolated (continuous signals) or held (battery and temperatures).
"""
from __future__ import annotations

import math

import numpy as np

from tello_core.sync import DelayEstimate, combine_delays, xcorr_delay

from .bag import Series
from .resample import hold, unwrap_finite

CONTINUOUS = ("roll", "pitch", "yaw", "vel_x", "vel_y", "vel_z", "acc_x", "acc_y", "acc_z", "height", "tof",
              "baro")
HELD = ("battery", "temp_low", "temp_high")
MAX_GAP = 0.3                 # s, longest telemetry gap bridged by interpolation (3 periods at 10 Hz)
MAX_HOLD = 1.0                # s, longest hold of battery and temperatures


def telemetry_delay(tel: Series, grid, vic: dict, window) -> tuple[DelayEstimate, dict[str, DelayEstimate]]:
    """Delay of the telemetry stamps against the Vicon-derived signals on `grid`, using only grid rows in
    `window` (bool) and the telemetry samples inside that time span."""
    if len(tel) < 10 or not np.any(window):
        return DelayEstimate(math.nan, math.nan, 0.0), {}
    grid = np.asarray(grid, dtype=float)
    lo, hi = grid[window][0], grid[window][-1]
    sel = (tel.stamp >= lo) & (tel.stamp <= hi)
    t_tel = tel.stamp[sel]
    tel_yaw = unwrap_finite(tel.cols["yaw"][sel])
    tel_rate = np.gradient(tel_yaw, t_tel) if t_tel.size >= 3 else np.full(t_tel.size, np.nan)
    pairs = {"yaw_rate": (vic["yaw_rate"], tel_rate), "vel_z": (vic["vel_z"], tel.cols["vel_z"][sel]),
             "height": (vic["pos_z"], tel.cols["height"][sel])}
    per = {}
    for name, (v, t_sig) in pairs.items():
        per[name] = xcorr_delay(grid[window], v[window], t_tel, t_sig)
    return combine_delays(list(per.values())), per


def telemetry_columns(tel: Series, grid, delay: float) -> dict[str, np.ndarray]:
    """tel_* columns and tel_valid on `grid`, with the telemetry shifted earlier by `delay` (0 if NaN)."""
    grid = np.asarray(grid, dtype=float)
    shift = delay if math.isfinite(delay) else 0.0
    ts = tel.stamp - shift
    cols: dict[str, np.ndarray] = {}
    valid = np.zeros(grid.size, dtype=bool)
    if ts.size >= 2:
        idx = np.searchsorted(ts, grid)
        i0, i1 = np.clip(idx - 1, 0, ts.size - 1), np.clip(idx, 0, ts.size - 1)
        valid = (idx > 0) & (idx < ts.size) & (ts[i1] - ts[i0] <= MAX_GAP)
    for name in CONTINUOUS:
        v = tel.cols[name].astype(float)
        if name == "yaw":
            v = unwrap_finite(v)
        out = np.interp(grid, ts, v) if ts.size >= 2 else np.full(grid.size, np.nan)
        cols[f"tel_{name}"] = np.where(valid, out, np.nan)
    for name in HELD:
        cols[f"tel_{name}"], _ = hold(ts, tel.cols[name].astype(float), grid, MAX_HOLD)
    cols["tel_valid"] = valid
    return cols
