"""Time-alignment algorithms (spec 6.3 and 6.4), shared by clock_check and the dataset builder. Pure numpy.

Times are in seconds. `arrival` is when a message reached the laptop: the bag receive time offline, the node's
ROS clock online. `stamp` is a Vicon header stamp, on the Vicon computer's clock.

Vicon to laptop clock (spec 6.4 step 1, "source" mode): d = arrival - stamp is fitted on its lower envelope
(5th percentile over 2 s windows) with a robust Huber line, and

    t = stamp + a + b * (stamp - t_ref)

The remaining Vicon processing delay is constant, a few ms, and is reported, not corrected.

Fallback when stamps are unusable (spec 6.4 step 2, "fallback" mode): a frame index k is rebuilt from the
arrival times, and the lower envelope of arrival - T*k gives t = t_ref + c + T * k.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ENVELOPE_WINDOW = 2.0          # s
ENVELOPE_PERCENTILE = 5.0
GAP_FACTOR = 1.5               # an interval longer than GAP_FACTOR * period means dropped frames


def stamps_usable(stamps) -> bool:
    """Spec 6.3: stamps are usable when every one is finite, non-zero and strictly increasing."""
    s = np.asarray(stamps, dtype=float)
    return bool(s.size >= 2 and np.all(np.isfinite(s)) and np.all(s > 0.0) and np.all(np.diff(s) > 0.0))


def lower_envelope(x, y, window: float = ENVELOPE_WINDOW, percentile: float = ENVELOPE_PERCENTILE,
                   min_count: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Per window of `window` in x (sorted ascending): (median x, `percentile` of y). Windows with fewer than
    `min_count` samples are skipped."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return np.empty(0), np.empty(0)
    bins = np.floor((x - x[0]) / window).astype(np.int64)
    xs, ys = [], []
    for b in np.unique(bins):
        sel = bins == b
        if np.count_nonzero(sel) >= min_count:
            xs.append(float(np.median(x[sel])))
            ys.append(float(np.percentile(y[sel], percentile)))
    return np.asarray(xs), np.asarray(ys)


def huber_line(x, y, delta: float | None = None, iterations: int = 50) -> tuple[float, float]:
    """Robust straight-line fit y = a + b*x (iteratively reweighted least squares, Huber weights).

    `delta` defaults to 1.345 times the MAD scale of the residuals. With a single point the slope is 0."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        raise ValueError("huber_line: no points")
    if x.size == 1:
        return float(y[0]), 0.0
    A = np.column_stack([np.ones_like(x), x])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(iterations):
        r = y - A @ coef
        scale = delta if delta is not None else 1.345 * max(1.4826 * float(np.median(np.abs(r - np.median(r)))),
                                                            1e-9)
        w = np.where(np.abs(r) <= scale, 1.0, scale / np.maximum(np.abs(r), 1e-300))
        sw = np.sqrt(w)
        new = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        done = np.allclose(new, coef, rtol=0.0, atol=1e-12)
        coef = new
        if done:
            break
    return float(coef[0]), float(coef[1])


@dataclass(frozen=True, eq=False)
class ClockFit:
    """Result of align_vicon. `times` are the Vicon samples on the laptop clock."""
    mode: str              # "source" or "fallback"
    t_ref: float           # source: first stamp; fallback: first arrival
    a: float               # s, arrival - stamp at t_ref (offset plus delay floor); NaN in fallback mode
    b: float               # source: laptop seconds per Vicon second, minus 1; fallback: T / nominal period - 1
    period: float          # s, frame period (median stamp interval, or the fitted T)
    jitter_p95: float      # s, 95th percentile of arrival - mapped time
    frames: int            # samples received
    dropped: int           # frames missing according to the frame clock
    merged: int            # fallback: samples left on the same frame as the one before (0 in source mode)
    times: np.ndarray      # mapped times, one per sample

    @property
    def drift_ppm(self) -> float:
        return self.b * 1e6

    @property
    def dropped_pct(self) -> float:
        total = self.frames + self.dropped
        return 100.0 * self.dropped / total if total else 0.0


def _dropped_from_intervals(dt: np.ndarray, period: float) -> int:
    gaps = dt[dt > GAP_FACTOR * period]
    return int(np.sum(np.maximum(np.rint(gaps / period) - 1, 0)))


def align_vicon(stamps, arrivals, expected_rate: float) -> ClockFit:
    """Map Vicon samples onto the laptop clock (spec 6.4 steps 1-2). Samples must be in arrival order.

    Uses the source stamps when stamps_usable(stamps), otherwise the frame-index fallback."""
    stamps = np.asarray(stamps, dtype=float)
    arrivals = np.asarray(arrivals, dtype=float)
    if stamps.shape != arrivals.shape or arrivals.size < 2:
        raise ValueError("align_vicon: need at least 2 samples with one stamp per arrival")
    if not (math.isfinite(expected_rate) and expected_rate > 0):
        raise ValueError("align_vicon: expected_rate must be a finite number > 0")
    if not np.all(np.isfinite(arrivals)):
        raise ValueError("align_vicon: arrivals must be finite")
    if stamps_usable(stamps):
        return _align_source(stamps, arrivals)
    return _align_fallback(arrivals, 1.0 / expected_rate)


def _align_source(stamps: np.ndarray, arrivals: np.ndarray) -> ClockFit:
    t_ref = float(stamps[0])
    x = stamps - t_ref
    d = arrivals - stamps
    ex, ey = lower_envelope(x, d)
    if ex.size == 0:
        ex, ey = np.array([float(np.median(x))]), np.array([float(np.percentile(d, ENVELOPE_PERCENTILE))])
    a, b = huber_line(ex, ey)
    times = stamps + a + b * x
    period = float(np.median(np.diff(stamps)))
    return ClockFit("source", t_ref, a, b, period, float(np.percentile(arrivals - times, 95)), int(stamps.size),
                    _dropped_from_intervals(np.diff(stamps), period), 0, times)


def _frame_index(rel: np.ndarray, c: float, period: float, prev_k: int | None = None) -> np.ndarray:
    """Frame index against the frame clock c + period * k. A sample up to 0.75 period above the envelope (or
    0.25 below) stays in its frame. The index never decreases, and stays above `prev_k` (the last frame of the
    previous window) where it can.

    Samples that land on one frame (a stall then a catch-up burst, or delays over 0.75 period) are spread back
    over the free frames just below it, in order: never forward, never onto prev_k or below. Samples that still
    share a frame are counted as merged by the caller."""
    raw = np.maximum.accumulate(np.floor((rel - c) / period + 0.25).astype(np.int64))
    if prev_k is not None:
        raw = np.maximum(raw, prev_k)
    k = raw.copy()
    prev = prev_k
    i, n = 0, raw.size
    while i < n:
        j = i
        while j + 1 < n and raw[j + 1] == raw[i]:
            j += 1
        v, m = int(raw[i]), j - i + 1
        start = v - (m - 1) if prev is None else max(v - (m - 1), prev + 1)
        k[i:j + 1] = np.minimum(start + np.arange(m), v)
        prev = int(k[j])
        i = j + 1
    return k


def _align_fallback(arrivals: np.ndarray, nominal: float) -> ClockFit:
    """Frame-clock fit, window by window: each 2 s window is indexed against the clock fitted on the windows
    before it, so a slow drift never makes the index slip, and late arrivals never count as dropped frames."""
    t_ref = float(arrivals[0])
    rel = arrivals - t_ref
    windows = np.floor(rel / ENVELOPE_WINDOW).astype(np.int64)
    k = np.zeros(rel.size, dtype=np.int64)
    ex: list[float] = []
    ey: list[float] = []
    c, period, last = None, nominal, None
    for w in np.unique(windows):
        sel = np.flatnonzero(windows == w)
        if c is None:                                       # first window: anchor on the nominal period
            k0 = np.rint(rel[sel] / nominal)
            c = float(np.percentile(rel[sel] - nominal * k0, ENVELOPE_PERCENTILE))
        kw = _frame_index(rel[sel], c, period, last)
        k[sel] = kw
        last = int(kw[-1])
        ex.append(float(np.median(kw)))
        ey.append(float(np.percentile(rel[sel] - nominal * kw, ENVELOPE_PERCENTILE)))
        c, slope = huber_line(ex, ey)
        period = nominal + slope
    k = _frame_index(rel, c, period)                        # final pass against the clock fitted on everything
    times = t_ref + c + period * k
    span = int(k[-1] - k[0] + 1)
    return ClockFit("fallback", t_ref, math.nan, period / nominal - 1.0, float(period),
                    float(np.percentile(arrivals - times, 95)), int(arrivals.size),
                    max(span - int(np.unique(k).size), 0), int(np.count_nonzero(np.diff(k) == 0)), times)
