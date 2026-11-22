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


@dataclass(frozen=True)
class DelayEstimate:
    lag: float             # s, positive: the second signal is late
    peak: float            # correlation at the peak, signed: negative means one signal has the opposite sign
    sharpness: float       # (|peak| - median |corr|) / (1 - median |corr|) over the searched lags, 0..1


def xcorr_delay(t_a, a, t_b, b, lag_min: float = -0.5, lag_max: float = 1.0, step: float = 0.001) -> DelayEstimate:
    """Lag L maximising |corr(a(t), b(t + L))| (spec 6.4 step 3), searched from lag_min to lag_max at `step`.

    Both signals are resampled onto a common `step` grid over their overlap. At each lag the Pearson
    correlation of the overlapping parts is computed exactly (FFT for the cross products, prefix sums for the
    per-lag means and variances), so slow signals with large offsets, such as height, are not biased towards
    zero lag. The absolute value is searched so that a telemetry axis with the opposite sign still gives its
    delay; the sign shows in `peak`. NaNs when a signal is constant."""
    t_a, a, t_b, b = (np.asarray(v, dtype=float) for v in (t_a, a, t_b, b))
    ka, kb = np.isfinite(t_a) & np.isfinite(a), np.isfinite(t_b) & np.isfinite(b)
    t_a, a, t_b, b = t_a[ka], a[ka], t_b[kb], b[kb]
    nan = DelayEstimate(math.nan, math.nan, 0.0)
    if t_a.size < 2 or t_b.size < 2:
        return nan
    lo, hi = max(t_a[0], t_b[0]), min(t_a[-1], t_b[-1])
    if hi - lo < 4 * (lag_max - lag_min):
        return nan
    grid = np.arange(lo, hi, step)
    x = np.interp(grid, t_a, a)
    y = np.interp(grid, t_b, b)
    sx, sy = float(np.std(x)), float(np.std(y))
    if sx < 1e-9 or sy < 1e-9:
        return nan
    x, y = (x - x.mean()) / sx, (y - y.mean()) / sy           # conditioning only; Pearson is scale-free
    n = grid.size
    nfft = 1 << int(2 * n - 1).bit_length()
    c = np.fft.irfft(np.conj(np.fft.rfft(x, nfft)) * np.fft.rfft(y, nfft), nfft)   # c[k] = sum_t x[t] y[t+k]
    lags = np.arange(int(round(lag_min / step)), int(round(lag_max / step)) + 1)
    px, py = np.concatenate([[0.0], np.cumsum(x)]), np.concatenate([[0.0], np.cumsum(y)])
    pxx, pyy = np.concatenate([[0.0], np.cumsum(x * x)]), np.concatenate([[0.0], np.cumsum(y * y)])
    # overlap at lag k: x[i0:i1] with y[i0 + k:i1 + k]
    i0, i1 = np.maximum(0, -lags), n - np.maximum(0, lags)
    m = (i1 - i0).astype(float)
    sxs, sys_ = px[i1] - px[i0], py[i1 + lags] - py[i0 + lags]
    sxx, syy = pxx[i1] - pxx[i0], pyy[i1 + lags] - pyy[i0 + lags]
    cov = c[lags % nfft] - sxs * sys_ / m
    vx, vy = sxx - sxs * sxs / m, syy - sys_ * sys_ / m
    ok = (vx > 1e-6 * m) & (vy > 1e-6 * m)        # an overlap where a signal is constant has no correlation
    if not np.any(ok):
        return nan
    vals = np.where(ok, np.clip(cov / np.sqrt(np.where(ok, vx * vy, 1.0)), -1.0, 1.0), 0.0)
    mag = np.abs(vals)
    i = int(np.argmax(mag))
    peak, med = float(vals[i]), float(np.median(mag))
    lag = lags[i] * step
    if 0 < i < mag.size - 1:                        # parabolic refinement between grid lags
        y0, y1, y2 = mag[i - 1], mag[i], mag[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            lag += 0.5 * (y0 - y2) / den * step
    sharp = float(np.clip((abs(peak) - med) / (1.0 - med), 0.0, 1.0)) if med < 1.0 else 0.0
    return DelayEstimate(float(lag), peak, sharp)


def combine_delays(estimates: list[DelayEstimate], min_sharpness: float = 0.1) -> DelayEstimate:
    """Sharpness-weighted median of the lags (spec 6.4 step 3): one biased signal (for example the SDK's
    0.1 m/s-quantised vertical speed) cannot pull the result. Estimates below min_sharpness are ignored; the
    result's sharpness and peak are those of the sharpest estimate."""
    good = [e for e in estimates if math.isfinite(e.lag) and e.sharpness >= min_sharpness]
    if not good:
        return DelayEstimate(math.nan, math.nan, max([e.sharpness for e in estimates], default=0.0))
    ordered = sorted(good, key=lambda e: e.lag)
    cum = np.cumsum([e.sharpness for e in ordered])
    lag = ordered[int(np.searchsorted(cum, 0.5 * cum[-1]))].lag
    best = max(good, key=lambda e: e.sharpness)
    return DelayEstimate(float(lag), best.peak, best.sharpness)


@dataclass(frozen=True)
class FopdtFit:
    delay: float           # s
    gain: float            # output units per unit input (steady state)
    rate: float            # 1/s, first-order rate k (time constant 1/k)
    r2: float              # fit quality of the increments
    rows: int              # regression rows used


def fit_fopdt(u, y, dt: float, mask, delays=None, min_rows: int = 50, min_input_std: float = 0.01) -> FopdtFit:
    """First order plus delay, y' = k (K u(t - delay) - y), fitted on a regular grid (spec 6.4 step 4).

    For each candidate delay (default 0 to 1.2 s in 10 ms steps), least squares on the discrete model
    y[n+1] - y[n] = (a - 1) y[n] + b u[n - d] over the rows where mask[n] and mask[n+1] hold; the delay with the
    smallest increment residual wins. K = b / (1 - a), k = -ln(a) / dt. NaNs when the input is not excited."""
    u, y = np.asarray(u, dtype=float), np.asarray(y, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    nan = FopdtFit(math.nan, math.nan, math.nan, math.nan, 0)
    if delays is None:
        delays = np.arange(0.0, 1.2 + 1e-9, 0.01)
    best = None
    for tau in delays:
        d = int(round(tau / dt))
        n = np.arange(d, y.size - 1)
        ok = mask[n] & mask[n + 1] & np.isfinite(y[n]) & np.isfinite(y[n + 1]) & np.isfinite(u[n - d])
        n = n[ok]
        if n.size < min_rows or float(np.std(u[n - d])) < min_input_std:
            continue
        A = np.column_stack([y[n], u[n - d]])
        inc = y[n + 1] - y[n]
        coef = np.linalg.lstsq(A, inc, rcond=None)[0]
        ss = float(np.sum((inc - A @ coef) ** 2))
        if best is None or ss < best[0]:
            tot = float(np.sum((inc - inc.mean()) ** 2))
            best = (ss, tau, coef, 1.0 - ss / tot if tot > 0 else math.nan, int(n.size))
    if best is None:
        return nan
    _, tau, (am1, b), r2, rows = best
    a = am1 + 1.0
    if not (0.0 < a < 1.0):
        return FopdtFit(float(tau), math.nan, math.nan, r2, rows)
    return FopdtFit(float(tau), float(b / (1.0 - a)), float(-math.log(a) / dt), r2, rows)


@dataclass(frozen=True)
class ClockReport:
    """clock_check statistics over its window (spec 6.3)."""
    frames: int
    span: float            # s, arrival time covered
    rate: float            # Hz
    expected_rate: float
    dropped_pct: float
    offset: float          # s, 5th percentile of arrival - stamp (NaN when stamps are unusable)
    jitter: float          # s, 95th minus 5th percentile of arrival - mapped time (drift removed)
    drift_ppm: float       # laptop against Vicon clock (NaN when stamps are unusable)
    stamps_usable: bool
    rate_ok: bool
    drops_ok: bool
    jitter_ok: bool
    age: float             # s since the last sample, at the time of the report
    fresh_ok: bool         # a sample arrived within ClockCheck.STALE_AFTER

    @property
    def ok(self) -> bool:
        """Pass/fail (spec 6.3), and the stream must still be alive. Unusable stamps are a warning, not a
        failure: the builder uses the fallback."""
        return self.rate_ok and self.drops_ok and self.jitter_ok and self.fresh_ok

    def as_dict(self) -> dict:
        return {"frames": self.frames, "span_s": round(self.span, 3), "rate_hz": round(self.rate, 3),
                "expected_rate_hz": self.expected_rate, "dropped_pct": round(self.dropped_pct, 3),
                "offset_ms": None if math.isnan(self.offset) else round(self.offset * 1e3, 3),
                "jitter_ms": round(self.jitter * 1e3, 3),
                "drift_ppm": None if math.isnan(self.drift_ppm) else round(self.drift_ppm, 2),
                "stamps_usable": self.stamps_usable, "age_s": round(self.age, 3),
                "checks": {"rate": self.rate_ok, "drops": self.drops_ok, "jitter": self.jitter_ok,
                           "fresh": self.fresh_ok}, "ok": self.ok}

    def line(self) -> str:
        mark = lambda ok: "ok" if ok else "FAIL"   # noqa: E731
        offset = "n/a" if math.isnan(self.offset) else f"{self.offset * 1e3:.1f} ms"
        drift = "n/a" if math.isnan(self.drift_ppm) else f"{self.drift_ppm:+.1f} ppm"
        stamps = "stamps usable" if self.stamps_usable else "STAMPS UNUSABLE (builder will use the fallback)"
        stale = "" if self.fresh_ok else f" | STALE: no sample for {self.age:.1f} s"
        return (f"rate {self.rate:.1f} Hz ({mark(self.rate_ok)}) | drops {self.dropped_pct:.2f} % "
                f"({mark(self.drops_ok)}) | offset {offset} | jitter {self.jitter * 1e3:.2f} ms "
                f"({mark(self.jitter_ok)}) | drift {drift} | {stamps}{stale}")


class ClockCheck:
    """Sliding-window Vicon timing statistics for clock_check (spec 6.3). Feed (arrival, stamp) pairs."""

    RATE_TOLERANCE = 0.05          # rate within 5 % of expected
    MAX_DROPPED_PCT = 1.0          # drops < 1 %
    MAX_JITTER = 0.005             # jitter < 5 ms
    STALE_AFTER = 1.0              # s without a sample: the stream counts as stopped

    def __init__(self, expected_rate: float, window: float = 60.0):
        if not (expected_rate > 0 and window > 0):
            raise ValueError("ClockCheck: expected_rate and window must be > 0")
        self.expected_rate, self.window = float(expected_rate), float(window)
        self._arrival: list[float] = []
        self._stamp: list[float] = []

    def _trim(self, now: float) -> None:
        cut = now - self.window
        i = 0
        while i < len(self._arrival) and self._arrival[i] < cut:
            i += 1
        if i:
            del self._arrival[:i]
            del self._stamp[:i]

    def add(self, arrival: float, stamp: float) -> None:
        self._arrival.append(float(arrival))
        self._stamp.append(float(stamp))
        self._trim(float(arrival))

    def report(self, now: float | None = None) -> ClockReport | None:
        """Statistics over the window ending at `now` (default: the last arrival), or None with fewer than 2
        samples in it. Pass the current time: a stream that stopped then fails `fresh_ok` after STALE_AFTER,
        and its samples leave the window instead of being reported forever."""
        if now is not None:
            self._trim(float(now))
        if len(self._arrival) < 2:
            return None
        arrival, stamp = np.asarray(self._arrival), np.asarray(self._stamp)
        age = 0.0 if now is None else max(0.0, float(now) - float(arrival[-1]))
        span = float(arrival[-1] - arrival[0])
        rate = (arrival.size - 1) / span if span > 0 else math.nan
        fit = align_vicon(stamp, arrival, self.expected_rate)
        resid = arrival - fit.times
        jitter = float(np.percentile(resid, 95) - np.percentile(resid, 5))
        usable = fit.mode == "source"
        offset = float(np.percentile(arrival - stamp, ENVELOPE_PERCENTILE)) if usable else math.nan
        return ClockReport(int(arrival.size), span, rate, self.expected_rate, fit.dropped_pct, offset, jitter,
                           fit.drift_ppm if usable else math.nan, usable,
                           bool(abs(rate - self.expected_rate) <= self.RATE_TOLERANCE * self.expected_rate),
                           bool(fit.dropped_pct < self.MAX_DROPPED_PCT), bool(jitter < self.MAX_JITTER),
                           age, bool(age <= self.STALE_AFTER))
