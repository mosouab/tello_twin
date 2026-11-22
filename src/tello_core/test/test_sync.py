import math

import numpy as np
import pytest

from tello_core.sync import (ClockCheck, DelayEstimate, align_vicon, combine_delays, fit_fopdt, huber_line,
                             lower_envelope, stamps_usable, xcorr_delay)

T0 = 1_795_000_000.0          # laptop epoch-like times, as in the bags


def vicon_stream(seconds=60.0, rate=100.0, offset=0.35, drift_ppm=20.0, floor=0.002, seed=0, drop_prob=0.01,
                 spikes=True):
    """Laptop times t of the Vicon frames, their stamps (offset + drift), and arrivals (t + delay)."""
    rng = np.random.default_rng(seed)
    t = T0 + np.arange(0.0, seconds, 1.0 / rate)
    keep = np.ones(t.size, dtype=bool)
    i = 0
    while i < t.size:                                   # drop bursts of 1-5 frames
        if rng.random() < drop_prob:
            n = int(rng.integers(1, 6))
            keep[i:i + n] = False
            i += n
        i += 1
    t = t[keep]
    stamps = t + offset + drift_ppm * 1e-6 * (t - t[0])
    delay = floor + rng.exponential(0.0007, t.size)
    if spikes:
        delay[rng.random(t.size) < 0.02] += rng.uniform(0.002, 0.006)
    return t, stamps, t + delay, int(np.count_nonzero(~keep))


def test_stamps_usable():
    assert stamps_usable([1.0, 2.0, 3.0])
    assert not stamps_usable([0.0, 0.0, 0.0])                  # stamp_mode none
    assert not stamps_usable([1.0, 2.0, 2.0])                  # not strictly increasing
    assert not stamps_usable([1.0, math.nan, 3.0])
    assert not stamps_usable([1.0])


def test_lower_envelope_takes_the_low_percentile_per_window():
    x = np.arange(0.0, 4.0, 0.01)
    y = np.where(np.arange(x.size) % 10 == 0, 0.0, 1.0)        # 10 % of the points at 0
    ex, ey = lower_envelope(x, y, window=2.0, percentile=5.0)
    assert ex.size == 2 and np.allclose(ey, 0.0)
    assert ex[0] == pytest.approx(1.0, abs=0.02)


def test_huber_line_ignores_outliers():
    x = np.linspace(0, 10, 50)
    y = 2.0 + 0.5 * x
    y[::10] += 50.0
    a, b = huber_line(x, y)
    assert a == pytest.approx(2.0, abs=1e-6) and b == pytest.approx(0.5, abs=1e-6)
    assert huber_line([1.0], [3.0]) == (3.0, 0.0)


def test_align_source_recovers_offset_and_drift():
    t, stamps, arrivals, n_drop = vicon_stream()
    fit = align_vicon(stamps, arrivals, expected_rate=100.0)
    assert fit.mode == "source"
    err = fit.times - t                                           # = the delay floor left uncorrected
    assert abs(float(np.median(err)) - 0.002) < 0.001             # spec 11.1: offset error < 1 ms
    b_true = 1.0 / (1.0 + 20e-6) - 1.0
    assert abs(fit.b - b_true) * 1e6 < 5.0                        # spec 11.1: drift error < 5 ppm
    assert fit.drift_ppm == pytest.approx(-20.0, abs=5.0)
    assert fit.dropped == n_drop
    assert fit.jitter_p95 < 0.005


def test_align_fallback_rebuilds_the_frame_clock():
    t, _, arrivals, n_drop = vicon_stream(seed=3)
    fit = align_vicon(np.zeros_like(arrivals), arrivals, expected_rate=100.0)
    assert fit.mode == "fallback" and math.isnan(fit.a)
    err = fit.times - t
    assert abs(float(np.median(err)) - 0.002) < 0.001
    assert float(np.max(np.abs(err - np.median(err)))) < 0.002   # no frame-index slips
    assert fit.period == pytest.approx(0.01, rel=1e-5)
    assert fit.dropped == n_drop


def test_align_fallback_survives_a_long_flight_with_drift():
    t, _, arrivals, n_drop = vicon_stream(seconds=420.0, drift_ppm=50.0, seed=5)   # 7 min, laptop drift
    fit = align_vicon(np.zeros_like(arrivals), arrivals, expected_rate=100.0 * (1 + 50e-6))
    err = fit.times - t
    assert float(np.max(np.abs(err - np.median(err)))) < 0.002
    assert fit.dropped == n_drop


def test_align_vicon_rejects_bad_input():
    with pytest.raises(ValueError):
        align_vicon([1.0], [1.0], 100.0)
    with pytest.raises(ValueError):
        align_vicon([1.0, 2.0], [1.0, 2.0], 0.0)


def test_align_fallback_spreads_a_stall_burst():
    t, _, arrivals, _ = vicon_stream(drop_prob=0.0, spikes=False, seed=1)
    for s in range(300, t.size - 20, 500):                       # every 5 s, 5 frames arrive at once
        arrivals[s:s + 5] = arrivals[s + 4] + 1e-5 * np.arange(5)
    fit = align_vicon(np.zeros_like(arrivals), arrivals, expected_rate=100.0)
    err = fit.times - t
    assert fit.dropped == 0 and fit.merged == 0
    assert float(np.max(np.abs(err - np.median(err)))) < 0.001


def test_align_fallback_counts_what_it_cannot_separate():
    t, _, arrivals, n_drop = vicon_stream(rate=200.0, seed=3)    # delay spikes up to 6 ms > the 5 ms period
    fit = align_vicon(np.zeros_like(arrivals), arrivals, expected_rate=200.0)
    err = fit.times - t
    distinct = np.concatenate([[True], np.diff(fit.times) > 0])
    assert 0 < fit.merged < 0.002 * arrivals.size
    assert abs(fit.dropped - n_drop) <= fit.merged
    assert float(np.median(np.abs(err[distinct] - np.median(err)))) < 0.0005


def test_align_vicon_rejects_non_finite_input():
    with pytest.raises(ValueError):
        align_vicon([1.0, 2.0], [1.0, math.nan], 100.0)
    with pytest.raises(ValueError):
        align_vicon([1.0, 2.0], [1.0, 2.0], math.inf)


def smooth_signal(t, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.2, 1.5, 6)
    ph = rng.uniform(0, 2 * np.pi, 6)
    return sum(np.sin(2 * np.pi * fi * t + p) for fi, p in zip(f, ph))


def test_xcorr_recovers_a_10hz_telemetry_delay():
    t_v = np.arange(0.0, 40.0, 0.01)                              # Vicon-like, 100 Hz
    a = smooth_signal(t_v)
    t_tel = np.arange(0.0, 40.0, 0.1)                             # telemetry, 10 Hz, stamped 40 ms late
    b = np.round(smooth_signal(t_tel) * 10) / 10                  # quantised like the SDK
    est = xcorr_delay(t_v, a, t_tel + 0.04, b)
    assert est.lag == pytest.approx(0.04, abs=0.010)              # spec 11.1: within 10 ms at 10 Hz
    assert est.sharpness >= 0.5


def test_xcorr_constant_signal_gives_nan():
    t = np.arange(0.0, 20.0, 0.01)
    est = xcorr_delay(t, np.ones_like(t), t, np.sin(t))
    assert math.isnan(est.lag) and est.sharpness == 0.0


def test_combine_delays_takes_the_sharpness_weighted_median():
    out = combine_delays([DelayEstimate(0.041, 0.99, 0.99), DelayEstimate(0.058, 0.95, 0.95),
                          DelayEstimate(0.044, 0.93, 0.93), DelayEstimate(math.nan, math.nan, 0.0)])
    assert out.lag == pytest.approx(0.044)                 # the quantised outlier (58 ms) does not pull it
    assert out.sharpness == 0.99 and out.peak == 0.99
    assert combine_delays([DelayEstimate(0.04, 0.9, 0.9), DelayEstimate(0.10, 0.3, 0.3)]).lag == 0.04
    assert math.isnan(combine_delays([DelayEstimate(0.1, 0.1, 0.05)]).lag)


def simulate_fopdt(u, dt, K, k, delay, noise=0.0, seed=0):
    d = int(round(delay / dt))
    y = np.zeros(u.size)
    a = math.exp(-k * dt)
    for n in range(u.size - 1):
        un = u[n - d] if n >= d else 0.0
        y[n + 1] = a * y[n] + (1 - a) * K * un
    return y + np.random.default_rng(seed).normal(0, noise, u.size)


def test_fit_fopdt_recovers_delay_gain_and_rate():
    dt = 0.01
    t = np.arange(0.0, 12.0, dt)
    u = np.where((t > 2) & (t < 3), 0.3, 0.0) - np.where((t > 3) & (t < 4), 0.3, 0.0)   # doublet
    y = simulate_fopdt(u, dt, K=1.065, k=2.5, delay=0.6, noise=0.002)
    fit = fit_fopdt(u, y, dt, np.ones(t.size, dtype=bool))
    assert fit.delay == pytest.approx(0.6, abs=0.02)
    assert fit.gain == pytest.approx(1.065, rel=0.05)
    assert fit.rate == pytest.approx(2.5, rel=0.15)


def test_fit_fopdt_without_excitation_is_nan():
    fit = fit_fopdt(np.zeros(500), np.zeros(500), 0.01, np.ones(500, dtype=bool))
    assert math.isnan(fit.delay) and fit.rows == 0


def test_xcorr_finds_the_delay_of_an_inverted_signal():
    t = np.arange(0.0, 40.0, 0.01)
    a = smooth_signal(t)
    est = xcorr_delay(t, a, t + 0.1, -a)
    assert est.lag == pytest.approx(0.1, abs=0.002) and est.peak < -0.9


def test_clock_check_passes_a_good_stream():
    t, stamps, arrivals, _ = vicon_stream(seconds=70.0, drop_prob=0.001, spikes=False)
    cc = ClockCheck(expected_rate=100.0, window=60.0)
    for a, s in zip(arrivals, stamps):
        cc.add(a, s)
    r = cc.report()
    assert r.span <= 60.0 and r.frames < 6100
    assert r.rate == pytest.approx(100.0, rel=0.01)
    assert r.offset == pytest.approx(-0.35, abs=0.003)
    assert r.drift_ppm == pytest.approx(-20.0, abs=5.0)
    assert r.stamps_usable and r.ok
    assert "stamps usable" in r.line() and r.as_dict()["ok"] is True


def test_clock_check_flags_drops_jitter_and_unusable_stamps():
    t, stamps, arrivals, _ = vicon_stream(seconds=30.0, drop_prob=0.05)
    rng = np.random.default_rng(1)
    arrivals = arrivals + rng.uniform(0.0, 0.012, arrivals.size)      # 12 ms of jitter
    cc = ClockCheck(expected_rate=100.0)
    for a in arrivals:
        cc.add(a, 0.0)                                                # stamp_mode none
    r = cc.report()
    assert not r.stamps_usable and math.isnan(r.offset) and math.isnan(r.drift_ppm)
    assert not r.drops_ok and not r.jitter_ok and not r.ok
    assert "STAMPS UNUSABLE" in r.line()
    assert ClockCheck(100.0).report() is None


def test_xcorr_slow_signal_with_offset_is_not_biased():
    t_v = np.arange(0.0, 20.0, 0.01)                              # height-like: takeoff ramp, plateau, landing
    z = np.clip(t_v * 0.4, 0.0, 1.0) - np.clip((t_v - 16.0) * 0.3, 0.0, 1.0)
    t_tel = np.arange(0.0, 20.0, 0.1)
    h = np.round((np.clip(t_tel * 0.4, 0.0, 1.0) - np.clip((t_tel - 16.0) * 0.3, 0.0, 1.0)) * 100) / 100
    est = xcorr_delay(t_v, z, t_tel + 0.04, h)
    assert est.lag == pytest.approx(0.04, abs=0.010)


def test_xcorr_ignores_lags_where_one_signal_is_constant():
    rng = np.random.default_rng(0)
    t_v = np.arange(0.0, 60.0, 0.01)
    t_tel = np.arange(0.0, 60.0, 0.1)
    b = np.zeros(t_tel.size)
    b[3] = 1.0                                   # telemetry yaw rate flat but for one blip at 0.3 s
    est = xcorr_delay(t_v, rng.normal(0, 0.05, t_v.size), t_tel, b)
    assert math.isnan(est.lag) or (abs(est.peak) <= 1.0 and est.sharpness < 0.1)
    assert math.isnan(combine_delays([est]).lag)


def test_clock_check_flags_a_stopped_stream():
    t, stamps, arrivals, _ = vicon_stream(seconds=20.0, drop_prob=0.0, spikes=False)
    cc = ClockCheck(expected_rate=100.0)
    for a, s in zip(arrivals, stamps):
        cc.add(a, s)
    live = cc.report(now=arrivals[-1] + 0.01)
    assert live.ok and live.fresh_ok and live.age == pytest.approx(0.01)
    dead = cc.report(now=arrivals[-1] + 5.0)
    assert not dead.fresh_ok and not dead.ok and "STALE" in dead.line()
    assert dead.as_dict()["checks"]["fresh"] is False and dead.as_dict()["age_s"] == pytest.approx(5.0, abs=0.01)
    assert cc.report(now=arrivals[-1] + 70.0) is None             # everything left the 60 s window
