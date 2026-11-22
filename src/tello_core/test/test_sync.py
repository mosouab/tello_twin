import math

import numpy as np
import pytest

from tello_core.sync import align_vicon, huber_line, lower_envelope, stamps_usable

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
