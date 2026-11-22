"""Vicon and telemetry processing (spec 9.2 steps 2-5 and 7), on synthetic data and on the fake fixture."""
import math
from pathlib import Path

import numpy as np
import pytest

from tello_dataset.bag import read_flight
from tello_dataset.telemetry import telemetry_columns, telemetry_delay
from tello_dataset.vicon import (ViconSettings, estimate_heading_offset, euler_to_quat, quat_to_euler, validate,
                                 vicon_track)

FLIGHT = Path(__file__).parent / "data" / "fixture" / "raw" / "fixture" / "fixture_01_ident_short"


def airborne_span(raw):
    """Takeoff to landing from /tello/status (states 2-4 are TAKING_OFF, FLYING, LANDING)."""
    st, stamps = raw.status.cols["state"], raw.status.stamp
    up = np.flatnonzero(np.isin(st, (2, 3, 4)))
    down = np.flatnonzero((np.arange(st.size) > up[0]) & ~np.isin(st, (2, 3, 4)))
    return float(stamps[up[0]]), float(stamps[down[0]])


@pytest.fixture(scope="module")
def fixture_track():
    raw = read_flight(FLIGHT)
    t0, t1 = airborne_span(raw)
    grid = t0 + np.arange(int((t1 - t0) * 100) + 1) / 100
    return raw, grid, vicon_track(raw.vicon, grid, 100.0)


def test_euler_quaternion_round_trip():
    roll, pitch, yaw = np.array([0.1, -0.2]), np.array([0.05, 0.3]), np.array([2.5, -3.0])
    qw, qx, qy, qz = euler_to_quat(roll, pitch, yaw)
    r, p, y = quat_to_euler(qx, qy, qz, qw)
    assert np.allclose(r, roll) and np.allclose(p, pitch) and np.allclose(y, yaw)


def test_validate_rejects_glitches_in_both_directions():
    t = 1.0 + np.arange(200) * 0.01
    xyz = np.column_stack([0.2 * (t - 1.0), np.zeros(200), np.ones(200)])
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (200, 1))
    xyz[100] += [1.0, 0.0, 0.0]                      # glitch in the middle
    xyz[0] += [0.0, 1.0, 0.0]                        # bad first sample: the forward pass anchors on it
    ok = validate(t, xyz, quat, ViconSettings())
    assert not ok[100] and not ok[0]
    assert ok[20:100].all() and ok[101:].all()       # a few samples after a bad anchor may be lost: fails closed


def test_vicon_track_on_the_fixture(fixture_track):
    raw, grid, vt = fixture_track
    assert vt.fit.mode == "source" and vt.rejected == 0 and vt.received == len(raw.vicon)
    c = vt.cols
    assert c["mocap_valid"].mean() > 0.95
    assert np.isfinite(c["pos_z"][c["mocap_valid"]]).all()
    t = grid - grid[0]
    climbing = (t > 0.5) & (t < 1.5)                 # fake takeoff: 0.4 m/s climb
    assert float(np.nanmean(c["vel_z"][climbing])) == pytest.approx(0.4, abs=0.05)
    assert float(np.nanmax(np.abs(c["yaw_rate"]))) > 0.2   # the sync and yaw doublets


def test_heading_offset_estimator_resolves_the_pi_ambiguity():
    rate, theta = 100.0, 0.4
    t = np.arange(0.0, 12.0, 1.0 / rate)
    u = np.where((t > 2) & (t < 4), 0.3, 0.0) - np.where((t > 4) & (t < 6), 0.3, 0.0)
    speed = np.concatenate([np.zeros(60), 1.0 * u[:-60]])          # forward velocity follows u, 0.6 s late
    yaw = np.full(t.size, 0.7)
    vx, vy = speed * np.cos(yaw + theta), speed * np.sin(yaw + theta)
    est, spread, n = estimate_heading_offset(vx, vy, yaw, np.ones(t.size, dtype=bool), u, rate, min_speed=0.1)
    assert est == pytest.approx(theta, abs=1e-6) and spread == pytest.approx(0.0, abs=1e-6) and n > 100
    est_flipped, _, _ = estimate_heading_offset(-vx, -vy, yaw, np.ones(t.size, dtype=bool), u, rate, 0.1)
    assert est_flipped == pytest.approx(theta - math.pi, abs=1e-6)  # rigid body mounted backwards
    none = estimate_heading_offset(vx, vy, yaw, np.zeros(t.size, dtype=bool), u, rate)   # no forward samples
    assert none[0] == 0.0 and math.isnan(none[1]) and none[2] == 0


def test_telemetry_delay_and_columns_on_the_fixture(fixture_track):
    raw, grid, vt = fixture_track
    window = vt.cols["mocap_valid"] & np.isfinite(vt.cols["yaw_rate"]) & np.isfinite(vt.cols["vel_z"])
    delay, per = telemetry_delay(raw.telemetry, grid, vt.cols, window)
    assert set(per) == {"yaw_rate", "vel_z", "height"}
    assert delay.lag == pytest.approx(0.04, abs=0.03) and delay.sharpness >= 0.5
    cols = telemetry_columns(raw.telemetry, grid, delay.lag)
    assert cols["tel_valid"].mean() > 0.95 and np.isfinite(cols["tel_battery"]).all()
    assert np.nanmax(cols["tel_height"]) == pytest.approx(np.nanmax(vt.cols["pos_z"]), abs=0.03)
