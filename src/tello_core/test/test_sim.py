"""Tests for tello_core.sim (pure ROS-free Gazebo simulation controller, spec section 10)."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from tello_core.sdk import G
from tello_core.sim import SimCommand, SimController, SimParams, SimTruth
from tello_core.sticks import Sticks, to_rc


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """(qx, qy, qz, qw) from ZYX Euler angles (roll, pitch, yaw)."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return (qx, qy, qz, qw)


def _truth(t: float, z: float = 0.0, p=None, q=(0.0, 0.0, 0.0, 1.0),
           v_body=(0.0, 0.0, 0.0), yaw_rate: float = 0.0) -> SimTruth:
    pos = (0.0, 0.0, z) if p is None else p
    return SimTruth(t=t, p=pos, q=q, v_body=v_body, yaw_rate=yaw_rate)


def _flying_ctrl(params: SimParams = SimParams(), t: float = 1.0) -> tuple[SimController, float]:
    c = SimController(params)
    c.on_truth(_truth(t, z=0.0))
    c.takeoff(t)
    t += 0.1
    events, _ = c.on_truth(_truth(t, z=params.takeoff_height))
    assert events == ["takeoff_done"]
    assert c.mode == "flying"
    return c, t


def test_sim_module_has_no_ros_imports():
    src = Path(__file__).parents[1] / "tello_core" / "sim.py"
    tree = ast.parse(src.read_text())
    forbidden = ("rclpy", "ros", "geometry_msgs", "nav_msgs", "std_msgs", "tello_interfaces")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden), node.module


def test_sim_params_defaults_and_validation():
    p = SimParams()
    assert p.stick_scale == (1.0, 1.0, 1.0, 1.5)
    assert p.cmd_delay == 0.6
    assert p.takeoff_height == 0.8
    assert p.climb_rate == 0.4
    assert p.descent_rate == 0.3
    assert p.land_height == 0.1
    assert p.telemetry_rate == 10.0
    assert p.telemetry_delay == 0.04
    assert p.telemetry_jitter == 0.01
    assert p.battery_start == 100.0
    assert p.battery_drain == pytest.approx(80.0 / 420.0)
    assert p.seed == 0

    with pytest.raises(Exception):
        p.cmd_delay = 0.1  # type: ignore[misc]

    bad_cases = [
        {"stick_scale": (1.0, 1.0, 1.0)},
        {"stick_scale": (1.0, 0.0, 1.0, 1.5)},
        {"stick_scale": (1.0, -1.0, 1.0, 1.5)},
        {"stick_scale": (1.0, math.nan, 1.0, 1.5)},
        {"stick_scale": (1.0, math.inf, 1.0, 1.5)},
        {"cmd_delay": -0.1},
        {"cmd_delay": math.nan},
        {"takeoff_height": 0.0},
        {"takeoff_height": -0.5},
        {"climb_rate": 0.0},
        {"descent_rate": -0.1},
        {"land_height": -0.01},
        {"land_height": 0.8, "takeoff_height": 0.8},
        {"telemetry_rate": 0.0},
        {"telemetry_delay": -0.01},
        {"telemetry_jitter": -0.01},
        {"battery_start": -1.0},
        {"battery_start": 101.0},
        {"battery_start": math.nan},
        {"battery_drain": -0.1},
        {"seed": -1},
        {"seed": True},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError, match="SimParams"):
            SimParams(**kwargs)


def test_initial_state_landed_and_disabled():
    c = SimController()
    assert c.mode == "landed"
    assert c.battery == 100.0
    assert c.motor_time == 0.0
    assert c.command(1.0) == SimCommand(False, 0.0, 0.0, 0.0, 0.0)


def test_takeoff_climbs_reaches_height_and_clears_old_commands():
    p = SimParams(takeoff_height=0.8, climb_rate=0.4, cmd_delay=0.2)
    c = SimController(p)
    # Queued command while landed must be discarded on takeoff.
    c.set_rc(0.5, to_rc(Sticks(x=0.8)))
    c.takeoff(1.0)
    assert c.mode == "taking_off"
    assert c.command(1.0) == SimCommand(True, 0.0, 0.0, 0.4, 0.0)

    events, _ = c.on_truth(_truth(1.5, z=0.5))
    assert events == []
    assert c.mode == "taking_off"

    events, _ = c.on_truth(_truth(2.0, z=0.8))
    assert events == ["takeoff_done"]
    assert c.mode == "flying"
    # Old pre-takeoff command was cleared -> hovering at zero.
    assert c.command(2.0) == SimCommand(True, 0.0, 0.0, 0.0, 0.0)

    # Calling takeoff again while flying is a no-op.
    c.set_rc(2.0, to_rc(Sticks(x=0.5)))
    c.takeoff(2.1)
    assert c.mode == "flying"
    assert c.command(2.25) == SimCommand(True, 0.5, 0.0, 0.0, 0.0)


def test_rc_fifo_delay_and_scaling_and_signs():
    p = SimParams(stick_scale=(1.2, 0.8, 0.5, 1.5), cmd_delay=0.6)
    c, t = _flying_ctrl(p, t=1.0)
    # RC: a=+20 (right => y=-0.2), b=+50 (fwd => x=+0.5), c=+40 (up => z=+0.4), d=-30 (CCW => yaw=+0.3)
    c.set_rc(t, (20, 50, 40, -30))
    c.set_rc(t + 0.2, (0, 0, 0, 0))

    assert c.command(t + 0.59) == SimCommand(True, 0.0, 0.0, 0.0, 0.0)
    cmd = c.command(t + 0.60)
    assert cmd.enable is True
    assert cmd.vx == pytest.approx(1.2 * 0.5)
    assert cmd.vy == pytest.approx(0.8 * -0.2)
    assert cmd.vz == pytest.approx(0.5 * 0.4)
    assert cmd.yaw_rate == pytest.approx(1.5 * 0.3)

    # Still active before second command's due time.
    assert c.command(t + 0.79) == cmd
    # Second command takes over at t + 0.80.
    assert c.command(t + 0.80) == SimCommand(True, 0.0, 0.0, 0.0, 0.0)


def test_zero_cmd_delay_applies_immediately():
    c, t = _flying_ctrl(SimParams(cmd_delay=0.0), t=1.0)
    c.set_rc(t, to_rc(Sticks(x=0.5)))
    assert c.command(t) == SimCommand(True, 0.5, 0.0, 0.0, 0.0)


def test_land_from_flying_and_taking_off():
    p = SimParams(descent_rate=0.3, land_height=0.1)
    c, t = _flying_ctrl(p, t=1.0)
    c.land(t)
    assert c.mode == "landing"
    assert c.command(t) == SimCommand(True, 0.0, 0.0, -0.3, 0.0)

    events, _ = c.on_truth(_truth(t + 0.5, z=0.25))
    assert events == [] and c.mode == "landing"

    events, _ = c.on_truth(_truth(t + 1.0, z=0.1))
    assert events == ["land_done"] and c.mode == "landed"
    assert c.command(t + 1.0) == SimCommand(False, 0.0, 0.0, 0.0, 0.0)

    # Land from landed is a no-op.
    c.land(t + 1.1)
    assert c.mode == "landed"

    # Land from taking_off also works.
    c.takeoff(t + 2.0)
    assert c.mode == "taking_off"
    c.land(t + 2.1)
    assert c.mode == "landing"


def test_emergency_disables_and_is_sticky():
    c, t = _flying_ctrl(t=1.0)
    c.set_rc(t, to_rc(Sticks(x=0.5)))
    c.emergency(t)
    assert c.mode == "off"
    assert c.command(t + 1.0) == SimCommand(False, 0.0, 0.0, 0.0, 0.0)
    c.takeoff(t + 1.0)
    c.land(t + 1.1)
    assert c.mode == "off"
    assert c.command(t + 2.0) == SimCommand(False, 0.0, 0.0, 0.0, 0.0)


def test_battery_drains_and_motor_time_advances_only_while_airborne():
    p = SimParams(battery_start=100.0, battery_drain=10.0)
    c = SimController(p)
    # Landed for 5 s: no drain.
    c.on_truth(_truth(1.0, z=0.0))
    c.on_truth(_truth(6.0, z=0.0))
    assert c.battery == 100.0
    assert c.motor_time == 0.0

    # Taking off for 1 s, flying for 2 s, landing for 1 s -> 4 s airborne.
    c.takeoff(6.0)
    c.on_truth(_truth(7.0, z=0.8))  # taking_off -> flying (1 s)
    c.on_truth(_truth(9.0, z=0.8))  # flying (2 s)
    c.land(9.0)
    c.on_truth(_truth(10.0, z=0.05))  # landing -> landed (1 s)
    assert c.battery == pytest.approx(60.0)
    assert c.motor_time == pytest.approx(4.0)

    # Landed again for 3 s: no further drain.
    c.on_truth(_truth(13.0, z=0.0))
    assert c.battery == pytest.approx(60.0)
    assert c.motor_time == pytest.approx(4.0)

    # Battery clamps at 0.0.
    c.takeoff(13.0)
    c.on_truth(_truth(25.0, z=0.8))
    assert c.battery == 0.0


def test_telemetry_rate_rounding_attitude_and_negative_z_clamp():
    p = SimParams(telemetry_rate=10.0, telemetry_delay=0.0, telemetry_jitter=0.0, battery_start=88.4)
    c = SimController(p)
    roll, pitch, yaw = math.radians(12.0), math.radians(-7.0), math.radians(45.0)
    q = _euler_to_quat(roll, pitch, yaw)
    _, samples = c.on_truth(_truth(1.0, p=(1.0, 2.0, 0.854), q=q, v_body=(0.34, -0.22, 0.16), yaw_rate=0.5))
    assert len(samples) == 1
    tel = samples[0]
    assert tel.raw.startswith("pitch:")
    assert math.degrees(tel.roll) == pytest.approx(12.0, abs=0.5)
    assert math.degrees(tel.pitch) == pytest.approx(-7.0, abs=0.5)
    assert math.degrees(tel.yaw) == pytest.approx(45.0, abs=0.5)
    assert tel.vel_x == pytest.approx(0.3, abs=0.05)
    assert tel.vel_y == pytest.approx(-0.2, abs=0.05)
    assert tel.vel_z == pytest.approx(0.2, abs=0.05)
    assert tel.acc_z == pytest.approx(G, rel=1e-3)
    assert tel.height == pytest.approx(0.85)
    assert tel.tof == pytest.approx(0.95)
    assert tel.baro == 0.0
    assert tel.battery == 88.0
    assert tel.temp_low == 60.0 and tel.temp_high == 62.0
    assert tel.motor_time == 0.0

    # Negative z clamps height to 0.0 and tof to 0.1.
    _, samples2 = c.on_truth(_truth(1.1, p=(0.0, 0.0, -0.05)))
    assert len(samples2) == 1
    assert samples2[0].height == 0.0
    assert samples2[0].tof == pytest.approx(0.1)


def test_telemetry_delay_and_jitter_and_seed_determinism():
    p = SimParams(telemetry_rate=10.0, telemetry_delay=0.04, telemetry_jitter=0.0)
    c = SimController(p)
    # Sample taken at t=1.0 -> released at t=1.04.
    _, s0 = c.on_truth(_truth(1.0, z=0.5))
    assert s0 == []
    _, s1 = c.on_truth(_truth(1.03, z=0.5))
    assert s1 == []
    _, s2 = c.on_truth(_truth(1.04, z=0.5))
    assert len(s2) == 1
    assert s2[0].height == pytest.approx(0.5)

    # With jitter at fine dt=1ms: verify rate (~10 Hz), lag bounds, determinism, and distinct seeds.
    dt = 0.001
    delay, jitter, period = 0.04, 0.01, 0.1

    def collect(seed: int) -> list[tuple[float, float]]:
        ctrl = SimController(SimParams(telemetry_rate=10.0, telemetry_delay=delay,
                                       telemetry_jitter=jitter, seed=seed))
        out = []
        for k in range(1, 2001):  # t = 0.001 .. 2.000 s at 1000 Hz
            t = round(dt * k, 6)
            _, tels = ctrl.on_truth(_truth(t, z=0.5))
            for tel in tels:
                out.append((t, tel.height))
        return out

    run_a = collect(seed=42)
    run_b = collect(seed=42)
    run_c = collect(seed=43)
    assert run_a == run_b
    assert run_a != run_c
    assert 19 <= len(run_a) <= 20
    for idx, (t_rel, _) in enumerate(run_a):
        t_sample = dt + idx * period
        lag = t_rel - t_sample
        assert delay - jitter - 1e-9 <= lag <= delay + jitter + dt + 1e-9


def test_stale_rc_cleared_across_land_and_next_takeoff():
    p = SimParams(cmd_delay=1.0, takeoff_height=0.8, land_height=0.1)
    c, t = _flying_ctrl(p, t=1.0)
    # Queue a strong forward command due at t + 1.0, then land before it arrives.
    c.set_rc(t, to_rc(Sticks(x=0.9)))
    c.land(t + 0.1)
    events, _ = c.on_truth(_truth(t + 0.2, z=0.05))
    assert events == ["land_done"] and c.mode == "landed"

    # Next takeoff must clear the stale command queued during the prior flight.
    c.takeoff(t + 0.3)
    events, _ = c.on_truth(_truth(t + 0.4, z=0.9))
    assert events == ["takeoff_done"] and c.mode == "flying"
    assert c.command(t + 1.5) == SimCommand(True, 0.0, 0.0, 0.0, 0.0)


def test_invalid_times_in_set_rc_and_command():
    p = SimParams(cmd_delay=0.2)
    c, t = _flying_ctrl(p, t=1.0)
    # Non-positive and non-finite set_rc timestamps are ignored.
    for bad_t in (0.0, -0.5, math.nan, math.inf, -math.inf):
        c.set_rc(bad_t, to_rc(Sticks(x=0.8)))
    assert c.command(t + 1.0) == SimCommand(True, 0.0, 0.0, 0.0, 0.0)

    # Valid command queued, then command() called with non-finite t fails closed without dropping queue.
    t_cmd = 2.0
    c.set_rc(t_cmd, to_rc(Sticks(x=0.5)))
    for bad_t in (math.nan, math.inf, -math.inf):
        assert c.command(bad_t) == SimCommand(False, 0.0, 0.0, 0.0, 0.0)
    assert c.command(t_cmd + 0.2) == SimCommand(True, 0.5, 0.0, 0.0, 0.0)


def test_telemetry_resyncs_after_stall_no_burst():
    p = SimParams(telemetry_rate=10.0, telemetry_delay=0.0, telemetry_jitter=0.0)
    c = SimController(p)
    _, s1 = c.on_truth(_truth(1.0, z=0.5))
    assert len(s1) == 1
    # Jump forward 5 s (> 0.5 s anti-burst threshold) -> only 1 sample, not 50!
    _, s2 = c.on_truth(_truth(6.0, z=0.5))
    assert len(s2) == 1


def test_ignores_invalid_non_finite_non_positive_and_backward_truth():
    c = SimController(SimParams(telemetry_delay=0.0, telemetry_jitter=0.0))
    c.takeoff(0.5)

    # t <= 0 ignored
    assert c.on_truth(_truth(0.0, z=1.0)) == ([], [])
    assert c.on_truth(_truth(-1.0, z=1.0)) == ([], [])
    assert c.mode == "taking_off"

    # Non-finite fields ignored
    bad = [
        _truth(math.nan, z=1.0),
        _truth(math.inf, z=1.0),
        _truth(1.0, p=(math.nan, 0.0, 1.0)),
        _truth(1.0, q=(0.0, 0.0, math.inf, 1.0)),
        _truth(1.0, v_body=(0.0, -math.inf, 0.0)),
        _truth(1.0, yaw_rate=math.nan),
    ]
    for tr in bad:
        assert c.on_truth(tr) == ([], [])
    assert c.mode == "taking_off"

    # Valid truth at t=2.0 advances and finishes takeoff.
    events, tels = c.on_truth(_truth(2.0, z=0.9))
    assert events == ["takeoff_done"] and len(tels) == 1
    bat_at_2 = c.battery

    # Backward time ignored completely.
    c.land(2.0)
    assert c.on_truth(_truth(1.5, z=0.0)) == ([], [])
    assert c.mode == "landing"
    assert c.battery == bat_at_2


def test_sim_config_matches_builder_expectations():
    p = SimParams(stick_scale=(1.1, 1.2, 0.9, 1.6), cmd_delay=0.55, telemetry_rate=10.0,
                  telemetry_delay=0.04, telemetry_jitter=0.01, battery_start=95.0, seed=7)
    cfg = SimController(p).sim_config()
    assert cfg == {
        "backend": "sim",
        "cmd_delay": 0.55,
        "K": [1.1, 1.2, 0.9, 1.6],
        "telemetry_rate": 10.0,
        "telemetry_delay": 0.04,
        "telemetry_jitter": 0.01,
        "battery_start": 95.0,
        "seed": 7,
    }
