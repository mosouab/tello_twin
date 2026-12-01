import math

import numpy as np
import pytest

from tello_core.mocap import (MocapSimParams, MocapSimulator, MocapTracker, quat_of_yaw, rotate_yaw,
                              yaw_of_quat)


def test_quaternion_helpers():
    for yaw in (0.0, 0.5, -2.0, 3.1):
        assert yaw_of_quat(quat_of_yaw(yaw)) == pytest.approx(yaw)
    assert yaw_of_quat(rotate_yaw(quat_of_yaw(0.2), 0.3)) == pytest.approx(0.5)


def feed_line(tr, n, v=0.5, dt=0.01, t0=0.0, y0=0.0):
    out = None
    for k in range(n):
        t = t0 + k * dt
        out = tr.update(t, (v * t, y0, 1.0), quat_of_yaw(0.0)) or out
    return out


def test_constant_velocity_is_estimated():
    out = feed_line(MocapTracker(), 100)
    assert out.v[0] == pytest.approx(0.5, rel=1e-3) and out.v[1] == pytest.approx(0.0, abs=1e-9)


def test_clock_offset_does_not_change_velocity():
    tr = MocapTracker()
    out = None
    for k in range(100):
        t = k * 0.01
        out = tr.update(t + 1000.35, (0.5 * t, 0.0, 1.0), quat_of_yaw(0.0)) or out
    assert out.v[0] == pytest.approx(0.5, rel=1e-3)


def test_jump_rejected_then_threshold_grows():
    tr = MocapTracker(thr_pos=0.3)
    for k in range(10):                    # 0.1 mm/frame: a pose repeated exactly would be a frozen source
        assert tr.update(1.0 + k * 0.01, (1e-4 * k, 0.0, 1.0), quat_of_yaw(0.0)) is not None
    results = [tr.update(1.1 + k * 0.01, (0.55, 0.0, 1.0), quat_of_yaw(0.0)) for k in range(4)]
    # thresholds 0.3, 0.4, 0.5 reject the 0.55 m jump; 0.6 accepts it
    assert [r is None for r in results] == [True, True, True, False]
    assert tr.rejected == 3 and tr.accepted == 11


@pytest.mark.parametrize("p, q, t", [
    ((math.nan, 0.0, 1.0), quat_of_yaw(0.0), 0.2),
    ((0.0, 0.0, 1.0), (0.0, 0.0, math.inf, 1.0), 0.2),
    ((0.0, 0.0, -0.5), quat_of_yaw(0.0), 0.2),          # below z_floor
    ((0.01, 0.0, 1.0), quat_of_yaw(0.0), 0.05),         # not newer than the last sample
    ((0.0, 0.0, 1.0), quat_of_yaw(0.0), 0.2),           # the last accepted pose again: a frozen source
    ((0.0, 0.0, 1.0), quat_of_yaw(1.0), 0.2),           # yaw jump 1.0 rad > 0.5
])
def test_invalid_samples_are_rejected(p, q, t):
    tr = MocapTracker()
    tr.update(0.1, (0.0, 0.0, 1.0), quat_of_yaw(0.0))
    assert tr.update(t, p, q) is None and tr.rejected == 1


def test_heading_offset_is_applied():
    out = MocapTracker(heading_offset=0.2).update(1.0, (0.0, 0.0, 1.0), quat_of_yaw(0.1))
    assert out.yaw == pytest.approx(0.3) and yaw_of_quat(out.q) == pytest.approx(0.3)


def test_simulator_decimates_to_its_rate():
    sim = MocapSimulator(MocapSimParams(rate=100.0, drop_prob=0.0))
    out = [sim.process(k * 0.005, (0.0, 0.0, 1.0), 0.0) for k in range(400)]   # 200 Hz input, 2 s
    assert sum(s is not None for s in out) == 200


def test_simulator_stamp_offset_drift_and_none_mode():
    prm = MocapSimParams(drop_prob=0.0, noise_pos=0.0, noise_yaw=0.0, clock_offset=0.35, clock_drift_ppm=20.0)
    sim = MocapSimulator(prm)
    first = sim.process(10.0, (0.0, 0.0, 1.0), 0.0)
    later = sim.process(110.0, (0.0, 0.0, 1.0), 0.0)
    assert first.stamp == pytest.approx(10.35) and later.stamp == pytest.approx(110.35 + 20e-6 * 100.0)
    none = MocapSimulator(MocapSimParams(stamp_mode="none", drop_prob=0.0)).process(5.0, (0, 0, 1), 0.0)
    assert none.stamp == 0.0


def test_simulator_delay_and_noise():
    prm = MocapSimParams(drop_prob=0.0, delay=0.003, delay_jitter=0.001, noise_pos=0.0005, seed=4)
    sim = MocapSimulator(prm)
    samples = [sim.process(k * 0.01, (0.0, 0.0, 1.0), 0.0) for k in range(5000)]
    lags = np.array([s.release - k * 0.01 for k, s in enumerate(samples)])
    assert lags.min() >= 0.002 - 1e-9 and lags.max() <= 0.004 + 1e-9
    xs = np.array([s.p[0] for s in samples])
    assert xs.std() == pytest.approx(0.0005, rel=0.1)


def test_simulator_drops_in_bursts_and_is_reproducible():
    every = MocapSimulator(MocapSimParams(drop_prob=1.0, drop_burst=1))
    assert all(every.process(k * 0.01, (0, 0, 1), 0.0) is None for k in range(50)) and every.dropped == 50
    a, b = (MocapSimulator(MocapSimParams(drop_prob=0.2, seed=7)) for _ in range(2))
    ra = [a.process(k * 0.01, (0, 0, 1), 0.0) is None for k in range(500)]
    rb = [b.process(k * 0.01, (0, 0, 1), 0.0) is None for k in range(500)]
    assert ra == rb and 0 < sum(ra) < 500


def test_simulator_params_validation():
    with pytest.raises(ValueError):
        MocapSimParams(stamp_mode="host")
    with pytest.raises(ValueError):
        MocapSimParams(drop_burst=0)


def test_simulator_keeps_jittery_input_at_its_rate():
    sim = MocapSimulator(MocapSimParams(rate=100.0, drop_prob=0.0))
    rng = np.random.default_rng(1)
    ts = [k * 0.01 + float(rng.uniform(0.0, 0.004)) for k in range(500)]      # 100 Hz, up to 4 ms late
    assert sum(sim.process(t, (0.0, 0.0, 1.0), 0.0) is not None for t in ts) == 500


def test_zero_stamps_fall_back_to_arrival_times():
    tr = MocapTracker()
    outs = [tr.update(0.0, (0.5 * k * 0.01, 0.0, 1.0), quat_of_yaw(0.0), arrival=100.0 + k * 0.01)
            for k in range(60)]
    assert outs[:MocapTracker.STAMP_BAD_LIMIT - 1] == [None] * (MocapTracker.STAMP_BAD_LIMIT - 1)
    assert all(o is not None for o in outs[MocapTracker.STAMP_BAD_LIMIT - 1:])
    assert not tr.stamps_usable
    assert outs[-1].v[0] == pytest.approx(0.5, rel=1e-3)


def test_good_stamps_take_over_again():
    tr = MocapTracker()
    for k in range(20):                                   # stamp_mode none first
        tr.update(0.0, (0.0, 0.0, 1.0), quat_of_yaw(0.0), arrival=10.0 + k * 0.01)
    assert not tr.stamps_usable
    rng = np.random.default_rng(0)
    out = None
    for k in range(20, 120):                              # then good stamps, with very jittery arrivals
        t = 5.0 + k * 0.01
        out = tr.update(t, (0.5 * (t - 5.2), 0.0, 1.0), quat_of_yaw(0.0),
                        arrival=10.0 + k * 0.01 + float(rng.uniform(0, 0.004)))
    assert tr.stamps_usable
    assert out.v[0] == pytest.approx(0.5, rel=1e-3)        # differenced on the clean stamps


def test_bad_stamps_without_arrival_are_still_rejected():
    tr = MocapTracker()
    assert all(tr.update(0.0, (0.0, 0.0, 1.0), quat_of_yaw(0.0)) is None for _ in range(20))
    assert tr.stamps_usable and tr.rejected == 20


def test_simulator_reports_its_drift_reference():
    sim = MocapSimulator(MocapSimParams(drop_prob=0.0))
    assert sim.t0 is None
    s = sim.process(50.0, (0.0, 0.0, 1.0), 0.0)
    sim.process(50.01, (0.0, 0.0, 1.0), 0.0)
    assert sim.t0 == 50.0 and s.stamp == pytest.approx(50.0 + 0.35)


def hover_stream(tr, n=50, t0=1000.0, a0=5000.0, stamps=True):
    """n samples of a drone hovering at 1 m with a little noise; returns the last (stamp, p, q, arrival)."""
    q = quat_of_yaw(0.0)
    for i in range(n):
        t, p, a = (t0 + 0.01 * i if stamps else 0.0), (0.001 * (i % 3), 0.0, 1.0), a0 + 0.01 * i
        assert tr.update(t, p, q, arrival=a) is not None or i < MocapTracker.STAMP_BAD_LIMIT
    return t, p, q, a


def test_frozen_source_republishing_its_last_frame_is_rejected():
    # a lab node that keeps republishing its last message: same stamp, same pose, fresh arrivals
    tr = MocapTracker()
    t, p, q, a = hover_stream(tr)
    rejected = tr.rejected
    outs = [tr.update(t, p, q, arrival=a + 0.01 * k) for k in range(1, 51)]
    assert outs == [None] * 50 and tr.rejected == rejected + 50
    assert tr.stamps_usable                               # a frozen frame does not count toward arrival mode


def test_frozen_pose_with_zero_stamps_is_rejected_after_the_first():
    tr = MocapTracker()
    _, _, q, a = hover_stream(tr, n=20, stamps=False)     # arrival mode
    assert not tr.stamps_usable
    p = (0.005, 0.002, 1.0)
    outs = [tr.update(0.0, p, q, arrival=a + 0.01 * k) for k in range(1, 51)]
    assert outs[0] is not None and outs[1:] == [None] * 49


def test_frozen_pose_with_increasing_stamps_is_rejected_after_the_first():
    tr = MocapTracker()
    t, _, q, a = hover_stream(tr)
    p = (0.002, 0.0005, 1.0)
    outs = [tr.update(t + 0.01 * k, p, q, arrival=a + 0.01 * k) for k in range(1, 51)]
    assert outs[0] is not None and outs[1:] == [None] * 49
    assert tr.stamps_usable


def test_a_nan_stamp_accepted_in_arrival_mode_does_not_block_the_stamps():
    tr = MocapTracker()
    _, _, q, a = hover_stream(tr, n=20, stamps=False)     # arrival mode
    assert tr.update(math.nan, (0.0025, 0.0, 1.0), q, arrival=a + 0.01) is not None
    for k in range(2, 2 + MocapTracker.STAMP_GOOD_LIMIT):  # then exactly enough good stamps to switch back
        tr.update(2000.0 + 0.01 * k, (0.001 * (k % 3), 0.0, 1.0), q, arrival=a + 0.01 * k)
    assert tr.stamps_usable


@pytest.mark.parametrize("z", [0.0, 1.0])                 # still on the ground, hovering
def test_noisy_poses_are_never_taken_for_a_frozen_source(z):
    sim = MocapSimulator(MocapSimParams(drop_prob=0.0, seed=3))      # mocap_sim's default noise
    tr = MocapTracker()
    for k in range(3000):
        s = sim.process(k * 0.01, (0.0, 0.0, z), 0.0)
        tr.update(s.stamp, s.p, s.q, arrival=s.release)
    assert tr.rejected == 0 and tr.accepted == 3000


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def _quat_to_roll_pitch(q) -> tuple[float, float]:
    x, y, z, w = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    return roll, pitch


def test_simulator_preserves_3d_roll_and_pitch_when_q_given():
    roll_in, pitch_in, yaw_in = 0.12, -0.08, 0.5
    q_in = _euler_to_quat(roll_in, pitch_in, yaw_in)

    # Zero yaw noise: orientation preserved exactly
    sim0 = MocapSimulator(MocapSimParams(drop_prob=0.0, noise_pos=0.0, noise_yaw=0.0, seed=1))
    s0 = sim0.process(1.0, (0.0, 0.0, 1.0), yaw_in, q=q_in)
    r0, p0 = _quat_to_roll_pitch(s0.q)
    assert r0 == pytest.approx(roll_in, abs=1e-12)
    assert p0 == pytest.approx(pitch_in, abs=1e-12)
    assert yaw_of_quat(s0.q) == pytest.approx(yaw_in, abs=1e-12)

    # Non-zero yaw noise: roll and pitch stay exact while yaw shifts
    sim_n = MocapSimulator(MocapSimParams(drop_prob=0.0, noise_pos=0.0, noise_yaw=0.05, seed=2))
    samples = [sim_n.process(1.0 + k * 0.01, (0.0, 0.0, 1.0), yaw_in, q=q_in) for k in range(200)]
    yaws = []
    for s in samples:
        r, p = _quat_to_roll_pitch(s.q)
        assert r == pytest.approx(roll_in, abs=1e-12)
        assert p == pytest.approx(pitch_in, abs=1e-12)
        yaws.append(yaw_of_quat(s.q))
    assert np.std(yaws) == pytest.approx(0.05, rel=0.2)

    # Backward compatibility: q=None still returns pure-yaw quat_of_yaw
    sim_pure = MocapSimulator(MocapSimParams(drop_prob=0.0, noise_pos=0.0, noise_yaw=0.0, seed=3))
    sp = sim_pure.process(1.0, (0.0, 0.0, 1.0), yaw_in)
    assert sp.q == pytest.approx(quat_of_yaw(yaw_in), abs=1e-12)
    assert sp.q[0] == 0.0 and sp.q[1] == 0.0
