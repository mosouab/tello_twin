"""Unit tests for pre-/clock sim-time guards in mocap_adapter, mocap_sim, and clock_check."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from rclpy.time import Time

from tello_driver.testing import isolate_domain
from tello_mocap.clock_check import ClockCheckNode
from tello_mocap.mocap_adapter import MocapAdapter
from tello_mocap.mocap_sim import MocapSim

isolate_domain()

LAB = str(Path(__file__).parent / "data" / "lab_test.yaml")


class _FakeClock:
    def __init__(self, ns: int = 0) -> None:
        self.ns = ns

    def now(self) -> Time:
        return Time(nanoseconds=self.ns)


def _stamp(sec_f: float) -> TimeMsg:
    sec = int(sec_f)
    nanosec = int(round((sec_f - sec) * 1e9))
    return TimeMsg(sec=sec, nanosec=nanosec)


def _pose(stamp_s: float, x: float = 0.1, y: float = 0.2, z: float = 1.0) -> PoseStamped:
    msg = PoseStamped()
    msg.header.stamp = _stamp(stamp_s)
    msg.header.frame_id = "arena"
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = x, y, z
    msg.pose.orientation.w = 1.0
    return msg


def _odom(stamp_s: float, q=(0.0, 0.0, 0.0, 1.0)) -> Odometry:
    msg = Odometry()
    msg.header.stamp = _stamp(stamp_s)
    msg.header.frame_id = "arena"
    msg.pose.pose.position.z = 1.0
    o = msg.pose.pose.orientation
    o.x, o.y, o.z, o.w = q
    return msg


@pytest.fixture
def ros_ctx():
    rclpy.init()
    try:
        yield
    finally:
        rclpy.try_shutdown()


def test_mocap_adapter_ignores_pre_clock_samples(ros_ctx, monkeypatch):
    node = MocapAdapter(parameter_overrides=[
        Parameter("use_sim_time", value=True),
        Parameter("lab_file", value=LAB),
    ])
    try:
        assert node.mono() == 0.0
        node._on_raw(_pose(10.0))
        assert node.tracker.received == 0
        assert node.tracker.accepted == 0

        clock = _FakeClock(5_000_000_000)
        monkeypatch.setattr(node, "get_clock", lambda: clock)
        assert node.mono() == pytest.approx(5.0)
        node._on_raw(_pose(10.0))
        assert node.tracker.received == 1
        assert node.tracker.accepted == 1
    finally:
        node.destroy_node()


def test_mocap_sim_guards_pre_clock_and_preserves_3d_orientation(ros_ctx, monkeypatch):
    node = MocapSim(parameter_overrides=[
        Parameter("use_sim_time", value=True),
        Parameter("lab_file", value=LAB),
        Parameter("drop_prob", value=0.0),
        Parameter("noise_pos", value=0.0),
    ])
    try:
        # Truth sample with stamp 0.0 is ignored
        node._on_truth(_odom(0.0))
        assert node.sim.t0 is None
        assert len(node.queue) == 0

        # Truth sample with positive stamp and 3D tilt (non-zero roll & pitch) is queued with tilt preserved
        roll, pitch, yaw = 0.15, -0.10, 0.4
        cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
        cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
        cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
        q_in = (sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy)

        node._on_truth(_odom(5.0, q=q_in))
        assert node.sim.t0 == pytest.approx(5.0)
        assert len(node.queue) == 1
        qx, qy, qz, qw = node.queue[0].q
        roll_out = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch_out = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
        assert roll_out == pytest.approx(roll, abs=1e-9)
        assert pitch_out == pytest.approx(pitch, abs=1e-9)

        # _release does not drain while sim clock is still 0.0
        node._release()
        assert len(node.queue) == 1

        # Once sim clock advances past release time, _release drains the queue
        clock = _FakeClock(6_000_000_000)
        monkeypatch.setattr(node, "get_clock", lambda: clock)
        node._release()
        assert len(node.queue) == 0
    finally:
        node.destroy_node()


def test_clock_check_ignores_pre_clock_samples(ros_ctx, monkeypatch):
    node = ClockCheckNode(parameter_overrides=[
        Parameter("use_sim_time", value=True),
        Parameter("lab_file", value=LAB),
    ])
    try:
        for k in range(5):
            node._on_raw(_pose(10.0 + k * 0.01))
        assert node.check.report() is None

        clock = _FakeClock(5_000_000_000)
        monkeypatch.setattr(node, "get_clock", lambda: clock)
        for k in range(5):
            clock.ns = int((5.0 + k * 0.01) * 1e9)
            node._on_raw(_pose(10.0 + k * 0.01))
        assert node.check.report() is not None
    finally:
        node.destroy_node()
