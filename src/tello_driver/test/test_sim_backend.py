"""Unit tests for SimBackend (ROS wrapper over tello_core.sim.SimController)."""
from __future__ import annotations

import time

import pytest
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Bool

from tello_core.sim import SimParams
from tello_driver.backends import BackendError, SimBackend, make_backend
from tello_driver.ros_time import seconds_to_stamp
from tello_driver.testing import isolate_domain

isolate_domain()


class ManualClock:
    def __init__(self, t: float = 10.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class RosRig:
    def __init__(self) -> None:
        self.ctx = rclpy.Context()
        rclpy.init(context=self.ctx)
        self.node = rclpy.create_node("test_sim_backend_node", context=self.ctx)
        self.peer = rclpy.create_node("test_sim_backend_peer", context=self.ctx)
        self.exe = SingleThreadedExecutor(context=self.ctx)
        self.exe.add_node(self.node)
        self.exe.add_node(self.peer)
        self.cmd_vels: list[Twist] = []
        self.enables: list[bool] = []
        self.pub_truth = self.peer.create_publisher(Odometry, "/sim/truth/odom", 10)
        self.peer.create_subscription(Twist, "/sim/cmd_vel", self.cmd_vels.append, 10)
        self.peer.create_subscription(Bool, "/sim/enable", lambda m: self.enables.append(m.data), 10)

    def spin_until(self, predicate, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            self.exe.spin_once(timeout_sec=0.01)
        return predicate()

    def spin_briefly(self, duration: float = 0.05) -> None:
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            self.exe.spin_once(timeout_sec=0.01)

    def publish_truth(
        self,
        t: float,
        p=(0.0, 0.0, 0.02),
        q=(0.0, 0.0, 0.0, 1.0),
        v_body=(0.0, 0.0, 0.0),
        yaw_rate: float = 0.0,
    ) -> None:
        msg = Odometry()
        if t > 0.0:
            msg.header.stamp = seconds_to_stamp(t)
        msg.header.frame_id = "arena"
        msg.child_frame_id = "tello"
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = p
        msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = q
        msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = v_body
        msg.twist.twist.angular.z = yaw_rate
        self.pub_truth.publish(msg)

    def close(self) -> None:
        self.exe.remove_node(self.node)
        self.exe.remove_node(self.peer)
        self.node.destroy_node()
        self.peer.destroy_node()
        rclpy.shutdown(context=self.ctx)


@pytest.fixture
def rig():
    r = RosRig()
    try:
        yield r
    finally:
        r.close()


def wait_connected(rig: RosRig, be: SimBackend) -> None:
    assert rig.spin_until(
        lambda: (
            rig.pub_truth.get_subscription_count() >= 1
            and be._pub_cmd_vel.get_subscription_count() >= 1
            and be._pub_enable.get_subscription_count() >= 1
        )
    )


def test_capabilities_info_and_sim_config(rig: RosRig):
    clock = ManualClock()
    prm = SimParams(cmd_delay=0.5, stick_scale=(0.8, 0.9, 1.0, 1.2), battery_start=85.0, seed=4)
    be = SimBackend(rig.node, clock, prm)
    assert be.name == "sim"
    assert be.capabilities == frozenset({"telemetry"})
    assert "truth" not in be.capabilities
    assert be.info() == {"backend": "sim", "serial": "SIM0001", "sdk": "sim"}
    cfg = be.sim_config()
    assert cfg["backend"] == "sim"
    assert cfg["cmd_delay"] == 0.5
    assert cfg["K"] == [0.8, 0.9, 1.0, 1.2]
    assert cfg["battery_start"] == 85.0
    assert cfg["seed"] == 4


def test_commands_before_connect_raise(rig: RosRig):
    be = SimBackend(rig.node, ManualClock())
    for call in (
        lambda: be.send_sticks((0, 0, 0, 0)),
        be.takeoff,
        be.land,
        be.emergency,
    ):
        with pytest.raises(BackendError):
            call()
    be.update()  # safe no-op when disconnected


def test_lifecycle_truth_telemetry_sticks_and_delay(rig: RosRig):
    clock = ManualClock(1.0)
    prm = SimParams(
        cmd_delay=0.6,
        stick_scale=(1.0, 1.0, 1.0, 1.5),
        telemetry_delay=0.04,
        telemetry_jitter=0.0,
    )
    be = SimBackend(rig.node, clock, prm)
    events: list[tuple[str, str]] = []
    tel: list = []
    be.on_event = lambda kind, detail: events.append((kind, detail))
    be.on_telemetry = tel.append

    be.connect()
    assert events == [("connected", "")]
    # Wait for DDS discovery across all three endpoints before one-shot publishes.
    wait_connected(rig, be)

    # Stream truth at t=1.00 .. 1.15 -> delayed telemetry released after 0.04 s.
    for i in range(16):
        t = 1.0 + i * 0.01
        clock.t = t
        rig.publish_truth(t, p=(0.0, 0.0, 0.02))
        rig.spin_briefly(0.01)
    assert rig.spin_until(lambda: len(tel) >= 1)
    assert tel[0].battery == 100.0
    assert tel[0].raw.startswith("pitch:")

    # Takeoff -> enable=True, vz=climb_rate.
    clock.t = 2.0
    be.takeoff()
    rig.cmd_vels.clear()
    rig.enables.clear()
    be.update()
    assert rig.spin_until(lambda: len(rig.cmd_vels) >= 1 and len(rig.enables) >= 1)
    assert rig.enables[-1] is True
    assert rig.cmd_vels[-1].linear.z == pytest.approx(prm.climb_rate)

    # Reach takeoff height -> takeoff_done event.
    clock.t = 4.0
    rig.publish_truth(4.0, p=(0.0, 0.0, 0.85))
    assert rig.spin_until(lambda: any(k == "takeoff_done" for k, _ in events))

    # Send sticks (a=0, b=50 -> x=0.5; d=-20 -> yaw=+0.2) at t=4.0; delayed by 0.6 s.
    be.send_sticks((0, 50, 0, -20))
    clock.t = 4.5
    rig.cmd_vels.clear()
    rig.enables.clear()
    be.update()
    assert rig.spin_until(lambda: len(rig.cmd_vels) >= 1 and len(rig.enables) >= 1)
    assert rig.cmd_vels[-1].linear.x == pytest.approx(0.0)
    assert rig.cmd_vels[-1].angular.z == pytest.approx(0.0)

    clock.t = 4.65
    rig.cmd_vels.clear()
    rig.enables.clear()
    be.update()
    assert rig.spin_until(lambda: len(rig.cmd_vels) >= 1 and len(rig.enables) >= 1)
    assert rig.cmd_vels[-1].linear.x == pytest.approx(0.5)
    assert rig.cmd_vels[-1].angular.z == pytest.approx(0.3)

    # Land -> immediate publish vz=-descent_rate, then z <= land_height -> land_done and enable=False.
    clock.t = 5.0
    rig.cmd_vels.clear()
    rig.enables.clear()
    be.land()
    assert rig.spin_until(lambda: len(rig.cmd_vels) >= 1 and len(rig.enables) >= 1)
    assert rig.enables[-1] is True
    assert rig.cmd_vels[-1].linear.z == pytest.approx(-prm.descent_rate)

    clock.t = 7.0
    rig.publish_truth(7.0, p=(0.0, 0.0, 0.05))
    assert rig.spin_until(lambda: any(k == "land_done" for k, _ in events))
    rig.cmd_vels.clear()
    rig.enables.clear()
    be.update()
    assert rig.spin_until(lambda: len(rig.cmd_vels) >= 1 and len(rig.enables) >= 1)
    assert rig.enables[-1] is False
    assert rig.cmd_vels[-1].linear.z == pytest.approx(0.0)

    be.close()


def test_truth_zero_stamp_falls_back_to_clock(rig: RosRig):
    clock = ManualClock(5.0)
    be = SimBackend(rig.node, clock, SimParams(telemetry_delay=0.0, telemetry_jitter=0.0))
    tel: list = []
    be.on_telemetry = tel.append
    be.connect()
    wait_connected(rig, be)

    rig.publish_truth(0.0, p=(0.0, 0.0, 0.02))
    assert rig.spin_until(lambda: len(tel) >= 1)
    be.close()


def test_update_skips_when_clock_is_zero(rig: RosRig):
    clock = ManualClock(0.0)
    be = SimBackend(rig.node, clock)
    be.connect()
    wait_connected(rig, be)

    rig.cmd_vels.clear()
    rig.enables.clear()
    be.update()
    rig.spin_briefly(0.05)
    assert rig.cmd_vels == []
    assert rig.enables == []
    be.close()


def test_emergency_immediately_disables_and_zeroes(rig: RosRig):
    clock = ManualClock(2.0)
    be = SimBackend(rig.node, clock)
    be.connect()
    wait_connected(rig, be)

    be.takeoff()
    rig.cmd_vels.clear()
    rig.enables.clear()
    be.update()
    assert rig.spin_until(lambda: len(rig.cmd_vels) >= 1 and len(rig.enables) >= 1)
    assert rig.enables[-1] is True

    rig.cmd_vels.clear()
    rig.enables.clear()
    be.emergency()  # Must publish immediately without needing update()
    assert rig.spin_until(lambda: len(rig.enables) >= 1 and len(rig.cmd_vels) >= 1)
    assert rig.enables[-1] is False
    tw = rig.cmd_vels[-1]
    assert (tw.linear.x, tw.linear.y, tw.linear.z, tw.angular.z) == (0.0, 0.0, 0.0, 0.0)
    be.close()


def test_land_and_close_publish_immediately(rig: RosRig):
    clock = ManualClock(2.0)
    prm = SimParams()
    be = SimBackend(rig.node, clock, prm)
    be.connect()
    wait_connected(rig, be)

    be.takeoff()
    rig.publish_truth(2.5, p=(0.0, 0.0, 0.85))
    assert rig.spin_until(lambda: be.ctrl.mode == "flying")

    # land() must publish descent immediately without waiting for update().
    clock.t = 3.0
    rig.cmd_vels.clear()
    rig.enables.clear()
    be.land()
    assert rig.spin_until(lambda: len(rig.enables) >= 1 and len(rig.cmd_vels) >= 1)
    assert rig.enables[-1] is True
    assert rig.cmd_vels[-1].linear.z == pytest.approx(-prm.descent_rate)

    # close() must best-effort publish disable + zero twist before destroying publishers.
    rig.cmd_vels.clear()
    rig.enables.clear()
    be.close()
    assert rig.spin_until(lambda: len(rig.enables) >= 1 and len(rig.cmd_vels) >= 1)
    assert rig.enables[-1] is False
    tw = rig.cmd_vels[-1]
    assert (tw.linear.x, tw.linear.y, tw.linear.z, tw.angular.z) == (0.0, 0.0, 0.0, 0.0)


def test_close_is_idempotent_and_disconnects(rig: RosRig):
    be = SimBackend(rig.node, ManualClock(1.0))
    be.connect()
    be.close()
    be.close()
    with pytest.raises(BackendError):
        be.send_sticks((0, 0, 0, 0))


def test_make_backend_sim(rig: RosRig):
    clock = ManualClock(1.0)
    with pytest.raises(BackendError, match="node"):
        make_backend("sim", clock)

    be = make_backend(
        "sim",
        clock,
        {"cmd_delay": 0.4, "stick_scale": [0.8, 0.8, 0.9, 1.2], "battery_start": 75.0, "seed": 7},
        node=rig.node,
    )
    assert isinstance(be, SimBackend)
    cfg = be.sim_config()
    assert cfg["cmd_delay"] == 0.4
    assert cfg["K"] == [0.8, 0.8, 0.9, 1.2]
    assert cfg["battery_start"] == 75.0
    assert cfg["seed"] == 7
