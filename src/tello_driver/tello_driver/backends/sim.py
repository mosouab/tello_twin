"""Gazebo Harmonic simulation backend (spec section 10).

Thin ROS wrapper over `tello_core.sim.SimController`: subscribes to Gazebo ground-truth odometry on
`/sim/truth/odom` (body-frame twist from `gz-sim-odometry-publisher-system`), publishes motor enable on
`/sim/enable` and delayed body-frame velocity setpoints on `/sim/cmd_vel`, and emits SDK-rounded telemetry
and takeoff/landing events to `tello_node`.
"""
from __future__ import annotations

import math
from typing import Callable

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool

from tello_core.sim import SimCommand, SimController, SimParams, SimTruth

from ..ros_time import stamp_to_seconds
from .base import Backend, BackendError


class SimBackend(Backend):
    name = "sim"
    # Gazebo + ros_gz_bridge already publish /sim/truth/odom; do not advertise "truth" here so tello_node
    # does not create a competing /sim/truth/odom publisher.
    capabilities = frozenset({"telemetry"})

    def __init__(self, node: Node, clock: Callable[[], float], params: SimParams = SimParams()) -> None:
        super().__init__()
        self.node = node
        self.clock = clock
        self.prm = params
        self.ctrl = SimController(params)
        self._connected = False
        self._pub_cmd_vel = None
        self._pub_enable = None
        self._sub_truth = None

    def connect(self) -> None:
        if self._connected:
            return
        self.ctrl = SimController(self.prm)
        self._pub_cmd_vel = self.node.create_publisher(Twist, "/sim/cmd_vel", 10)
        self._pub_enable = self.node.create_publisher(Bool, "/sim/enable", 10)
        self._sub_truth = self.node.create_subscription(
            Odometry, "/sim/truth/odom", self._on_truth, qos_profile_sensor_data
        )
        self._connected = True
        self.on_event("connected", "")

    def close(self) -> None:
        if self._connected:
            try:
                self._publish_command(SimCommand(False, 0.0, 0.0, 0.0, 0.0))
            except Exception:
                pass
        self._connected = False
        for attr, destroy in (
            ("_sub_truth", self.node.destroy_subscription),
            ("_pub_cmd_vel", self.node.destroy_publisher),
            ("_pub_enable", self.node.destroy_publisher),
        ):
            entity = getattr(self, attr)
            if entity is not None:
                setattr(self, attr, None)
                try:
                    destroy(entity)
                except Exception:
                    pass

    def _require(self) -> SimController:
        if not self._connected:
            raise BackendError("sim backend not connected")
        return self.ctrl

    def _publish_command(self, cmd: SimCommand) -> None:
        if self._pub_enable is not None:
            self._pub_enable.publish(Bool(data=bool(cmd.enable)))
        if self._pub_cmd_vel is not None:
            msg = Twist()
            msg.linear.x = float(cmd.vx)
            msg.linear.y = float(cmd.vy)
            msg.linear.z = float(cmd.vz)
            msg.angular.z = float(cmd.yaw_rate)
            self._pub_cmd_vel.publish(msg)

    def _on_truth(self, msg: Odometry) -> None:
        if not self._connected:
            return
        t = stamp_to_seconds(msg.header.stamp)
        if not (math.isfinite(t) and t > 0.0):
            t = self.clock()
        pp = msg.pose.pose.position
        oq = msg.pose.pose.orientation
        tw = msg.twist.twist
        truth = SimTruth(
            t=t,
            p=(pp.x, pp.y, pp.z),
            q=(oq.x, oq.y, oq.z, oq.w),
            v_body=(tw.linear.x, tw.linear.y, tw.linear.z),
            yaw_rate=tw.angular.z,
        )
        events, samples = self.ctrl.on_truth(truth)
        for ev in events:
            self.on_event(ev, "")
        for sample in samples:
            self.on_telemetry(sample)

    def send_sticks(self, rc: tuple[int, int, int, int]) -> None:
        self._require().set_rc(self.clock(), rc)

    def takeoff(self) -> None:
        self._require().takeoff(self.clock())

    def land(self) -> None:
        t = self.clock()
        ctrl = self._require()
        ctrl.land(t)
        if math.isfinite(t) and t > 0.0:
            self._publish_command(ctrl.command(t))

    def emergency(self) -> None:
        self._require().emergency(self.clock())
        self._publish_command(SimCommand(False, 0.0, 0.0, 0.0, 0.0))

    def update(self) -> None:
        if not self._connected:
            return
        t = self.clock()
        if not (math.isfinite(t) and t > 0.0):
            return
        self._publish_command(self.ctrl.command(t))

    def info(self) -> dict:
        return {"backend": "sim", "serial": "SIM0001", "sdk": "sim"}

    def sim_config(self) -> dict:
        return self.ctrl.sim_config()
