"""mocap_sim (spec 6.2): emulates the lab's Vicon node from /sim/truth/odom.

Publishes on the lab's raw topic and type (lab.yaml), with noise, dropped frames, network delay and a clock
offset plus drift on the stamps. The values used are latched on /sim/mocap_sim/config; it is published again
with `t0` (the drift reference, a truth time) once the first sample is processed, so the dataset builder can
compute the true stamp-to-laptop mapping. Frame id: `arena` (spec 4.1). The service /mocap_sim/pause (SetBool)
stops the output, to test the Vicon-loss failsafe.

Parameters (override MocapSimParams): rate, clock_offset, clock_drift_ppm, drop_prob, noise_pos, stamp_mode, seed.
"""
from __future__ import annotations

import collections
import math

import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Header, String
from std_srvs.srv import SetBool

from tello_core.lab import load_lab
from tello_core.mocap import MocapSimParams, MocapSimulator, yaw_of_quat
from tello_driver.node_main import run
from tello_driver.qos import LATCHED
from tello_driver.ros_time import seconds_to_stamp, stamp_to_seconds

from .messages import TYPES, build_pose


class MocapSim(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("mocap_sim", **kwargs)
        self._use_sim_time = bool(self.get_parameter("use_sim_time").value)
        p = self.declare_parameter
        self.lab = load_lab(p("lab_file", "").value)
        d = MocapSimParams()
        self.prm = MocapSimParams(rate=p("rate", d.rate).value, clock_offset=p("clock_offset", d.clock_offset).value,
                                  clock_drift_ppm=p("clock_drift_ppm", d.clock_drift_ppm).value,
                                  drop_prob=p("drop_prob", d.drop_prob).value,
                                  noise_pos=p("noise_pos", d.noise_pos).value,
                                  stamp_mode=p("stamp_mode", d.stamp_mode).value, seed=p("seed", d.seed).value)
        self.sim = MocapSimulator(self.prm)
        m = self.lab.mocap
        self.pub = self.create_publisher(TYPES[m.raw_type], m.raw_topic, 10)
        self.cfg = dict(self.prm.as_dict(), topic=m.raw_topic, type=m.raw_type, t0=None)
        self.pub_cfg = self.create_publisher(String, "/sim/mocap_sim/config", LATCHED)
        self._publish_config()
        self.create_subscription(Odometry, "/sim/truth/odom", self._on_truth, qos_profile_sensor_data)
        self.create_service(SetBool, "~/pause", self._srv_pause)
        self.queue: collections.deque = collections.deque()
        self.paused = False
        self.create_timer(0.002, self._release)

    def _publish_config(self) -> None:
        self.pub_cfg.publish(String(data=yaml.safe_dump(self.cfg, sort_keys=True)))

    def _srv_pause(self, req, res):
        self.paused = bool(req.data)
        res.success, res.message = True, "paused" if self.paused else "running"
        return res

    def _on_truth(self, m: Odometry) -> None:
        t = stamp_to_seconds(m.header.stamp)
        if not math.isfinite(t) or t <= 0.0:
            return
        pp, q = m.pose.pose.position, m.pose.pose.orientation
        s = self.sim.process(t, (pp.x, pp.y, pp.z), yaw_of_quat((q.x, q.y, q.z, q.w)), q=(q.x, q.y, q.z, q.w))
        if self.cfg["t0"] is None and self.sim.t0 is not None:
            self.cfg["t0"] = self.sim.t0
            self._publish_config()
        if s is not None and not self.paused:
            self.queue.append(s)

    def _release(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._use_sim_time and now <= 0.0:
            return
        m = self.lab.mocap
        while self.queue and self.queue[0].release <= now:
            s = self.queue.popleft()
            header = Header(stamp=seconds_to_stamp(s.stamp), frame_id="arena")
            self.pub.publish(build_pose(m.raw_type, header, s.p, s.q, m.rigid_body))


def main() -> None:
    run(MocapSim)


if __name__ == "__main__":
    main()
