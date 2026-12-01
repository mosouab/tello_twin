"""clock_check (spec 6.3): live timing statistics of the raw Vicon topic, and clock_check.yaml on exit.

Every `print_period` seconds it logs rate, drops, offset (arrival - stamp, 5th percentile), jitter, drift and
whether the stamps are usable, over the last `window` seconds (tello_core.sync.ClockCheck). On exit it writes
`clock_check.yaml` into `output_dir` (the session folder; empty: no file). Arrival times are the node's ROS
clock (sim time with use_sim_time), like the bag receive times the dataset builder uses.

Parameters: lab_file, output_dir, window (60 s), print_period (2 s).
"""
from __future__ import annotations

import datetime
import os
from pathlib import Path

import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from tello_core.lab import load_lab
from tello_core.sync import ClockCheck
from tello_driver.node_main import run
from tello_driver.ros_time import stamp_to_seconds

from .messages import TYPES, read_pose


class ClockCheckNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("clock_check", **kwargs)
        p = self.declare_parameter
        self.lab = load_lab(p("lab_file", "").value)
        self.output_dir = p("output_dir", "").value
        self.window = float(p("window", 60.0).value)
        m = self.lab.mocap
        self.check = ClockCheck(m.expected_rate, window=self.window)
        self.started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        self.create_subscription(TYPES[m.effective_type], m.effective_topic, self._on_raw, qos_profile_sensor_data)
        self.create_timer(float(p("print_period", 2.0).value), self._print)
        self.get_logger().info(f"clock_check: {m.effective_type} on {m.effective_topic}, window {self.window:.0f} s")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_raw(self, msg) -> None:
        now = self._now()
        if now <= 0.0:
            return
        header, _, _ = read_pose(msg)
        self.check.add(now, stamp_to_seconds(header.stamp))

    def _print(self) -> None:
        r = self.check.report(self._now())
        self.get_logger().info(r.line() if r is not None else f"waiting for {self.lab.mocap.effective_topic}")

    def record(self) -> dict:
        m = self.lab.mocap
        r = self.check.report(self._now())
        return {"topic": m.effective_topic, "type": m.effective_type, "source": m.source, "rigid_body": m.rigid_body,
                "window_s": self.window, "started": self.started,
                "ended": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "report": None if r is None else r.as_dict()}

    def write_report(self) -> None:
        """Write clock_check.yaml (atomic) into output_dir, if set."""
        if not self.output_dir:
            return
        path = Path(self.output_dir) / "clock_check.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".yaml.tmp")
        tmp.write_text(yaml.safe_dump(self.record(), sort_keys=False))
        os.replace(tmp, path)
        print(f"clock_check: wrote {path}", flush=True)


def main() -> None:
    run(ClockCheckNode, cleanup=lambda node: node.write_report())


if __name__ == "__main__":
    main()
