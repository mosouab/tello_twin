"""Launch test (spec 1.1 criterion 3): safety layer failsafes through session.launch.py on the Gazebo Harmonic
simulation backend.

Exercises hold/release, command watchdog, Vicon-loss failsafe (mocap_lost_hover -> mocap_lost_land -> LANDING
within ~1.5 s sim time -> LANDED), and emergency stop + reset in one Gazebo session.
"""
import os
import secrets
import tempfile
import threading
import time
import unittest
from pathlib import Path

import launch
import launch_testing.actions
import pytest
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TwistStamped
from launch.launch_description_sources import PythonLaunchDescriptionSource
from std_srvs.srv import SetBool, Trigger
from tello_interfaces.msg import TelloEvent, TelloStatus

from tello_driver.ros_time import stamp_to_seconds
from tello_driver.testing import LATCHED, Probe, isolate_domain

isolate_domain()

HERE = Path(__file__).parent
SHARE = Path(get_package_share_directory("tello_bringup"))
ROOT = Path(tempfile.mkdtemp(prefix="tello_sim_failsafe_"))
GZ_PARTITION = f"tello_sim_fs_{os.getpid()}_{secrets.token_hex(4)}"

_lab_data = yaml.safe_load((HERE / "data" / "lab_test.yaml").read_text())
_lab_data["preflight"]["require_recording"] = False
_lab_file = ROOT / "lab_norec.yaml"
_lab_file.write_text(yaml.safe_dump(_lab_data, sort_keys=False))
LAB_NO_REC = str(_lab_file)


@pytest.mark.launch_test
def generate_test_description():
    session = launch.actions.IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(SHARE / "launch" / "session.launch.py")),
        launch_arguments={
            "backend": "sim",
            "session": "sim_fs",
            "lab_file": LAB_NO_REC,
            "console": "none",
            "gui": "false",
            "dataset_root": str(ROOT),
            "gz_partition": GZ_PARTITION,
        }.items(),
    )
    return launch.LaunchDescription([session, launch_testing.actions.ReadyToTest()])


class TestSimFailsafe(unittest.TestCase):
    def setUp(self):
        self.p = Probe([(TelloStatus, "/tello/status", 10), (TelloEvent, "/tello/events", LATCHED)])
        self.cmd_pub = self.p.publisher(TwistStamped, "/tello/cmd")
        self.streaming = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._stream, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.stop.set()
        self.thread.join(timeout=1.0)
        self.p.close()

    def _stream(self):
        while not self.stop.is_set():
            if self.streaming.is_set():
                self.cmd_pub.publish(TwistStamped())
            time.sleep(0.02)

    def st(self):
        return self.p.last("/tello/status")

    def event_after(self, kind: str, t0: float):
        for t, e in self.p.stamped("/tello/events"):
            if t >= t0 and e.type == kind:
                return e
        return None

    def first_status_after(self, state: int, t0: float):
        for t, s in self.p.stamped("/tello/status"):
            if t >= t0 and s.state == state:
                return s
        return None

    def fly(self):
        p = self.p
        assert p.wait_for(
            lambda: self.st() is not None and self.st().state == TelloStatus.LANDED
            and self.st().mocap_rate >= 90.0 and self.st().mocap_age < 0.2,
            45.0,
        ), self.st()
        self.streaming.set()
        res = p.call(Trigger, "/tello/takeoff", Trigger.Request(), timeout=10.0)
        assert res.success, res.message
        assert p.wait_for(lambda: self.st().state == TelloStatus.FLYING, 20.0), self.st()

    def test_hold_watchdog_vicon_loss_and_emergency_in_gazebo(self):
        p = self.p
        self.fly()

        # Hold overrides the runner, release gives control back
        res = p.call(SetBool, "/tello/hold", SetBool.Request(data=True), timeout=10.0)
        assert res.success, res.message
        assert p.wait_for(lambda: self.st().cmd_source == "hold", 10.0), self.st()
        res = p.call(SetBool, "/tello/hold", SetBool.Request(data=False), timeout=10.0)
        assert res.success, res.message
        assert p.wait_for(lambda: self.st().cmd_source == "runner", 10.0), self.st()

        # Command watchdog: stop streaming -> watchdog_hover, resume -> runner
        t0_wd = time.monotonic()
        self.streaming.clear()
        assert p.wait_for(lambda: self.event_after("watchdog_hover", t0_wd) is not None, 10.0), self.st()
        self.streaming.set()
        assert p.wait_for(lambda: self.st().cmd_source == "runner", 10.0), self.st()

        # Vicon loss: warm up /mocap_sim/pause so service discovery is already done before timing
        warm = p.call(SetBool, "/mocap_sim/pause", SetBool.Request(data=False), timeout=10.0)
        assert warm.success, warm.message
        t0_wall = time.monotonic()
        pause_res = p.call(SetBool, "/mocap_sim/pause", SetBool.Request(data=True), timeout=10.0)
        assert pause_res.success, pause_res.message
        t0_sim = stamp_to_seconds(self.st().header.stamp)

        assert p.wait_for(lambda: self.event_after("mocap_lost_hover", t0_wall) is not None, 15.0)
        assert p.wait_for(lambda: self.event_after("mocap_lost_land", t0_wall) is not None, 15.0)
        assert p.wait_for(lambda: self.first_status_after(TelloStatus.LANDING, t0_wall) is not None, 15.0)

        landing_status = self.first_status_after(TelloStatus.LANDING, t0_wall)
        dt_sim = stamp_to_seconds(landing_status.header.stamp) - t0_sim
        print(f"sim Vicon-loss -> LANDING elapsed sim time: {dt_sim:.3f} s")
        assert 1.2 <= dt_sim <= 2.2, f"expected LANDING within 1.2-2.2 s sim time (rule at 1.5 s), got {dt_sim:.3f} s"

        unpause_res = p.call(SetBool, "/mocap_sim/pause", SetBool.Request(data=False), timeout=10.0)
        assert unpause_res.success, unpause_res.message
        assert p.wait_for(lambda: self.st().state == TelloStatus.LANDED, 30.0), self.st()

        # Emergency & reset (last because SimController sets mode = "off" on emergency)
        self.fly()
        em_res = p.call(Trigger, "/tello/emergency", Trigger.Request(), timeout=10.0)
        assert em_res.success, em_res.message
        assert p.wait_for(lambda: self.st().state == TelloStatus.EMERGENCY, 10.0), self.st()
        assert not p.call(Trigger, "/tello/takeoff", Trigger.Request(), timeout=10.0).success
        rst_res = p.call(Trigger, "/tello/reset", Trigger.Request(), timeout=10.0)
        assert rst_res.success, rst_res.message
        assert p.wait_for(lambda: self.st().state == TelloStatus.LANDED, 10.0), self.st()
