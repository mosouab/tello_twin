"""Launch test (spec 1.1 criterion 3): Vicon-loss failsafe through session.launch.py on the Gazebo Harmonic
simulation backend.

Pausing /mocap_sim/pause while flying must trigger mocap_lost_hover and mocap_lost_land, enter LANDING within
~2.0 s of simulation time (the failsafe triggers at 1.5 s), and settle the drone cleanly to LANDED.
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

    def test_vicon_loss_lands_in_gazebo(self):
        p = self.p
        assert p.wait_for(
            lambda: self.st() is not None and self.st().state == TelloStatus.LANDED
            and self.st().mocap_rate >= 90.0,
            45.0,
        ), self.st()

        self.streaming.set()
        res = p.call(Trigger, "/tello/takeoff", Trigger.Request(), timeout=10.0)
        assert res.success, res.message
        assert p.wait_for(lambda: self.st().state == TelloStatus.FLYING, 20.0), self.st()

        t0_wall = time.monotonic()
        t0_sim = stamp_to_seconds(self.st().header.stamp)
        pause_res = p.call(SetBool, "/mocap_sim/pause", SetBool.Request(data=True), timeout=10.0)
        assert pause_res.success, pause_res.message

        assert p.wait_for(lambda: self.event_after("mocap_lost_hover", t0_wall) is not None, 15.0)
        assert p.wait_for(lambda: self.event_after("mocap_lost_land", t0_wall) is not None, 15.0)
        assert p.wait_for(lambda: self.first_status_after(TelloStatus.LANDING, t0_wall) is not None, 15.0)

        landing_status = self.first_status_after(TelloStatus.LANDING, t0_wall)
        dt_sim = stamp_to_seconds(landing_status.header.stamp) - t0_sim
        print(f"sim Vicon-loss -> LANDING elapsed sim time: {dt_sim:.3f} s")
        assert 1.3 <= dt_sim <= 2.0, f"expected LANDING within ~2.0 s sim time (rule at 1.5 s), got {dt_sim:.3f} s"

        assert p.wait_for(lambda: self.st().state == TelloStatus.LANDED, 30.0), self.st()
