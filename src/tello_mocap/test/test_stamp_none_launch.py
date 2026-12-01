"""Launch test: a Vicon source with unusable stamps (mocap_sim stamp_mode none) can still be flown.

The adapter's tracker differences arrival times, so /tello/mocap/odom keeps flowing at full rate, the status
shows a fresh Vicon at the required rate, takeoff is accepted, and /diagnostics reports stamps_usable False."""
import unittest
from pathlib import Path

import launch
import launch_ros.actions
import launch_testing.actions
import pytest
from diagnostic_msgs.msg import DiagnosticArray
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger
from tello_interfaces.msg import TelloStatus

from tello_driver.testing import Probe, isolate_domain

isolate_domain()

LAB = str(Path(__file__).parent / "data" / "lab_test.yaml")


@pytest.mark.launch_test
def generate_test_description():
    params = [{"lab_file": LAB}]
    nodes = [launch_ros.actions.Node(package="tello_driver", executable="tello_node", name="tello_node",
                                     parameters=[{"lab_file": LAB, "backend": "fake"}]),
             launch_ros.actions.Node(package="tello_mocap", executable="mocap_sim", name="mocap_sim",
                                     parameters=[{"lab_file": LAB, "stamp_mode": "none"}]),
             launch_ros.actions.Node(package="tello_mocap", executable="mocap_adapter", name="mocap_adapter",
                                     parameters=params)]
    return launch.LaunchDescription([*nodes, launch_testing.actions.ReadyToTest()])


class TestUnusableStamps(unittest.TestCase):
    def setUp(self):
        self.p = Probe([(TelloStatus, "/tello/status", 10), (DiagnosticArray, "/diagnostics", 10),
                        (Odometry, "/tello/mocap/odom", 50)])

    def tearDown(self):
        self.p.close()

    def test_flyable_with_zero_stamps(self):
        p = self.p
        status = lambda: p.last("/tello/status")   # noqa: E731
        assert p.wait_for(lambda: status() is not None and status().state == TelloStatus.LANDED
                          and status().mocap_rate >= 90.0 and status().mocap_age < 0.05, 15.0)
        assert p.wait_for(lambda: len(p.all("/tello/mocap/odom")) > 50, 5.0)
        odom = p.all("/tello/mocap/odom")
        assert len(odom) > 50 and all(m.header.stamp.sec == 0 and m.header.stamp.nanosec == 0 for m in odom)
        assert p.wait_for(lambda: p.last("/diagnostics") is not None, 3.0)
        values = {kv.key: kv.value for kv in p.last("/diagnostics").status[0].values}
        assert values["stamps_usable"] == "False" and int(values["accepted"]) > 50
        res = p.call(Trigger, "/tello/takeoff", Trigger.Request())
        assert res.success, res.message
        assert p.wait_for(lambda: status().state == TelloStatus.FLYING, 8.0)
