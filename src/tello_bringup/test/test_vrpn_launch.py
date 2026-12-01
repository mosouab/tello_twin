"""Launch test: session.launch.py with mocap.source:=vrpn starts vrpn_mocap and routes /vrpn_mocap/<body>/pose
through mocap_adapter to /tello/mocap/pose and /tello/mocap/odom (spec 6.1)."""
import socket
import tempfile
import time
import unittest
from pathlib import Path

import launch
import launch_testing
import launch_testing.actions
import pytest
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from launch.launch_description_sources import PythonLaunchDescriptionSource
from nav_msgs.msg import Odometry

from tello_driver.fake_tello_udp import FakeTelloUDP, FakeTelloUDPConfig
from tello_driver.testing import Probe, isolate_domain

isolate_domain()

HERE = Path(__file__).parent
SHARE = Path(get_package_share_directory("tello_bringup"))
ROOT = Path(tempfile.mkdtemp(prefix="tello_vrpn_launch_"))
LAB_VRPN = ROOT / "lab_vrpn.yaml"


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


STATE_PORT = _free_udp_port()
SRV = FakeTelloUDP(FakeTelloUDPConfig(host="127.0.0.1", cmd_port=0, state_port=STATE_PORT, state_rate=10.0))


@pytest.mark.launch_test
def generate_test_description():
    SRV.start()
    data = yaml.safe_load((HERE / "data" / "lab_test.yaml").read_text())
    data["mocap"]["source"] = "vrpn"
    data["mocap"]["rigid_body"] = "tello_vrpn"
    data["mocap"]["vrpn_server"] = "127.0.0.1"
    data["mocap"]["vrpn_port"] = 3883
    LAB_VRPN.write_text(yaml.safe_dump(data, sort_keys=False))
    return launch.LaunchDescription([
        launch.actions.IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(SHARE / "launch" / "session.launch.py")),
            launch_arguments={
                "backend": "sdk", "session": "vrpn_test", "lab_file": str(LAB_VRPN),
                "console": "none", "dataset_root": str(ROOT),
                "tello_ip": "127.0.0.1", "local_ip": "127.0.0.1",
                "cmd_port": str(SRV.cmd_port), "state_port": str(STATE_PORT),
            }.items()),
        launch_testing.actions.ReadyToTest(),
    ])


class TestVrpnSession(unittest.TestCase):
    def test_vrpn_node_starts_and_adapter_subscribes_to_vrpn_topic(self):
        p = Probe([(PoseStamped, "/tello/mocap/pose", 10), (Odometry, "/tello/mocap/odom", 10)])
        pub = p.node.create_publisher(PoseStamped, "/vrpn_mocap/tello_vrpn/pose", 10)
        try:
            assert p.wait_for(lambda: any("vrpn_mocap_client_node" in n for n in p.node.get_node_names()), 10.0), \
                p.node.get_node_names()
            assert p.wait_for(lambda: pub.get_subscription_count() >= 2, 10.0)
            k = 0
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and p.count("/tello/mocap/odom") < 5:
                m = PoseStamped()
                m.header.stamp = p.node.get_clock().now().to_msg()
                m.header.frame_id = "arena"
                m.pose.position.x = 0.001 * k
                m.pose.position.z = 1.0
                m.pose.orientation.w = 1.0
                pub.publish(m)
                k += 1
                time.sleep(0.02)
            assert p.count("/tello/mocap/odom") >= 5
            assert p.last("/tello/mocap/pose").pose.position.z == pytest.approx(1.0)
        finally:
            p.close()


@launch_testing.post_shutdown_test()
class TestVrpnShutdown(unittest.TestCase):
    def test_stop_server(self):
        SRV.stop()
