"""Launch test (spec 11.1): tello_node with backend:=sdk talking to FakeTelloUDP over loopback UDP.

Verifies:
1. Connection, /tello/info provenance (backend, serial, lab_sha256), telemetry, takeoff, 50 Hz rc, land.
2. Telemetry dropout -> link_lost -> DISCONNECTED (no rc keepalives sent) -> airborne reconnect enters LANDING
   (never LANDED) and resends land even when the first UDP land packet was lost.
"""
import socket
import threading
import time
import unittest
from pathlib import Path

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import pytest
import yaml
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tello_interfaces.msg import TelloEvent, TelloStatus, TelloTelemetry

from tello_core.lab import load_lab
from tello_driver.fake_tello_udp import FakeTelloUDP, FakeTelloUDPConfig
from tello_driver.testing import LATCHED, Probe, isolate_domain

isolate_domain()

LAB = str(Path(__file__).parent / "data" / "lab_test.yaml")


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


STATE_PORT = _free_udp_port()
SRV = FakeTelloUDP(FakeTelloUDPConfig(
    host="127.0.0.1", cmd_port=0, state_port=STATE_PORT, state_rate=20.0,
    serial="TELLO_LAUNCH_1", sdk_version="20", takeoff_reply_delay=0.1, land_reply_delay=0.1))


@pytest.mark.launch_test
def generate_test_description():
    SRV.start()
    node = launch_ros.actions.Node(
        package="tello_driver", executable="tello_node", name="tello_node", output="screen",
        parameters=[{
            "lab_file": LAB, "backend": "sdk",
            "sdk_tello_ip": "127.0.0.1", "sdk_cmd_port": SRV.cmd_port,
            "sdk_state_port": STATE_PORT, "sdk_local_ip": "127.0.0.1",
            "sdk_state_bind_ip": "127.0.0.1", "sdk_connect_timeout": 0.5,
        }])
    return launch.LaunchDescription([node, launch_testing.actions.ReadyToTest()])


class TestSdkNode(unittest.TestCase):
    def setUp(self):
        self.probe = Probe([
            (TelloStatus, "/tello/status", 10), (TelloTelemetry, "/tello/telemetry", 10),
            (String, "/tello/telemetry_raw", 10), (TwistStamped, "/tello/cmd_sent", 10),
            (TelloEvent, "/tello/events", LATCHED), (String, "/tello/info", LATCHED)])
        self.pub_odom = self.probe.node.create_publisher(Odometry, "/tello/mocap/odom", qos_profile_sensor_data)
        self.pub_cmd = self.probe.node.create_publisher(TwistStamped, "/tello/cmd", 10)
        self._stop_odom = threading.Event()
        self._z = 0.0
        self._odom_thread = threading.Thread(target=self._stream_odom, daemon=True)
        self._odom_thread.start()

    def tearDown(self):
        self._stop_odom.set()
        self._odom_thread.join(timeout=1.0)
        SRV.resume_telemetry()
        self.probe.close()

    def _stream_odom(self):
        while not self._stop_odom.is_set():
            m = Odometry()
            m.header.stamp = self.probe.node.get_clock().now().to_msg()
            m.header.frame_id = "arena"
            m.pose.pose.position.z = float(self._z)
            m.pose.pose.orientation.w = 1.0
            self.pub_odom.publish(m)
            time.sleep(0.01)

    def _send_cmd(self, x: float = 0.0, yaw: float = 0.0):
        m = TwistStamped()
        m.header.stamp = self.probe.node.get_clock().now().to_msg()
        m.twist.linear.x = x
        m.twist.angular.z = yaw
        self.pub_cmd.publish(m)

    def test_01_connect_takeoff_rc_and_land(self):
        p = self.probe
        assert p.wait_for(lambda: p.last("/tello/status") is not None
                          and p.last("/tello/status").state == TelloStatus.LANDED
                          and p.last("/tello/status").mocap_rate >= 90.0, 10.0)
        info = yaml.safe_load(p.last("/tello/info").data)
        assert info["backend"] == "sdk" and info["serial"] == "TELLO_LAUNCH_1"
        assert info["lab_sha256"] == load_lab(LAB).sha256
        assert p.count("/tello/telemetry_raw") >= 1

        res = p.call(Trigger, "/tello/takeoff", Trigger.Request())
        assert res.success, res.message
        self._z = 0.8
        assert p.wait_for(lambda: p.last("/tello/status").state == TelloStatus.FLYING, 5.0)

        n0 = len(SRV.rc_log)
        for _ in range(15):
            self._send_cmd(x=0.2, yaw=0.1)
            time.sleep(0.02)
        rc_tail = [rc for _, rc in SRV.rc_log[n0:]]
        assert len(rc_tail) >= 10 and (0, 20, 0, -10) in rc_tail

        res = p.call(Trigger, "/tello/land", Trigger.Request())
        assert res.success, res.message
        self._z = 0.0
        assert p.wait_for(lambda: p.last("/tello/status").state == TelloStatus.LANDED, 5.0)

    def test_02_dropout_and_airborne_reconnect_lands(self):
        p = self.probe
        assert p.wait_for(lambda: p.last("/tello/status") is not None
                          and p.last("/tello/status").state == TelloStatus.LANDED
                          and p.last("/tello/status").mocap_rate >= 90.0, 10.0)
        res = p.call(Trigger, "/tello/takeoff", Trigger.Request())
        assert res.success, res.message
        self._z = 0.8
        assert p.wait_for(lambda: p.last("/tello/status").state == TelloStatus.FLYING, 5.0)

        # Simulate the pre-disconnect UDP 'land' being lost over Wi-Fi while telemetry cuts out
        SRV.ignore_next_command("land", 1)
        SRV.pause_telemetry()
        assert p.wait_for(lambda: p.last("/tello/status").state == TelloStatus.DISCONNECTED, 5.0)
        assert any(e.type == "link_lost" for e in p.all("/tello/events"))

        # No rc keepalives may be transmitted while DISCONNECTED (preserves Tello's 15 s auto-land)
        time.sleep(0.15)
        n_disc = len(SRV.rc_log)
        time.sleep(0.25)
        assert len(SRV.rc_log) == n_disc

        # Resume telemetry while drone is still airborne: must enter LANDING (never LANDED) and resend land
        lands_before = sum(1 for _, c in SRV.commands if c == "land")
        SRV.resume_telemetry()
        assert p.wait_for(lambda: any(e.type == "reconnect_land" for e in p.all("/tello/events")), 5.0)
        assert p.wait_for(lambda: sum(1 for _, c in SRV.commands if c == "land") > lands_before, 5.0)
        self._z = 0.0
        assert p.wait_for(lambda: p.last("/tello/status").state == TelloStatus.LANDED, 5.0)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_stop_server(self):
        SRV.stop()
