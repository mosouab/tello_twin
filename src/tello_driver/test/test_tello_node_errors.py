"""Unit tests for TelloNode backend-error handling, cmd_sent gating, info provenance and airborne shutdown."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
import yaml
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger

from tello_core.flight_state import FlightState as FS
from tello_core.sdk import TelemetrySample
from tello_driver.backends.base import Backend, BackendError
from tello_driver.tello_node import TelloNode
from tello_driver.testing import isolate_domain

isolate_domain()

LAB = str(Path(__file__).parent / "data" / "lab_test.yaml")


class FaultyBackend(Backend):
    name = "fake"
    capabilities = frozenset({"telemetry"})

    def __init__(self):
        super().__init__()
        self.fail_send = False
        self.fail_takeoff = False
        self.fail_land = False
        self.calls: list[str] = []

    def connect(self) -> None:
        self.calls.append("connect")

    def close(self) -> None:
        self.calls.append("close")

    def send_sticks(self, rc) -> None:
        self.calls.append(f"rc:{rc}")
        if self.fail_send:
            raise BackendError("udp send failed")

    def takeoff(self) -> None:
        self.calls.append("takeoff")
        if self.fail_takeoff:
            raise BackendError("takeoff send failed")

    def land(self) -> None:
        self.calls.append("land")
        if self.fail_land:
            raise BackendError("land send failed")

    def emergency(self) -> None:
        self.calls.append("emergency")

    def info(self) -> dict:
        return {"backend": "fake", "serial": "FAULT01", "sdk": "fake"}


@pytest.fixture
def node_with_faulty_backend(monkeypatch):
    backend = FaultyBackend()
    monkeypatch.setattr("tello_driver.tello_node.make_backend", lambda name, mono, opts, node=None: backend)
    rclpy.init()
    node = TelloNode.__new__(TelloNode)
    # Use a parameter override so TelloNode loads LAB without launch
    orig_declare = TelloNode.declare_parameter

    def patched_declare(self, name, value=None, *a, **kw):
        if name == "lab_file":
            value = LAB
        return orig_declare(self, name, value, *a, **kw)

    monkeypatch.setattr(TelloNode, "declare_parameter", patched_declare)
    node.__init__()
    published_cmd = []
    published_events = []
    published_info = []
    node.pub_cmd_sent = SimpleNamespace(publish=published_cmd.append)
    orig_pub_ev = node._publish_event
    node._publish_event = lambda kind, detail: (published_events.append((kind, detail)), orig_pub_ev(kind, detail))
    yield node, backend, published_cmd, published_events
    node.destroy_node()
    rclpy.try_shutdown()


def test_failed_send_sticks_does_not_publish_cmd_sent(node_with_faulty_backend):
    node, backend, cmds, events = node_with_faulty_backend
    t = node.mono()
    node.core.on_telemetry(t, TelemetrySample(battery=80.0, height=0.0))
    # Healthy send publishes cmd_sent
    node._tick()
    assert len(cmds) == 1
    # Failed send must NOT publish cmd_sent and must raise backend_error
    backend.fail_send = True
    node._tick()
    assert len(cmds) == 1
    assert any(k == "backend_error" for k, _ in events)


def test_disconnected_skips_send_sticks_and_cmd_sent(node_with_faulty_backend):
    node, backend, cmds, _ = node_with_faulty_backend
    assert node.core.sm.state == FS.DISCONNECTED
    node._tick()
    assert cmds == []
    assert not any(c.startswith("rc:") for c in backend.calls)


def test_failed_takeoff_returns_false_and_exits_taking_off(node_with_faulty_backend):
    node, backend, _, events = node_with_faulty_backend
    t = node.mono()
    node.core.on_telemetry(t, TelemetrySample(battery=80.0, height=0.0))
    node.core.set_recording(True)
    for k in range(100):
        node.core.on_pose(t - 0.99 + k * 0.01, (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0))
    backend.fail_takeoff = True
    res = node._srv_takeoff(Trigger.Request(), Trigger.Response())
    assert res.success is False and "takeoff send failed" in res.message
    assert node.core.sm.state == FS.LANDED
    assert any(k == "backend_error" for k, _ in events)


def test_shutdown_while_airborne_lands_before_close(node_with_faulty_backend):
    node, backend, _, _ = node_with_faulty_backend
    t = node.mono()
    node.core.on_telemetry(t, TelemetrySample(battery=80.0, height=0.0))
    node.core.sm.state = FS.FLYING
    node.shutdown()
    assert "land" in backend.calls and "close" in backend.calls
    assert backend.calls.index("land") < backend.calls.index("close")


def test_info_contains_lab_sha256(node_with_faulty_backend):
    node, _, _, _ = node_with_faulty_backend
    info = node.info_dict()
    assert info["lab_sha256"] == node.lab.sha256 and info["backend"] == "fake"


def test_sim_time_clock_ready_gates_zero_clock(node_with_faulty_backend):
    node, _, cmds, events = node_with_faulty_backend
    sim_t = [0.0]
    node._use_sim_time = True
    node.mono = lambda: sim_t[0]

    cmd_msg = TwistStamped()
    cmd_msg.twist.linear.x = 0.2
    odom_msg = Odometry()
    odom_msg.pose.pose.orientation.w = 1.0
    tel_sample = TelemetrySample(battery=80.0, height=0.0)

    # At t == 0.0 under use_sim_time, _clock_ready() is False and all inputs/ticks are ignored.
    assert not node._clock_ready()
    node._on_cmd(cmd_msg)
    node._on_odom(odom_msg)
    node._on_telemetry(tel_sample)
    node._tick()
    assert node.core.sm.state == FS.DISCONNECTED
    assert node.core._t_tel is None
    assert node.core._t_pose is None
    assert node.core._t_cmd is None
    assert node._status is None
    assert cmds == []

    # Once /clock advances (> 0.0), inputs and ticks proceed cleanly with no spurious link_lost.
    sim_t[0] = 5.0
    assert node._clock_ready()
    node._on_telemetry(tel_sample)
    node._on_odom(odom_msg)
    node._on_cmd(cmd_msg)
    node._tick()
    assert node.core.sm.state == FS.LANDED
    assert node.core._t_tel == 5.0
    assert node.core._t_pose == 5.0
    assert node.core._t_cmd == 5.0
    assert node._status is not None
    assert len(cmds) == 1
    assert not any(k == "link_lost" for k, _ in events)
