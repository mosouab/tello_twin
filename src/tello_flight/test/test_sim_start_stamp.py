"""Unit tests for FlightRunner lazy start_stamp under use_sim_time (Plan 5 Task 1)."""
from __future__ import annotations

from pathlib import Path

import pytest
import rclpy
import yaml
from builtin_interfaces.msg import Time as TimeMsg
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from rclpy.time import Time
from std_msgs.msg import String
from tello_interfaces.msg import TelloEvent, TelloStatus

from tello_core.flight_state import FlightState
from tello_driver.testing import isolate_domain
from tello_flight.flight_runner import FlightRunner
from tello_flight.records import now_iso

isolate_domain()

LAB = str(Path(__file__).parent / "data" / "lab_test.yaml")
PLAN = str(Path(__file__).parents[1] / "plans" / "fake_short.yaml")


class _FakeClock:
    def __init__(self, ns: int = 0) -> None:
        self.ns = ns

    def now(self) -> Time:
        return Time(nanoseconds=self.ns)


def _event(kind: str, stamp_s: float, detail: str = "") -> TelloEvent:
    sec = int(stamp_s)
    nanosec = int(round((stamp_s - sec) * 1e9))
    msg = TelloEvent(type=kind, detail=detail)
    msg.header.stamp = TimeMsg(sec=sec, nanosec=nanosec)
    return msg


def _make_runner(tmp_path: Path, use_sim_time: bool = True) -> tuple[FlightRunner, Path]:
    flight_dir = tmp_path / "s1" / "s1_01_sim"
    overrides = [
        Parameter("use_sim_time", value=use_sim_time),
        Parameter("plan_file", value=PLAN),
        Parameter("lab_file", value=LAB),
        Parameter("flight_dir", value=str(flight_dir)),
        Parameter("flight_id", value="s1_01_sim"),
        Parameter("session", value="s1"),
        Parameter("backend", value="sim"),
    ]
    node = FlightRunner(parameter_overrides=overrides)
    return node, flight_dir / "flight.yaml"


@pytest.fixture
def ros_ctx():
    rclpy.init()
    try:
        yield
    finally:
        rclpy.try_shutdown()


def test_lazy_start_stamp_waits_for_nonzero_clock_and_filters_latched_history(ros_ctx, tmp_path, monkeypatch):
    node, flight_yaml = _make_runner(tmp_path, use_sim_time=True)
    try:
        # Before /clock arrives: t_node_start is None and flight.yaml records start_stamp: null.
        assert node.t_node_start is None
        rec0 = yaml.safe_load(flight_yaml.read_text())
        assert rec0["start_stamp"] is None

        # Latched history arriving while clock is still 0 must be ignored; ticking while clock == 0 must not
        # poison RunnerCore._t_start with 0.0 (otherwise a sim clock starting at e.g. 50 s would immediately
        # trip ready_timeout!).
        node._tick()
        assert node.t_node_start is None
        assert node.core._t_start is None
        assert not node.done
        node._on_event(_event("mocap_lost_hover", 5.0))
        assert node.t_node_start is None
        assert dict(node.core.event_counts) == {}

        # Clock advances to 50.5 s (> ready_timeout); _tick() captures start_stamp and rewrites flight.yaml
        # without tripping ready_timeout.
        clock = _FakeClock(50_500_000_000)
        monkeypatch.setattr(node, "get_clock", lambda: clock)
        node._tick()
        assert node.t_node_start == 50_500_000_000
        assert not node.done
        assert node.core._t_start == pytest.approx(50.5)
        rec1 = yaml.safe_load(flight_yaml.read_text())
        assert rec1["start_stamp"] == pytest.approx(50.5)

        # Latched event stamped before start_stamp is still ignored.
        node._on_event(_event("watchdog_hover", 50.49))
        assert dict(node.core.event_counts) == {}

        # Events stamped at or after start_stamp are counted (except own echoed events).
        node._on_event(_event("volume_predicted", 50.50))
        node._on_event(_event("battery_land", 51.0))
        node._on_event(_event("segment_truncated", 51.1, detail="s1_01_sim"))
        assert dict(node.core.event_counts) == {"volume_predicted": 1, "battery_land": 1}

        # Further clock advancement does NOT move start_stamp.
        clock.ns = 55_000_000_000
        node._tick()
        assert node.t_node_start == 50_500_000_000
    finally:
        node.destroy_node()


def test_lazy_start_stamp_captured_by_on_status_and_on_event(ros_ctx, tmp_path, monkeypatch):
    # Case 1: captured by _on_status
    node1, yaml1 = _make_runner(tmp_path / "case1", use_sim_time=True)
    try:
        assert node1.t_node_start is None
        clock = _FakeClock(7_000_000_000)
        monkeypatch.setattr(node1, "get_clock", lambda: clock)
        st = TelloStatus(state=int(FlightState.LANDED), hold=False, recording=True,
                         battery=100.0, mocap_age=0.01, mocap_rate=100.0)
        node1._on_status(st)
        assert node1.t_node_start == 7_000_000_000
        assert yaml.safe_load(yaml1.read_text())["start_stamp"] == pytest.approx(7.0)
    finally:
        node1.destroy_node()

    # Case 2: captured by _on_event (old event ignored, current event counted)
    node2, yaml2 = _make_runner(tmp_path / "case2", use_sim_time=True)
    try:
        assert node2.t_node_start is None
        clock = _FakeClock(9_000_000_000)
        monkeypatch.setattr(node2, "get_clock", lambda: clock)
        node2._on_event(_event("watchdog_hover", 4.0))
        assert node2.t_node_start == 9_000_000_000
        assert yaml.safe_load(yaml2.read_text())["start_stamp"] == pytest.approx(9.0)
        assert dict(node2.core.event_counts) == {}

        node2._on_event(_event("mocap_lost_hover", 9.0))
        assert dict(node2.core.event_counts) == {"mocap_lost_hover": 1}
    finally:
        node2.destroy_node()


def test_wall_clock_sets_start_stamp_immediately(ros_ctx, tmp_path):
    node, flight_yaml = _make_runner(tmp_path, use_sim_time=False)
    try:
        assert node.t_node_start is not None and node.t_node_start > 0
        rec = yaml.safe_load(flight_yaml.read_text())
        assert rec["start_stamp"] is not None and rec["start_stamp"] > 0
    finally:
        node.destroy_node()


def test_pre_clock_odom_does_not_poison_pose_timestamp(ros_ctx, tmp_path, monkeypatch):
    node, flight_yaml = _make_runner(tmp_path, use_sim_time=True)
    try:
        odom = Odometry()
        odom.pose.pose.orientation.w = 1.0
        node._on_odom(odom)
        assert node.t_node_start is None
        assert node.core._t_pose is None

        clock = _FakeClock(15_000_000_000)
        monkeypatch.setattr(node, "get_clock", lambda: clock)
        node._on_odom(odom)
        assert node.t_node_start == 15_000_000_000
        assert node.core._t_pose == pytest.approx(15.0)
        assert yaml.safe_load(flight_yaml.read_text())["start_stamp"] == pytest.approx(15.0)
    finally:
        node.destroy_node()


def test_pre_clock_provenance_mismatch_finalizes_without_clock(ros_ctx, tmp_path):
    node, flight_yaml = _make_runner(tmp_path, use_sim_time=True)
    try:
        assert node.t_node_start is None
        node._on_info(String(data=yaml.safe_dump({"backend": "fake", "lab_sha256": node.lab.sha256})))
        assert node.done is True
        assert node.core.result == "aborted:provenance_mismatch"
        rec = yaml.safe_load(flight_yaml.read_text())
        assert rec["result"] == "aborted:provenance_mismatch"
        assert rec["ended"] is not None
        assert rec["start_stamp"] is None
        assert rec["events"].get("provenance_mismatch") == 1
    finally:
        node.destroy_node()


def test_interrupt_before_clock_starts_writes_clean_flight_yaml(ros_ctx, tmp_path):
    node, flight_yaml = _make_runner(tmp_path, use_sim_time=True)
    try:
        assert node.t_node_start is None
        node.core.interrupt(node.mono(), "interrupted")
        node._write_flight(ended=now_iso())
        rec = yaml.safe_load(flight_yaml.read_text())
        assert rec["result"] == "aborted:interrupted"
        assert rec["ended"] is not None
        assert rec["start_stamp"] is None
    finally:
        node.destroy_node()
