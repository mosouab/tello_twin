"""Tests for hardware bring-up tools (spec 11.2): bench check against FakeTelloUDP and netcheck."""
import socket

import pytest
import yaml

from tello_core.sdk import parse_state
from tello_driver.bench import check_network, main
from tello_driver.fake_tello_udp import FakeTelloUDP, FakeTelloUDPConfig


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_bench_runs_against_fake_udp_and_never_takes_off(tmp_path):
    sp = _free_udp_port()
    cap = tmp_path / "raw_states.txt"
    out = tmp_path / "bench_report.yaml"
    with FakeTelloUDP(FakeTelloUDPConfig(state_port=sp, state_rate=20.0, serial="BENCH_SN")) as srv:
        rc = main(["bench", "--tello-ip", "127.0.0.1", "--local-ip", "127.0.0.1",
                   "--state-bind-ip", "127.0.0.1", "--cmd-port", str(srv.cmd_port),
                   "--state-port", str(sp), "--rate", "50", "--duration", "1.0",
                   "--capture", str(cap), "--out", str(out)])
        assert rc == 0
        assert not any(cmd == "takeoff" for _, cmd in srv.commands)
        assert len(srv.rc_log) >= 35
    rep = yaml.safe_load(out.read_text())
    assert rep["serial"] == "BENCH_SN" and rep["responsive"] is True
    assert rep["telemetry_count"] >= 10 and rep["telemetry_rate_hz"] == pytest.approx(20.0, rel=0.3)
    lines = [ln for ln in cap.read_text().splitlines() if ln.strip()]
    assert len(lines) == rep["telemetry_count"]
    assert parse_state(lines[0]).battery == 100.0


def test_netcheck_detects_wired_subnet_clash_and_missing_profile(tmp_path):
    prof = tmp_path / "fastdds.xml"
    prof.write_text("<profiles/>")
    ok = check_network(
        interfaces=[("lo", "127.0.0.1/8"), ("enp0s20", "192.168.1.10/24"), ("wlx_dongle", "192.168.10.2/24")],
        env={"FASTRTPS_DEFAULT_PROFILES_FILE": str(prof), "ROS_DOMAIN_ID": "42"})
    assert ok["ok"] is True and ok["conflicts"] == [] and ok["warnings"] == []

    clash = check_network(
        interfaces=[("enp0s20", "192.168.10.50/24"), ("wlx_dongle", "192.168.10.2/24")],
        env={"FASTRTPS_DEFAULT_PROFILES_FILE": str(tmp_path / "missing.xml")})
    assert clash["ok"] is False
    assert any("enp0s20" in c for c in clash["conflicts"])
    assert any("does not exist" in c for c in clash["conflicts"])
