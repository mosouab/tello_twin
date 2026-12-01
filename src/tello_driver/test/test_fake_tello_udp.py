"""Protocol tests for fake_tello_udp (spec 11.1): UDP command/reply handling, state stream and fault injection."""
import socket
import time

from tello_core.sdk import parse_state
from tello_driver.fake_tello_udp import FakeTelloUDP, FakeTelloUDPConfig


def udp_send_recv(sock: socket.socket, addr, cmd: str, timeout: float = 0.5) -> str | None:
    sock.settimeout(timeout)
    sock.sendto(cmd.encode("ascii"), addr)
    try:
        data, _ = sock.recvfrom(1024)
        return data.decode("ascii", errors="replace").strip()
    except socket.timeout:
        return None


def test_command_queries_rc_and_telemetry():
    state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    state_sock.bind(("127.0.0.1", 0))
    state_port = state_sock.getsockname()[1]
    cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cmd_sock.bind(("127.0.0.1", 0))
    try:
        cfg = FakeTelloUDPConfig(state_port=state_port, state_rate=20.0, serial="SN_TEST_1", sdk_version="20")
        with FakeTelloUDP(cfg) as srv:
            addr = ("127.0.0.1", srv.cmd_port)
            assert udp_send_recv(cmd_sock, addr, "command") == "ok"
            assert udp_send_recv(cmd_sock, addr, "sn?") == "SN_TEST_1"
            assert udp_send_recv(cmd_sock, addr, "sdk?") == "20"
            assert int(udp_send_recv(cmd_sock, addr, "battery?")) == 100
            # rc sends no reply and is logged
            assert udp_send_recv(cmd_sock, addr, "rc 0 20 0 -10", timeout=0.1) is None
            assert srv.rc_log and srv.rc_log[-1][1] == (0, 20, 0, -10)
            # telemetry packets arrive on state_port
            state_sock.settimeout(0.5)
            pkt, _ = state_sock.recvfrom(1024)
            sample = parse_state(pkt.decode("ascii"))
            assert sample.battery == 100.0 and sample.height == 0.0
            # takeoff / land / emergency
            assert udp_send_recv(cmd_sock, addr, "takeoff", timeout=1.0) == "ok"
            assert udp_send_recv(cmd_sock, addr, "land", timeout=1.0) == "ok"
            assert udp_send_recv(cmd_sock, addr, "emergency", timeout=0.5) == "ok"
    finally:
        cmd_sock.close()
        state_sock.close()


def test_fault_injection_drops_errors_and_telemetry_pause():
    state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    state_sock.bind(("127.0.0.1", 0))
    state_port = state_sock.getsockname()[1]
    cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cmd_sock.bind(("127.0.0.1", 0))
    try:
        cfg = FakeTelloUDPConfig(
            state_port=state_port, state_rate=20.0, drop_commands=2,
            drop_replies={"land"}, error_replies={"takeoff": "error low battery"})
        with FakeTelloUDP(cfg) as srv:
            addr = ("127.0.0.1", srv.cmd_port)
            assert udp_send_recv(cmd_sock, addr, "command", timeout=0.1) is None
            assert udp_send_recv(cmd_sock, addr, "command", timeout=0.1) is None
            assert udp_send_recv(cmd_sock, addr, "command", timeout=0.5) == "ok"
            assert udp_send_recv(cmd_sock, addr, "takeoff", timeout=0.5) == "error low battery"
            assert udp_send_recv(cmd_sock, addr, "land", timeout=0.15) is None
            # Pause telemetry and drain queued packets
            srv.pause_telemetry()
            time.sleep(0.1)
            state_sock.settimeout(0.05)
            while True:
                try:
                    state_sock.recvfrom(1024)
                except socket.timeout:
                    break
            state_sock.settimeout(0.2)
            try:
                state_sock.recvfrom(1024)
                assert False, "expected telemetry to stay paused"
            except socket.timeout:
                pass
            srv.resume_telemetry()
            state_sock.settimeout(0.5)
            pkt, _ = state_sock.recvfrom(1024)
            assert parse_state(pkt.decode("ascii")).battery == 100.0
    finally:
        cmd_sock.close()
        state_sock.close()
