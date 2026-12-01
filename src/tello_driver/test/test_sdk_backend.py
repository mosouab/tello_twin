"""Protocol tests for SdkBackend against FakeTelloUDP (spec 5.4 and 11.1)."""
import socket
import threading
import time

import pytest

from tello_driver.backends import BackendError, make_backend
from tello_driver.backends.sdk import SdkBackend, SdkBackendParams
from tello_driver.fake_tello_udp import FakeTelloUDP, FakeTelloUDPConfig


def free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_update(backend: SdkBackend, predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        backend.update()
        if predicate():
            return True
        time.sleep(0.01)
    backend.update()
    return bool(predicate())


def test_connect_retries_then_succeeds_and_queries_info():
    sp = free_udp_port()
    with FakeTelloUDP(FakeTelloUDPConfig(state_port=sp, drop_commands=2, serial="SN42", sdk_version="20")) as srv:
        b = SdkBackend(time.monotonic, SdkBackendParams(
            tello_ip="127.0.0.1", cmd_port=srv.cmd_port, state_port=sp,
            local_ip="127.0.0.1", state_bind_ip="127.0.0.1",
            connect_retries=3, connect_timeout=0.15, query_timeout=0.3))
        b.connect()
        try:
            assert b.info() == {"backend": "sdk", "serial": "SN42", "sdk": "20"}
            assert b.initial_battery == 100.0
            assert b.query("battery?", timeout=0.3) == "100"
        finally:
            b.close()


def test_connect_fails_after_exhausting_retries():
    sp = free_udp_port()
    with FakeTelloUDP(FakeTelloUDPConfig(state_port=sp, drop_commands=5)) as srv:
        b = SdkBackend(time.monotonic, SdkBackendParams(
            tello_ip="127.0.0.1", cmd_port=srv.cmd_port, state_port=sp,
            local_ip="127.0.0.1", state_bind_ip="127.0.0.1",
            connect_retries=3, connect_timeout=0.08))
        with pytest.raises(BackendError):
            b.connect()
        # Closed cleanly after failed connect
        with pytest.raises(BackendError):
            b.send_sticks((0, 0, 0, 0))


def test_rc_stream_takeoff_land_telemetry_and_executor_thread_handoff():
    sp = free_udp_port()
    main_tid = threading.get_ident()
    with FakeTelloUDP(FakeTelloUDPConfig(state_port=sp, state_rate=20.0)) as srv:
        b = make_backend("sdk", time.monotonic, {
            "tello_ip": "127.0.0.1", "cmd_port": srv.cmd_port, "state_port": sp,
            "local_ip": "127.0.0.1", "state_bind_ip": "127.0.0.1",
            "connect_timeout": 0.2, "cmd_timeout": 1.0})
        events, tel, tids = [], [], set()
        b.on_event = lambda k, d: (events.append((k, d)), tids.add(threading.get_ident()))
        b.on_telemetry = lambda s: (tel.append(s), tids.add(threading.get_ident()))
        b.connect()
        try:
            # Receiver threads must NOT call callbacks before update()
            time.sleep(0.15)
            assert tel == [] and events == []
            assert wait_update(b, lambda: len(tel) >= 2 and ("connected", "") in events)
            assert tids == {main_tid}
            assert tel[-1].battery == 100.0 and "bat:100" in tel[-1].raw

            # 50 Hz rc stream
            t0 = time.monotonic()
            for k in range(25):
                b.send_sticks((0, 20, 0, -10))
                time.sleep(0.02)
            assert len(srv.rc_log) >= 20
            assert all(rc == (0, 20, 0, -10) for _, rc in srv.rc_log)
            assert time.monotonic() - t0 >= 0.4

            # Non-blocking takeoff and land
            b.takeoff()
            assert wait_update(b, lambda: ("takeoff_done", "") in events)
            b.land()
            assert wait_update(b, lambda: ("land_done", "") in events)
            assert tids == {main_tid}
        finally:
            b.close()
        b.close()                                               # idempotent
        with pytest.raises(BackendError):
            b.send_sticks((0, 0, 0, 0))


def test_lost_takeoff_reply_emits_timeout_error_event():
    sp = free_udp_port()
    with FakeTelloUDP(FakeTelloUDPConfig(state_port=sp, drop_replies={"takeoff"})) as srv:
        b = SdkBackend(time.monotonic, SdkBackendParams(
            tello_ip="127.0.0.1", cmd_port=srv.cmd_port, state_port=sp,
            local_ip="127.0.0.1", state_bind_ip="127.0.0.1",
            connect_timeout=0.2, cmd_timeout=0.2))
        events = []
        b.on_event = lambda k, d: events.append((k, d))
        b.connect()
        try:
            b.takeoff()
            assert wait_update(b, lambda: any(k == "error" and "takeoff timeout" in d for k, d in events), timeout=1.0)
        finally:
            b.close()


def test_sdk_error_reply_and_emergency():
    sp = free_udp_port()
    with FakeTelloUDP(FakeTelloUDPConfig(state_port=sp, error_replies={"takeoff": "error low battery"})) as srv:
        b = SdkBackend(time.monotonic, SdkBackendParams(
            tello_ip="127.0.0.1", cmd_port=srv.cmd_port, state_port=sp,
            local_ip="127.0.0.1", state_bind_ip="127.0.0.1",
            connect_timeout=0.2, cmd_timeout=1.0))
        events = []
        b.on_event = lambda k, d: events.append((k, d))
        b.connect()
        try:
            b.takeoff()
            assert wait_update(b, lambda: any(k == "error" and "error low battery" in d for k, d in events))
            b.emergency()
            assert wait_update(b, lambda: any(cmd == "emergency" for _, cmd in srv.commands), timeout=0.5)
        finally:
            b.close()
