"""Real Tello SDK text-protocol backend over UDP (spec sections 2.2 and 5.4).

- Binds command socket to `(local_ip, local_cmd_port)` (set `local_ip` to the USB Wi-Fi dongle IP on real
  flights so traffic stays on the Tello link regardless of the default route).
- Binds state socket to `(state_bind_ip, state_port)` (default `0.0.0.0:8890`).
- `connect()` sends `command` up to `connect_retries` times (`connect_timeout` s apart) until `ok`, then
  queries `sn?`, `sdk?`, and `battery?`.
- Thread safety (Plan 2 carry-over): background UDP receiver threads never call `on_telemetry` or `on_event`
  directly. They enqueue parsed samples and events into thread-safe queues; `update()` drains both queues on
  the ROS executor thread and enforces the `cmd_timeout` deadline on pending takeoff/land commands.
"""
from __future__ import annotations

import queue
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable

from tello_core.sdk import TelemetrySample, classify_reply, format_rc, parse_battery_reply, parse_state

from .base import Backend, BackendError


@dataclass(frozen=True)
class SdkBackendParams:
    tello_ip: str = "192.168.10.1"
    cmd_port: int = 8889
    state_port: int = 8890
    local_ip: str = "0.0.0.0"
    local_cmd_port: int = 0
    state_bind_ip: str = "0.0.0.0"
    connect_retries: int = 3
    connect_timeout: float = 1.0
    query_timeout: float = 1.0
    cmd_timeout: float = 20.0

    def __post_init__(self) -> None:
        if self.connect_retries < 1:
            raise ValueError("SdkBackendParams.connect_retries must be >= 1")
        for name in ("connect_timeout", "query_timeout", "cmd_timeout"):
            if getattr(self, name) <= 0:
                raise ValueError(f"SdkBackendParams.{name} must be > 0")


class SdkBackend(Backend):
    name = "sdk"
    capabilities = frozenset({"telemetry"})

    def __init__(self, clock: Callable[[], float], params: SdkBackendParams = SdkBackendParams()):
        super().__init__()
        self.clock = clock
        self.prm = params
        self._addr = (params.tello_ip, params.cmd_port)
        self._cmd_sock: socket.socket | None = None
        self._state_sock: socket.socket | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._pending: tuple[str, float] | None = None          # (action, deadline_monotonic)
        self._query_waiter: queue.Queue[str] | None = None
        self._tel_q: queue.SimpleQueue[TelemetrySample] = queue.SimpleQueue()
        self._evt_q: queue.SimpleQueue[tuple[str, str]] = queue.SimpleQueue()
        self._cmd_thread: threading.Thread | None = None
        self._state_thread: threading.Thread | None = None
        self._serial = "unknown"
        self._sdk = "unknown"
        self.initial_battery: float | None = None
        self.bound_state_port: int = params.state_port

    # ---------------------------------------------------------------- lifecycle
    def _sync_command(self, cmd: str, timeout: float) -> str | None:
        """Send one command and wait for a single reply before receiver threads start."""
        assert self._cmd_sock is not None
        self._cmd_sock.settimeout(timeout)
        self._cmd_sock.sendto(cmd.encode("ascii"), self._addr)
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None
            self._cmd_sock.settimeout(rem)
            try:
                data, _ = self._cmd_sock.recvfrom(2048)
            except socket.timeout:
                return None
            text = data.decode("ascii", errors="replace").strip()
            if text:
                return text

    def connect(self) -> None:
        self._stop.clear()
        try:
            self._state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._state_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._state_sock.bind((self.prm.state_bind_ip, self.prm.state_port))
            self._state_sock.settimeout(0.05)
            self.bound_state_port = int(self._state_sock.getsockname()[1])

            self._cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._cmd_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._cmd_sock.bind((self.prm.local_ip, self.prm.local_cmd_port))

            connected = False
            last_reply = ""
            for _ in range(self.prm.connect_retries):
                reply = self._sync_command("command", self.prm.connect_timeout)
                if reply is not None:
                    kind, detail = classify_reply(reply)
                    last_reply = detail
                    if kind == "ok":
                        connected = True
                        break
            if not connected:
                raise BackendError(
                    f"Tello at {self.prm.tello_ip}:{self.prm.cmd_port} did not acknowledge 'command' "
                    f"after {self.prm.connect_retries} attempts (last reply: {last_reply or 'none'})")

            for qcmd, attr in (("sn?", "_serial"), ("sdk?", "_sdk")):
                rep = self._sync_command(qcmd, self.prm.query_timeout)
                if rep is not None:
                    kind, val = classify_reply(rep)
                    if kind == "value" and val:
                        setattr(self, attr, val)
            bat = self._sync_command("battery?", self.prm.query_timeout)
            if bat is not None:
                self.initial_battery = parse_battery_reply(bat)

            self._cmd_sock.settimeout(0.05)
            self._cmd_thread = threading.Thread(target=self._cmd_loop, name="tello_sdk_cmd", daemon=True)
            self._state_thread = threading.Thread(target=self._state_loop, name="tello_sdk_state", daemon=True)
            self._cmd_thread.start()
            self._state_thread.start()
            self._evt_q.put(("connected", ""))
        except Exception as e:
            self.close()
            if isinstance(e, BackendError):
                raise
            raise BackendError(f"sdk connect failed: {e}") from e

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            self._pending = None
            waiter = self._query_waiter
            self._query_waiter = None
        if waiter is not None:
            try:
                waiter.put_nowait("")
            except queue.Full:
                pass
        for s in (self._cmd_sock, self._state_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        for th in (self._cmd_thread, self._state_thread):
            if th is not None and th.is_alive():
                th.join(timeout=1.0)
        self._cmd_sock = self._state_sock = None
        self._cmd_thread = self._state_thread = None

    # ---------------------------------------------------------------- commands
    def _send_raw(self, text: str) -> None:
        sock = self._cmd_sock
        if sock is None or self._stop.is_set():
            raise BackendError("sdk backend not connected")
        try:
            sock.sendto(text.encode("ascii"), self._addr)
        except OSError as e:
            raise BackendError(f"UDP send '{text}' failed: {e}") from e

    def send_sticks(self, rc: tuple[int, int, int, int]) -> None:
        try:
            cmd = format_rc(rc)
        except ValueError as e:
            raise BackendError(str(e)) from e
        self._send_raw(cmd)

    def _start_action(self, action: str) -> None:
        with self._lock:
            self._pending = (action, self.clock() + self.prm.cmd_timeout)
        try:
            self._send_raw(action)
        except BackendError:
            with self._lock:
                if self._pending and self._pending[0] == action:
                    self._pending = None
            raise

    def takeoff(self) -> None:
        self._start_action("takeoff")

    def land(self) -> None:
        self._start_action("land")

    def emergency(self) -> None:
        with self._lock:
            self._pending = None
        self._send_raw("emergency")

    def query(self, cmd: str, timeout: float | None = None) -> str | None:
        """Send a read query (e.g. 'battery?') while receiver threads are running and wait for its reply."""
        waiter: queue.Queue[str] = queue.Queue(maxsize=1)
        with self._lock:
            self._query_waiter = waiter
        try:
            self._send_raw(cmd)
            try:
                reply = waiter.get(timeout=self.prm.query_timeout if timeout is None else timeout)
                return reply or None
            except queue.Empty:
                return None
        finally:
            with self._lock:
                if self._query_waiter is waiter:
                    self._query_waiter = None

    # ---------------------------------------------------------------- background receivers
    def _cmd_loop(self) -> None:
        while not self._stop.is_set() and self._cmd_sock is not None:
            try:
                data, _ = self._cmd_sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            text = data.decode("ascii", errors="replace").strip()
            kind, detail = classify_reply(text)
            if kind == "empty":
                continue
            with self._lock:
                if self._query_waiter is not None:
                    w = self._query_waiter
                    self._query_waiter = None
                    try:
                        w.put_nowait(detail)
                    except queue.Full:
                        pass
                    continue
                pending = self._pending
                if pending is not None and kind in ("ok", "error"):
                    action = pending[0]
                    self._pending = None
                    if kind == "ok":
                        self._evt_q.put((f"{action}_done", ""))
                    else:
                        self._evt_q.put(("error", f"{action}: {detail}"))
                    continue
            self._evt_q.put(("reply", detail))

    def _state_loop(self) -> None:
        while not self._stop.is_set() and self._state_sock is not None:
            try:
                data, _ = self._state_sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            text = data.decode("ascii", errors="replace")
            if text.strip():
                self._tel_q.put(parse_state(text))

    # ---------------------------------------------------------------- executor-thread pump
    def update(self) -> None:
        while True:
            try:
                sample = self._tel_q.get_nowait()
            except queue.Empty:
                break
            self.on_telemetry(sample)
        while True:
            try:
                kind, detail = self._evt_q.get_nowait()
            except queue.Empty:
                break
            self.on_event(kind, detail)
        expired: str | None = None
        now = self.clock()
        with self._lock:
            if self._pending is not None and now >= self._pending[1]:
                expired = self._pending[0]
                self._pending = None
        if expired is not None:
            self.on_event("error", f"{expired} timeout")

    def info(self) -> dict:
        return {"backend": "sdk", "serial": self._serial, "sdk": self._sdk}
