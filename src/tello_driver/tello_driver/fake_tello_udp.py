"""UDP Tello emulator for protocol tests and offline bench checks (spec 11.1).

Speaks the DJI/Ryze Tello SDK text protocol over UDP (command port + 10 Hz state stream), backed by
tello_core.fake.FakeDynamics. Supports fault injection: dropped `command` attempts, dropped or errored
command replies, ignored commands (simulating lost UDP packets), and pausing/resuming telemetry.
"""
from __future__ import annotations

import argparse
import socket
import threading
import time
from dataclasses import dataclass, field

from tello_core.fake import FakeDynamics, FakeParams
from tello_core.sdk import format_state, parse_rc


@dataclass
class FakeTelloUDPConfig:
    host: str = "127.0.0.1"
    cmd_port: int = 0                  # 0 = OS-assigned ephemeral port (safe for parallel tests)
    state_port: int = 8890
    state_rate: float = 10.0           # Hz
    serial: str = "TELLO_UDP_001"
    sdk_version: str = "20"
    dynamics: FakeParams = field(default_factory=FakeParams)
    takeoff_reply_delay: float = 0.05  # s (fast default for protocol tests)
    land_reply_delay: float = 0.05     # s
    drop_commands: int = 0             # drop this many initial 'command' packets
    drop_replies: set[str] = field(default_factory=set)
    error_replies: dict[str, str] = field(default_factory=dict)
    ignore_next: dict[str, int] = field(default_factory=dict)  # drop entire packet (simulates UDP loss)


class FakeTelloUDP:
    """Thread-based UDP server emulating a Tello drone. Use as a context manager or call start()/stop()."""

    def __init__(self, cfg: FakeTelloUDPConfig = FakeTelloUDPConfig()):
        self.cfg = cfg
        self.dyn = FakeDynamics(cfg.dynamics, t0=time.monotonic())
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._tel_paused = threading.Event()
        self._sock: socket.socket | None = None
        self._state_sock: socket.socket | None = None
        self._client: tuple[str, int] | None = None
        self._cmd_thread: threading.Thread | None = None
        self._sim_thread: threading.Thread | None = None
        self._drop_cmd_left = int(cfg.drop_commands)
        self._ignore_left: dict[str, int] = dict(cfg.ignore_next)
        self._pending_replies: list[tuple[float, tuple[str, int], str]] = []
        self._commands: list[tuple[float, str]] = []
        self._rc_log: list[tuple[float, tuple[int, int, int, int]]] = []
        self.cmd_port: int = 0

    @property
    def commands(self) -> list[tuple[float, str]]:
        with self._lock:
            return list(self._commands)

    @property
    def rc_log(self) -> list[tuple[float, tuple[int, int, int, int]]]:
        with self._lock:
            return list(self._rc_log)

    def start(self) -> "FakeTelloUDP":
        self._stop.clear()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.cfg.host, self.cfg.cmd_port))
        self._sock.settimeout(0.05)
        self.cmd_port = int(self._sock.getsockname()[1])
        self._state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._cmd_thread = threading.Thread(target=self._cmd_loop, name="fake_tello_cmd", daemon=True)
        self._sim_thread = threading.Thread(target=self._sim_loop, name="fake_tello_sim", daemon=True)
        self._cmd_thread.start()
        self._sim_thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        for s in (self._sock, self._state_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        for th in (self._cmd_thread, self._sim_thread):
            if th is not None and th.is_alive():
                th.join(timeout=1.0)
        self._sock = self._state_sock = None
        self._cmd_thread = self._sim_thread = None

    def __enter__(self) -> "FakeTelloUDP":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def pause_telemetry(self) -> None:
        self._tel_paused.set()

    def resume_telemetry(self) -> None:
        self._tel_paused.clear()

    def ignore_next_command(self, cmd: str, count: int = 1) -> None:
        with self._lock:
            self._ignore_left[cmd] = self._ignore_left.get(cmd, 0) + count

    def _send_reply(self, addr: tuple[str, int], text: str) -> None:
        if self._sock is not None and not self._stop.is_set():
            try:
                self._sock.sendto(text.encode("ascii"), addr)
            except OSError:
                pass

    def _handle_packet(self, raw: str, addr: tuple[str, int]) -> None:
        now = time.monotonic()
        cmd = raw.strip()
        if not cmd:
            return
        with self._lock:
            self._commands.append((now, cmd))
            if self._ignore_left.get(cmd, 0) > 0:
                self._ignore_left[cmd] -= 1
                return
            rc = parse_rc(cmd)
            if rc is not None:
                self._rc_log.append((now, rc))
                self.dyn.set_rc(now, rc)
                return
            if cmd == "command":
                if self._drop_cmd_left > 0:
                    self._drop_cmd_left -= 1
                    return
                self._client = addr
                reply = self.cfg.error_replies.get("command", "ok")
                if "command" not in self.cfg.drop_replies:
                    self._send_reply(addr, reply)
                return
            if cmd == "sn?":
                if "sn?" not in self.cfg.drop_replies:
                    self._send_reply(addr, self.cfg.error_replies.get("sn?", self.cfg.serial))
                return
            if cmd == "sdk?":
                if "sdk?" not in self.cfg.drop_replies:
                    self._send_reply(addr, self.cfg.error_replies.get("sdk?", self.cfg.sdk_version))
                return
            if cmd == "battery?":
                if "battery?" not in self.cfg.drop_replies:
                    self._send_reply(addr, self.cfg.error_replies.get("battery?", str(int(round(self.dyn.battery)))))
                return
            if cmd == "takeoff":
                if cmd in self.cfg.error_replies:
                    self._send_reply(addr, self.cfg.error_replies[cmd])
                    return
                self.dyn.takeoff(now)
                if cmd not in self.cfg.drop_replies:
                    self._pending_replies.append((now + self.cfg.takeoff_reply_delay, addr, "ok"))
                return
            if cmd == "land":
                if cmd in self.cfg.error_replies:
                    self._send_reply(addr, self.cfg.error_replies[cmd])
                    return
                self.dyn.land(now)
                if cmd not in self.cfg.drop_replies:
                    self._pending_replies.append((now + self.cfg.land_reply_delay, addr, "ok"))
                return
            if cmd == "emergency":
                self._pending_replies.clear()
                self.dyn.emergency(now)
                if cmd not in self.cfg.drop_replies:
                    self._send_reply(addr, self.cfg.error_replies.get(cmd, "ok"))
                return
            self._send_reply(addr, "unknown command")

    def _cmd_loop(self) -> None:
        while not self._stop.is_set() and self._sock is not None:
            try:
                data, addr = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle_packet(data.decode("ascii", errors="replace"), addr)

    def _sim_loop(self) -> None:
        period = 1.0 / self.cfg.state_rate
        next_state = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            due: list[tuple[tuple[str, int], str]] = []
            pkt: bytes | None = None
            dest: tuple[str, int] | None = None
            with self._lock:
                self.dyn.step(now)
                still = []
                for t_due, addr, reply in self._pending_replies:
                    if now >= t_due:
                        due.append((addr, reply))
                    else:
                        still.append((t_due, addr, reply))
                self._pending_replies = still
                if self._client is not None and not self._tel_paused.is_set() and now >= next_state:
                    pkt = format_state(self.dyn.telemetry()).encode("ascii")
                    dest = (self._client[0], self.cfg.state_port)
                    next_state = now + period
            for addr, reply in due:
                self._send_reply(addr, reply)
            if pkt is not None and dest is not None and self._state_sock is not None:
                try:
                    self._state_sock.sendto(pkt, dest)
                except OSError:
                    pass
            time.sleep(0.01)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run a standalone UDP fake Tello server (spec 11.1).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--cmd-port", type=int, default=8889)
    ap.add_argument("--state-port", type=int, default=8890)
    ap.add_argument("--state-rate", type=float, default=10.0)
    ap.add_argument("--serial", default="TELLO_UDP_001")
    a = ap.parse_args(argv)
    cfg = FakeTelloUDPConfig(host=a.host, cmd_port=a.cmd_port, state_port=a.state_port,
                             state_rate=a.state_rate, serial=a.serial)
    with FakeTelloUDP(cfg) as srv:
        print(f"fake_tello_udp listening on {a.host}:{srv.cmd_port} (state -> :{a.state_port} at {a.state_rate} Hz)",
              flush=True)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
