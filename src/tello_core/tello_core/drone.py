"""The decision core of tello_node (spec section 5).

It holds source priority, stick limits, SDK rounding, the flight state machine, pre-flight checks and the
safety rules. Pure: tello_node feeds it ARRIVAL times on the monotonic clock (sim time in simulation) and
executes what `tick()` returns. Services (takeoff, land, emergency, hold, reset) are methods; the node sends
the matching backend command when a takeoff or land request is accepted, and always for emergency.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field

from .flight_state import FlightState as FS
from .flight_state import FlightStateMachine, PreflightConfig, PreflightInputs, preflight_failures
from .safety import Action, EventLatch, SafetyConfig, SafetyInputs, evaluate
from .sdk import TelemetrySample
from .sticks import ZERO, Sticks, clamp_sticks, from_rc, to_rc


def _finite(v) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


@dataclass(frozen=True)
class DroneConfig:
    safety: SafetyConfig
    preflight: PreflightConfig
    stick_max: tuple[float, float, float, float] = (0.4, 0.4, 0.4, 0.4)
    mocap_expected_rate: float = 100.0
    land_z: float = 0.15            # fallback LANDING -> LANDED: Vicon height below land_z ...
    land_settle: float = 1.0        # ... continuously for land_settle s (the backend's land_done is preferred)
    rate_window: float = 1.0        # s, window for the Vicon rate
    takeoff_timeout: float = 20.0   # s, max time in TAKING_OFF before aborting (spec 5.4 / 17.3)
    land_retry_period: float = 2.0  # s, resend land during reconnect/failsafe landing until down

    def __post_init__(self) -> None:
        if len(self.stick_max) != 4 or not all(0 < v <= 1 for v in self.stick_max):
            raise ValueError(f"DroneConfig.stick_max must be 4 values in (0, 1], got {self.stick_max!r}")
        for name in ("mocap_expected_rate", "rate_window", "land_settle", "takeoff_timeout", "land_retry_period"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"DroneConfig.{name} must be finite and > 0, got {v!r}")
        if not math.isfinite(self.land_z):
            raise ValueError(f"DroneConfig.land_z must be finite, got {self.land_z!r}")


@dataclass(frozen=True)
class Status:
    state: FS
    link_ok: bool
    hold: bool
    battery: float
    cmd_source: str                 # none | runner | hold | safety
    mocap_age: float
    mocap_rate: float
    recording: bool

    def key(self) -> tuple:
        """The fields whose change triggers an immediate status publication."""
        return (self.state, self.link_ok, self.hold, self.cmd_source, self.recording)


@dataclass
class TickOutput:
    rc: tuple[int, int, int, int]
    sent: Sticks                    # exactly what is sent: from_rc(rc)
    actions: list[str]              # backend commands to issue now ("land")
    events: list[tuple[str, str]]   # (type, detail), newly raised
    status: Status
    status_changed: bool
    send_sticks: bool = True        # False in DISCONNECTED/EMERGENCY so Tello's 15 s auto-land works


class DroneCore:
    def __init__(self, cfg: DroneConfig):
        self.cfg = cfg
        self.sm = FlightStateMachine()
        self.connected = False
        self.hold = False
        self.recording = False
        self.battery = math.nan
        self._latch = EventLatch()
        self._events: list[tuple[str, str]] = []
        self._t_cmd: float | None = None
        self._cmd = ZERO
        self._t_pose: float | None = None
        self._pose = None               # (p, yaw, v) of the last VALID pose
        self._pose_times: collections.deque = collections.deque()
        self._t_tel: float | None = None
        self._tel_height: float = math.nan
        self._t_takeoff: float | None = None
        self._t_flying: float | None = None
        self._t_low: float | None = None
        self._retry_land = False
        self._t_land_cmd: float | None = None
        self._last_key = None

    # ---------------------------------------------------------------- inputs (t = arrival time)
    def on_connected(self, t: float) -> None:
        self.connected = True

    def on_disconnected(self, t: float, detail: str = "") -> None:
        self.connected = False
        self._event("backend_disconnected", detail)

    def on_cmd(self, t: float, sticks: Sticks) -> None:
        self._t_cmd, self._cmd = t, sticks

    def on_pose(self, t: float, p, yaw: float, v) -> bool:
        """A pose from the Vicon adapter. Non-finite poses are ignored, so the Vicon age keeps growing."""
        if not (len(p) == 3 and len(v) == 3 and _finite([*p, yaw, *v])):
            return False
        self._t_pose = t
        self._pose = (tuple(float(x) for x in p), float(yaw), tuple(float(x) for x in v))
        self._pose_times.append(t)
        return True

    def _is_airborne(self, t: float) -> bool:
        """Best-effort height check from fresh Vicon or fresh telemetry; used when aborting TAKING_OFF."""
        pose_air = (self._pose is not None and self._age(t, self._t_pose) <= self.cfg.safety.mocap_timeout_hover
                    and self._pose[0][2] >= self.cfg.land_z)
        tel_air = (math.isfinite(self._tel_height) and self._age(t, self._t_tel) <= self.cfg.safety.telemetry_timeout
                   and self._tel_height >= self.cfg.land_z)
        return pose_air or tel_air

    def on_telemetry(self, t: float, sample: TelemetrySample) -> None:
        self._t_tel = t
        if math.isfinite(sample.battery):
            self.battery = sample.battery
        if math.isfinite(sample.height):
            self._tel_height = sample.height
        if self.sm.state == FS.DISCONNECTED:
            was_airborne = self.sm.airborne_on_disconnect
            tel_air = math.isfinite(sample.height) and sample.height >= self.cfg.land_z
            pose_air = (self._pose is not None and self._age(t, self._t_pose) <= self.cfg.safety.mocap_timeout_hover
                        and self._pose[0][2] >= self.cfg.land_z)
            self.sm.on_telemetry(airborne=was_airborne or tel_air or pose_air)
            if self.sm.state == FS.LANDING:
                reason = "link lost while airborne" if was_airborne else "airborne telemetry"
                self._event("reconnect_land", reason)
                self._retry_land = True
                self._t_land_cmd = None
        else:
            self.sm.on_telemetry()

    def on_backend_event(self, t: float, kind: str, detail: str = "") -> None:
        if kind == "connected":
            self.on_connected(t)
        elif kind == "disconnected":
            self.on_disconnected(t, detail)
        elif kind == "takeoff_done":
            if self.sm.on_takeoff_done():
                self._t_flying = t
                self._t_takeoff = None
        elif kind == "land_done":
            if self.sm.on_land_done():
                self._retry_land = False
                self._t_land_cmd = None
        else:
            self._event(f"backend_{kind}", detail)

    def on_backend_error(self, t: float, action: str, detail: str) -> list[str]:
        """Handle a BackendError from a backend call. Returns any fallback actions to issue immediately."""
        self._event("backend_error", f"{action}: {detail}")
        actions: list[str] = []
        if action == "takeoff" and self.sm.state == FS.TAKING_OFF:
            airborne = self._is_airborne(t)
            self.sm.on_takeoff_aborted(airborne=airborne)
            self._t_takeoff = None
            if self.sm.state == FS.LANDING:
                actions.append("land")
                self._retry_land = True
                self._t_land_cmd = t
        return actions

    def set_recording(self, flag: bool) -> None:
        self.recording = bool(flag)

    # ---------------------------------------------------------------- requests (services)
    def request_takeoff(self, t: float) -> tuple[bool, str]:
        """Pre-flight checks, plus no takeoff while hold is on (hold is a level, spec 15.17)."""
        failures = preflight_failures(self.cfg.preflight, PreflightInputs(
            connected=self.connected, battery=self.battery, mocap_age=self._age(t, self._t_pose),
            position=self._pose[0] if self._pose else None, mocap_rate=self.mocap_rate(t),
            mocap_expected_rate=self.cfg.mocap_expected_rate, recording=self.recording))
        if self.hold:
            failures.insert(0, "hold active")
        ok, msg = self.sm.request_takeoff(failures)
        if ok:
            self._t_takeoff = t
        else:
            self._event("takeoff_refused", msg)
        return ok, msg

    def request_land(self, t: float) -> tuple[bool, str]:
        ok, msg = self.sm.request_land()
        if ok:
            self._t_takeoff = None
        return ok, msg

    def emergency(self, t: float) -> None:
        self.sm.on_emergency()
        self._t_takeoff = None
        self._retry_land = False
        self._t_land_cmd = None
        self._event("emergency", "")

    def reset(self, t: float) -> bool:
        ok = self.sm.reset()
        if ok:
            self._event("reset", "")
        return ok

    def set_hold(self, t: float, on: bool) -> None:
        if bool(on) != self.hold:
            self.hold = bool(on)
            self._event("hold_on" if self.hold else "hold_off", "")

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _age(t: float, t_last: float | None) -> float:
        return math.inf if t_last is None else t - t_last

    def mocap_rate(self, t: float) -> float:
        while self._pose_times and self._pose_times[0] <= t - self.cfg.rate_window:
            self._pose_times.popleft()
        return len(self._pose_times) / self.cfg.rate_window

    def _event(self, kind: str, detail: str) -> None:
        self._events.append((kind, detail))

    def drain_events(self) -> list[tuple[str, str]]:
        events, self._events = self._events, []
        return events

    # ---------------------------------------------------------------- periodic
    def tick(self, t: float) -> TickOutput:
        actions: list[str] = []
        safety = self.cfg.safety
        tel_age = self._age(t, self._t_tel)
        mocap_age = self._age(t, self._t_pose)
        if self.sm.state not in (FS.DISCONNECTED, FS.EMERGENCY) and tel_age > safety.telemetry_timeout:
            if self.sm.on_link_lost():
                actions.append("land")
            self._t_takeoff = None
            self._retry_land = False
            self._t_land_cmd = None
            self._event("link_lost", f"no telemetry for {tel_age:.2f} s")

        if (self.sm.state == FS.TAKING_OFF and self._t_takeoff is not None
                and t - self._t_takeoff >= self.cfg.takeoff_timeout):
            airborne = self._is_airborne(t)
            self.sm.on_takeoff_aborted(airborne=airborne)
            self._t_takeoff = None
            self._event("takeoff_timeout", f"no takeoff_done after {self.cfg.takeoff_timeout:.1f} s")
            if self.sm.state == FS.LANDING:
                actions.append("land")
                self._retry_land = True
                self._t_land_cmd = t

        low = (self.sm.state == FS.LANDING and self._pose is not None and mocap_age <= safety.mocap_timeout_hover
               and self._pose[0][2] < self.cfg.land_z)
        if not low:
            self._t_low = None
        elif self._t_low is None:
            self._t_low = t
        elif t - self._t_low >= self.cfg.land_settle:
            self.sm.on_land_done()
            self._t_low = None
            self._retry_land = False
            self._t_land_cmd = None

        if self.sm.state == FS.LANDING and self._retry_land:
            if self._t_land_cmd is None or t - self._t_land_cmd >= self.cfg.land_retry_period:
                if "land" not in actions:
                    actions.append("land")
                self._t_land_cmd = t
        elif self.sm.state != FS.LANDING:
            self._retry_land = False
            self._t_land_cmd = None

        sticks, source = ZERO, "none"
        if self.sm.state == FS.FLYING:
            refs = [x for x in (self._t_cmd, self._t_flying) if x is not None]
            cmd_age = t - max(refs) if refs else math.inf
            pose = self._pose
            d = evaluate(safety, SafetyInputs(cmd_age=cmd_age, mocap_age=mocap_age, telemetry_age=tel_age,
                                              position=pose[0] if pose else None,
                                              velocity=pose[2] if pose else None, battery=self.battery))
            for e in self._latch.update(d.events):
                self._event(e, "")
            fresh_cmd = self._t_cmd is not None and (self._t_flying is None or self._t_cmd >= self._t_flying)
            if d.action == Action.LAND:
                ok, _ = self.sm.request_land()
                if ok:
                    actions.append("land")
                    self._retry_land = True
                    self._t_land_cmd = t
                source = "safety"
            elif d.action == Action.HOVER:
                source = "safety"
            elif self.hold:
                source = "hold"
            elif fresh_cmd:
                sticks, source = self._cmd, "runner"
        else:
            self._latch.update([])

        rc = to_rc(clamp_sticks(sticks, self.cfg.stick_max))
        send_sticks = self.sm.state not in (FS.DISCONNECTED, FS.EMERGENCY)
        status = Status(state=self.sm.state, link_ok=tel_age <= safety.telemetry_timeout, hold=self.hold,
                        battery=self.battery, cmd_source=source, mocap_age=mocap_age,
                        mocap_rate=self.mocap_rate(t), recording=self.recording)
        changed = status.key() != self._last_key
        self._last_key = status.key()
        events, self._events = self._events, []
        return TickOutput(rc=rc, sent=from_rc(rc), actions=actions, events=events, status=status,
                          status_changed=changed, send_sticks=send_sticks)
