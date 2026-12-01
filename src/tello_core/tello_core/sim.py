"""Pure Gazebo Harmonic simulation controller (spec section 10).

ROS-free: converts SDK `rc` integers into delayed body-frame velocity setpoints, manages motor enable and
takeoff/landing/emergency transitions against Gazebo ground truth, and emulates 10 Hz SDK-rounded telemetry
with linear battery drain and arrival delay/jitter.
"""
from __future__ import annotations

import collections
import heapq
import math
from dataclasses import dataclass

import numpy as np

from .sdk import G, TelemetrySample, format_state, parse_state
from .sticks import ZERO, Sticks, from_rc

AIRBORNE = ("taking_off", "flying", "landing")


def _check_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"SimParams.{name} must be finite, got {value!r}")


@dataclass(frozen=True)
class SimParams:
    stick_scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.5)
    cmd_delay: float = 0.6
    takeoff_height: float = 0.8
    climb_rate: float = 0.4
    descent_rate: float = 0.3
    land_height: float = 0.1
    telemetry_rate: float = 10.0
    telemetry_delay: float = 0.04
    telemetry_jitter: float = 0.01
    battery_start: float = 100.0
    battery_drain: float = 80.0 / 420.0      # %/s while airborne: 100 -> 20 % in 7 min
    seed: int = 0

    def __post_init__(self) -> None:
        if len(self.stick_scale) != 4 or any(
            isinstance(v, bool) or not (math.isfinite(v) and v > 0.0) for v in self.stick_scale
        ):
            raise ValueError(f"SimParams.stick_scale must be 4 finite values > 0, got {self.stick_scale!r}")
        object.__setattr__(self, "stick_scale", tuple(float(v) for v in self.stick_scale))
        for name in ("takeoff_height", "climb_rate", "descent_rate", "telemetry_rate"):
            v = getattr(self, name)
            _check_finite(name, v)
            if v <= 0.0:
                raise ValueError(f"SimParams.{name} must be > 0, got {v!r}")
        for name in ("cmd_delay", "land_height", "telemetry_delay", "telemetry_jitter", "battery_drain"):
            v = getattr(self, name)
            _check_finite(name, v)
            if v < 0.0:
                raise ValueError(f"SimParams.{name} must be >= 0, got {v!r}")
        if self.land_height >= self.takeoff_height:
            raise ValueError(
                f"SimParams.land_height ({self.land_height}) must be < takeoff_height ({self.takeoff_height})"
            )
        _check_finite("battery_start", self.battery_start)
        if not (0.0 <= self.battery_start <= 100.0):
            raise ValueError(f"SimParams.battery_start must be in [0, 100], got {self.battery_start!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"SimParams.seed must be a non-negative int, got {self.seed!r}")


@dataclass(frozen=True)
class SimTruth:
    t: float
    p: tuple[float, float, float]
    q: tuple[float, float, float, float]     # (qx, qy, qz, qw)
    v_body: tuple[float, float, float]
    yaw_rate: float


@dataclass(frozen=True)
class SimCommand:
    enable: bool
    vx: float
    vy: float
    vz: float
    yaw_rate: float


def _quat_to_euler(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """ZYX Euler angles (roll, pitch, yaw) in radians from quaternion (qx, qy, qz, qw)."""
    qx, qy, qz, qw = q
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 0.0:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll, pitch, yaw


class SimController:
    """State machine, FIFO RC delay and telemetry emulator for Gazebo Harmonic."""

    def __init__(self, params: SimParams = SimParams()) -> None:
        self.prm = params
        self.mode: str = "landed"            # landed | taking_off | flying | landing | off
        self.battery: float = float(params.battery_start)
        self.motor_time: float = 0.0
        self._rng = np.random.default_rng(params.seed)
        self._cmd_queue: collections.deque[tuple[float, Sticks]] = collections.deque()
        self._u: Sticks = ZERO
        self._t_last: float | None = None
        self._t_tel: float | None = None
        self._tel_queue: list[tuple[float, int, TelemetrySample]] = []
        self._tel_seq: int = 0

    def set_rc(self, t: float, rc: tuple[int, int, int, int]) -> None:
        if not (math.isfinite(t) and t > 0.0):
            return
        self._cmd_queue.append((t + self.prm.cmd_delay, from_rc(rc)))

    def takeoff(self, t: float) -> None:
        if self.mode == "landed":
            self.mode = "taking_off"
            self._cmd_queue.clear()
            self._u = ZERO

    def land(self, t: float) -> None:
        if self.mode in ("taking_off", "flying"):
            self.mode = "landing"

    def emergency(self, t: float) -> None:
        self.mode = "off"
        self._cmd_queue.clear()
        self._u = ZERO

    def on_truth(self, truth: SimTruth) -> tuple[list[str], list[TelemetrySample]]:
        if not (
            math.isfinite(truth.t)
            and truth.t > 0.0
            and len(truth.p) == 3
            and len(truth.q) == 4
            and len(truth.v_body) == 3
            and math.isfinite(truth.yaw_rate)
            and all(math.isfinite(v) for v in (*truth.p, *truth.q, *truth.v_body))
        ):
            return [], []
        if self._t_last is not None and truth.t < self._t_last:
            return [], []

        dt = 0.0 if self._t_last is None else truth.t - self._t_last
        self._t_last = truth.t
        mode_before = self.mode

        if mode_before in AIRBORNE and dt > 0.0:
            self.battery = max(0.0, self.battery - self.prm.battery_drain * dt)
            self.motor_time += dt

        events: list[str] = []
        if self.mode == "taking_off" and truth.p[2] >= self.prm.takeoff_height:
            self.mode = "flying"
            events.append("takeoff_done")
        elif self.mode == "landing" and truth.p[2] <= self.prm.land_height:
            self.mode = "landed"
            events.append("land_done")

        if self._t_tel is None or truth.t - self._t_tel > 0.5:
            self._t_tel = truth.t
        period = 1.0 / self.prm.telemetry_rate
        sample: TelemetrySample | None = None
        while truth.t >= self._t_tel:
            if sample is None:
                sample = self._make_telemetry(truth)
            delay = max(
                0.0,
                self.prm.telemetry_delay
                + float(self._rng.uniform(-self.prm.telemetry_jitter, self.prm.telemetry_jitter)),
            )
            heapq.heappush(self._tel_queue, (self._t_tel + delay, self._tel_seq, sample))
            self._tel_seq += 1
            self._t_tel += period

        released: list[TelemetrySample] = []
        while self._tel_queue and self._tel_queue[0][0] <= truth.t:
            released.append(heapq.heappop(self._tel_queue)[2])

        return events, released

    def _make_telemetry(self, truth: SimTruth) -> TelemetrySample:
        roll, pitch, yaw = _quat_to_euler(truth.q)
        height = max(0.0, float(truth.p[2]))
        exact = TelemetrySample(
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            vel_x=float(truth.v_body[0]),
            vel_y=float(truth.v_body[1]),
            vel_z=float(truth.v_body[2]),
            acc_x=0.0,
            acc_y=0.0,
            acc_z=G,
            height=height,
            tof=height + 0.1,
            baro=0.0,
            battery=self.battery,
            temp_low=60.0,
            temp_high=62.0,
            motor_time=self.motor_time,
        )
        return parse_state(format_state(exact))

    def command(self, t: float) -> SimCommand:
        if not math.isfinite(t):
            return SimCommand(False, 0.0, 0.0, 0.0, 0.0)
        while self._cmd_queue and self._cmd_queue[0][0] <= t:
            self._u = self._cmd_queue.popleft()[1]
        prm = self.prm
        if self.mode == "flying":
            sx, sy, sz, syaw = prm.stick_scale
            return SimCommand(True, sx * self._u.x, sy * self._u.y, sz * self._u.z, syaw * self._u.yaw)
        if self.mode == "taking_off":
            return SimCommand(True, 0.0, 0.0, prm.climb_rate, 0.0)
        if self.mode == "landing":
            return SimCommand(True, 0.0, 0.0, -prm.descent_rate, 0.0)
        return SimCommand(False, 0.0, 0.0, 0.0, 0.0)

    def sim_config(self) -> dict:
        prm = self.prm
        return {
            "backend": "sim",
            "cmd_delay": prm.cmd_delay,
            "K": list(prm.stick_scale),
            "telemetry_rate": prm.telemetry_rate,
            "telemetry_delay": prm.telemetry_delay,
            "telemetry_jitter": prm.telemetry_jitter,
            "battery_start": prm.battery_start,
            "seed": prm.seed,
        }
