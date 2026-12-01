"""Tello SDK state strings <-> TelemetrySample (SI units, ROS REP 103 directions).

The Tello SDK state frame is FRD (Front-Right-Down): converting to REP 103 FLU (Front-Left-Up) keeps x
(roll, vgx, agx) and negates y (pitch, vgy, agy) and z (yaw, vgz, agz).
Confirmed on a real Tello EDU (SDK 2.0): roll, pitch, vgx/vgy/vgz, agz. Still to confirm by hand-tilt
test (spec section 11.2, step 2): yaw, agx, agy. `baro` is kept unconverted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.80665
NAN = math.nan


@dataclass
class TelemetrySample:
    roll: float = NAN
    pitch: float = NAN
    yaw: float = NAN
    vel_x: float = NAN
    vel_y: float = NAN
    vel_z: float = NAN
    acc_x: float = NAN
    acc_y: float = NAN
    acc_z: float = NAN
    height: float = NAN
    tof: float = NAN
    baro: float = NAN
    battery: float = NAN
    temp_low: float = NAN
    temp_high: float = NAN
    motor_time: float = NAN
    raw: str = ""


def parse_fields(s: str) -> dict[str, float]:
    """'k:v;k:v;' -> {k: float(v)}. Entries that are not numbers (e.g. 'mpry:0,0,0') are skipped."""
    out: dict[str, float] = {}
    for item in s.strip().split(";"):
        key, sep, val = item.partition(":")
        if not sep:
            continue
        try:
            out[key.strip()] = float(val)
        except ValueError:
            continue
    return out


def parse_state(s: str) -> TelemetrySample:
    d = parse_fields(s)

    def g(k: str) -> float:
        return d.get(k, NAN)

    return TelemetrySample(
        roll=math.radians(g("roll")),
        pitch=-math.radians(g("pitch")),
        yaw=-math.radians(g("yaw")),
        vel_x=g("vgx") / 10.0,
        vel_y=-g("vgy") / 10.0,
        vel_z=-g("vgz") / 10.0,
        acc_x=g("agx") * G / 1000.0,
        acc_y=-g("agy") * G / 1000.0,
        acc_z=-g("agz") * G / 1000.0,
        height=g("h") / 100.0,
        tof=g("tof") / 100.0,
        baro=g("baro"),
        battery=g("bat"),
        temp_low=g("templ"),
        temp_high=g("temph"),
        motor_time=g("time"),
        raw=s.strip(),
    )


def _i(v: float) -> int:
    return int(round(v)) if math.isfinite(v) else 0


def _f2(v: float) -> str:
    return f"{v:.2f}" if math.isfinite(v) else "0.00"


def format_state(t: TelemetrySample) -> str:
    """Encode like a standard Tello (SDK 1.3): integer degrees, dm/s and cm; inverse of parse_state."""
    yaw = math.atan2(math.sin(t.yaw), math.cos(t.yaw)) if math.isfinite(t.yaw) else NAN
    items = [
        ("pitch", _i(-math.degrees(t.pitch))), ("roll", _i(math.degrees(t.roll))),
        ("yaw", _i(-math.degrees(yaw))),
        ("vgx", _i(10 * t.vel_x)), ("vgy", _i(-10 * t.vel_y)), ("vgz", _i(-10 * t.vel_z)),
        ("templ", _i(t.temp_low)), ("temph", _i(t.temp_high)),
        ("tof", _i(100 * t.tof)), ("h", _i(100 * t.height)), ("bat", _i(t.battery)),
        ("baro", _f2(t.baro)), ("time", _i(t.motor_time)),
        ("agx", _f2(1000 * t.acc_x / G)), ("agy", _f2(-1000 * t.acc_y / G)), ("agz", _f2(-1000 * t.acc_z / G)),
    ]
    return ";".join(f"{k}:{v}" for k, v in items) + ";\r\n"


def format_rc(rc: tuple[int, int, int, int]) -> str:
    """Format a validated SDK rc tuple (a, b, c, d) in [-100, 100] as 'rc a b c d'."""
    if len(rc) != 4:
        raise ValueError(f"rc must have 4 integers, got {rc!r}")
    out: list[int] = []
    for v in rc:
        if isinstance(v, bool) or not isinstance(v, int) or not (-100 <= v <= 100):
            raise ValueError(f"rc values must be integers in [-100, 100], got {rc!r}")
        out.append(v)
    return f"rc {out[0]} {out[1]} {out[2]} {out[3]}"


def parse_rc(cmd: str) -> tuple[int, int, int, int] | None:
    """Parse 'rc a b c d' into a 4-tuple of ints in [-100, 100], or None if invalid."""
    parts = cmd.strip().split()
    if len(parts) != 5 or parts[0] != "rc":
        return None
    try:
        vals = tuple(int(p) for p in parts[1:])
    except ValueError:
        return None
    return vals if all(-100 <= v <= 100 for v in vals) else None


def classify_reply(text: str) -> tuple[str, str]:
    """Classify a Tello SDK command reply: ('empty' | 'ok' | 'error' | 'value', stripped)."""
    s = text.strip()
    if not s:
        return "empty", ""
    low = s.lower()
    if low == "ok":
        return "ok", "ok"
    if low == "error" or low.startswith("error ") or low == "forced stop":
        return "error", s
    return "value", s


def parse_battery_reply(text: str) -> float | None:
    """Parse a 'battery?' reply into a percentage in [0, 100], or None."""
    s = text.strip()
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) and 0.0 <= v <= 100.0 else None
