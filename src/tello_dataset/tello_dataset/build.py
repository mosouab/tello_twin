"""Build one flight (spec 9.2): a RawFlight becomes one table on a regular grid, plus its quality report.

    table, quality = build_flight(read_flight(flight_dir))
    write_flight(table, quality, out_dir)

The grid runs from takeoff (first airborne /tello/status) to landing (first non-airborne status after it), at
`rate` Hz; `t` is seconds since takeoff on the laptop clock and `t_abs` the laptop epoch time.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from tello_core.flight_state import FlightState as FS
from tello_core.sync import FopdtFit, fit_fopdt

from . import __version__
from .bag import FlightError, RawFlight
from .quality import quality_report
from .resample import hold
from .telemetry import telemetry_columns, telemetry_delay
from .vicon import ViconSettings, apply_heading_offset, estimate_heading_offset, vicon_track

AIRBORNE = (int(FS.TAKING_OFF), int(FS.FLYING), int(FS.LANDING))
FIT_SEGMENTS = ("sync", "excite", "hover")     # open-loop segments (hover captures the delayed tail/decay of excite)
AXES = ("x", "y", "z", "yaw")

# Output columns in order (spec 9.3), with their Parquet types.
COLUMNS = ([("t", "float64"), ("t_abs", "float64"), ("segment_index", "int32"), ("segment_type", "string"),
            ("closed_loop", "bool"), ("flight_state", "int8"), ("cmd_source", "string")]
           + [(f"cmd_sent_{a}", "float64") for a in AXES] + [(f"cmd_req_{a}", "float64") for a in AXES]
           + [(f"pos_{a}", "float64") for a in "xyz"] + [(f"q{a}", "float64") for a in "wxyz"]
           + [(n, "float64") for n in ("roll", "pitch", "yaw")]
           + [(f"vel_{a}", "float64") for a in "xyz"] + [(f"velh_{a}", "float64") for a in "xyz"]
           + [("yaw_rate", "float64")] + [(f"acc_{a}", "float64") for a in "xyz"] + [("mocap_valid", "bool")]
           + [(f"tel_{n}", "float64") for n in ("roll", "pitch", "yaw", "vel_x", "vel_y", "vel_z", "acc_x", "acc_y",
                                                 "acc_z", "height", "tof", "baro", "battery", "temp_low",
                                                 "temp_high")]
           + [("tel_valid", "bool")])


@dataclass(frozen=True)
class BuildOptions:
    rate: float = 100.0                           # Hz, output grid
    vicon: ViconSettings = field(default_factory=ViconSettings)
    cmd_req_max_age: float = 0.1                  # s, a requested command older than this gives NaN in cmd_req_*

    def __post_init__(self) -> None:
        if not (self.rate > 0 and math.isfinite(self.rate)):
            raise ValueError("BuildOptions.rate must be a positive number")


def flight_window(raw: RawFlight) -> tuple[float, float]:
    """(takeoff, landing) laptop times from /tello/status, at or after flight.yaml's start_stamp."""
    start = raw.flight.get("start_stamp")
    sel = raw.status.stamp >= (-math.inf if start is None else float(start))
    stamps, states = raw.status.stamp[sel], raw.status.cols["state"][sel]
    up = np.flatnonzero(np.isin(states, AIRBORNE))
    if up.size == 0:
        raise FlightError(f"{raw.path}: no takeoff in /tello/status")
    down = np.flatnonzero((np.arange(states.size) > up[0]) & ~np.isin(states, AIRBORNE))
    return float(stamps[up[0]]), float(stamps[down[0]] if down.size else stamps[-1])


def _segment_axes(params_json: str) -> list:
    try:
        return list(json.loads(params_json).get("axes", []))
    except (ValueError, AttributeError):
        return []


def _finite_number(mapping, key: str, positive: bool = False) -> float | None:
    if not isinstance(mapping, dict) or key not in mapping:
        return None
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or (positive and f <= 0.0):
        return None
    return f


def vicon_settings(flight: dict, base: ViconSettings = ViconSettings()) -> ViconSettings:
    """Override `base` with the Vicon settings recorded in `flight.yaml`, ignoring missing or invalid entries."""
    vic = flight.get("vicon") if isinstance(flight, dict) else None
    overrides = {}
    for key, positive in (("expected_rate", True), ("thr_pos", True), ("thr_yaw", True), ("z_floor", False)):
        val = _finite_number(vic, key, positive=positive)
        if val is not None:
            overrides[key] = val
    return replace(base, **overrides) if overrides else base


def build_flight(raw: RawFlight, opts: BuildOptions = BuildOptions()) -> tuple[dict, dict]:
    """The output table (column name -> array, in COLUMNS order) and the quality report of one flight."""
    t_start, t_end = flight_window(raw)
    n = int(math.floor((t_end - t_start) * opts.rate + 1e-6)) + 1
    t = np.arange(n) / opts.rate                   # exact; epoch times only enter through t_abs
    grid = t_start + t
    vt = vicon_track(raw.vicon, grid, opts.rate, vicon_settings(raw.flight, opts.vicon))
    v = vt.cols

    # labels (spec 9.2 step 9)
    segs = raw.segments
    j, seg_ok = hold(np.array([s.stamp for s in segs]), np.arange(len(segs)), grid)
    j = np.where(seg_ok, j, 0).astype(np.int64)
    pick = lambda attr, default: np.array([getattr(segs[k], attr) if ok else default  # noqa: E731
                                           for k, ok in zip(j, seg_ok)], dtype=object) if segs else \
        np.full(n, default, dtype=object)
    segment_index = pick("index", -1).astype(np.int32)
    segment_type = pick("type", "")
    closed_loop = pick("closed_loop", False).astype(bool)
    state, st_ok = hold(raw.status.stamp, raw.status.cols["state"], grid)
    flight_state = np.where(st_ok, state, int(FS.DISCONNECTED)).astype(np.int8)
    source, src_ok = hold(raw.status.stamp, raw.status.cols["cmd_source"], grid)
    cmd_source = np.where(src_ok, source, "").astype(object)

    # commands (step 6): cmd_sent held between its stamps; cmd_req held at most cmd_req_max_age
    cmds = {}
    for prefix, series, max_age in (("cmd_sent", raw.cmd_sent, math.inf), ("cmd_req", raw.cmd, opts.cmd_req_max_age)):
        for a in AXES:
            cmds[f"{prefix}_{a}"], _ = hold(series.stamp, series.cols[a], grid, max_age)

    # heading offset (step 4), from forward excite segments on the x axis; falls back to lab heading_offset
    forward = np.array([t == "excite" for t in segment_type]) & np.array(
        [bool(segs) and ok and _segment_axes(segs[k].params) == ["x"] for k, ok in zip(j, seg_ok)])
    theta0, spread, n_theta, sign_resolved = estimate_heading_offset(v["vel_x"], v["vel_y"], v["yaw"], forward,
                                                                     cmds["cmd_sent_x"], opts.rate)
    if n_theta >= 10:
        theta0_source = "estimated"
    else:
        lab_offset = _finite_number(raw.flight.get("vicon") if isinstance(raw.flight, dict) else None,
                                    "heading_offset")
        if lab_offset is not None:
            theta0, theta0_source = lab_offset, "lab"
        else:
            theta0_source = "default"
    # the rigid body's mount offset is a body-frame rotation: roll, pitch, yaw and the quaternion all change
    roll, pitch, yaw, qw, qx, qy, qz = apply_heading_offset(v["roll"], v["pitch"], v["yaw"], theta0)
    c, s = np.cos(yaw), np.sin(yaw)
    velh = {"velh_x": c * v["vel_x"] + s * v["vel_y"], "velh_y": -s * v["vel_x"] + c * v["vel_y"],
            "velh_z": v["vel_z"]}

    # telemetry (step 7): delay over the flight window, then shift and resample
    window = v["mocap_valid"] & np.isfinite(v["yaw_rate"]) & np.isfinite(v["vel_z"])
    delay, per_signal = telemetry_delay(raw.telemetry, grid, v, window)
    tel = telemetry_columns(raw.telemetry, grid, delay.lag)

    # command-to-motion delay and gain per axis (spec 6.4 step 4), on the open-loop segments
    fit_mask = np.isin(segment_type.astype(str), FIT_SEGMENTS) & v["mocap_valid"]
    outputs = {"x": velh["velh_x"], "y": velh["velh_y"], "z": v["vel_z"], "yaw": v["yaw_rate"]}
    fits: dict[str, FopdtFit] = {a: fit_fopdt(cmds[f"cmd_sent_{a}"], outputs[a], 1.0 / opts.rate, fit_mask)
                                 for a in AXES}

    cols = {"t": t, "t_abs": grid, "segment_index": segment_index, "segment_type": segment_type,
            "closed_loop": closed_loop, "flight_state": flight_state, "cmd_source": cmd_source, **cmds,
            "pos_x": v["pos_x"], "pos_y": v["pos_y"], "pos_z": v["pos_z"], "qw": qw, "qx": qx, "qy": qy, "qz": qz,
            "roll": roll, "pitch": pitch, "yaw": yaw, "vel_x": v["vel_x"], "vel_y": v["vel_y"],
            "vel_z": v["vel_z"], **velh, "yaw_rate": v["yaw_rate"], "acc_x": v["acc_x"], "acc_y": v["acc_y"],
            "acc_z": v["acc_z"], "mocap_valid": v["mocap_valid"], **tel}
    table = {name: cols[name] for name, _ in COLUMNS}
    quality = quality_report(raw, vt, table, (theta0, spread, n_theta, sign_resolved, theta0_source), delay,
                             per_signal, fits, opts.rate, (t_start, t_end))
    return table, quality


def check_out_dir(flight_dir: Path, out_dir: Path) -> None:
    """Raw data is immutable (spec 8): refuse an output folder inside the raw tree (…/raw/<session>/<flight>)."""
    raw_root = Path(flight_dir).resolve().parent.parent
    out = Path(out_dir).resolve()
    if out == raw_root or raw_root in out.parents:
        raise FlightError(f"refusing to write into the raw tree {raw_root}")


def write_flight(table: dict, quality: dict, out_dir) -> tuple[Path, Path]:
    """<flight_id>.parquet and <flight_id>.quality.json in out_dir. Deterministic for a given builder."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fid = quality["flight_id"]
    types = {"float64": pa.float64(), "int32": pa.int32(), "int8": pa.int8(), "string": pa.string(),
             "bool": pa.bool_()}
    arrays = {name: pa.array(table[name].tolist() if typ == "string" else table[name], type=types[typ])
              for name, typ in COLUMNS}
    meta = {b"flight_id": fid.encode(), b"builder": f"tello_dataset {__version__}".encode()}
    pa_table = pa.table(arrays).replace_schema_metadata(meta)
    parquet = out / f"{fid}.parquet"
    pq.write_table(pa_table, parquet, compression="zstd")
    qpath = out / f"{fid}.quality.json"
    qpath.write_text(json.dumps(quality, indent=2, sort_keys=True) + "\n")
    return parquet, qpath


def build_one(flight_dir, out_dir, opts: BuildOptions = BuildOptions()) -> dict:
    """Read, build and write one flight; returns its quality report. Never writes into the raw tree."""
    from .bag import read_flight

    check_out_dir(Path(flight_dir), Path(out_dir))
    table, quality = build_flight(read_flight(flight_dir), opts)
    write_flight(table, quality, out_dir)
    return quality
