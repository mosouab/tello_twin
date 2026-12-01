"""Vicon processing for the builder (spec 9.2 steps 2-5), onto the output grid.

1. Map the Vicon samples onto the laptop clock (tello_core.sync.align_vicon).
2. Validate offline with the adapter's jump filter run forward and backward; a sample is kept only if both
   passes accept it (fails closed: a doubtful sample becomes a gap).
3. Interpolate onto the grid; gaps of up to `max_gap` (50 ms) are bridged, longer ones are NaN with
   mocap_valid = false.
4. Unwrap yaw; the heading offset theta0 is estimated and applied by the caller (estimate_heading_offset).
5. Savitzky-Golay derivatives (window 0.15 s, order 2): world velocity, acceleration, yaw rate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tello_core.mocap import MocapTracker
from tello_core.sync import ClockFit, align_vicon, xcorr_delay

from .bag import Series
from .resample import interp_with_gaps, savgol, savgol_window


@dataclass(frozen=True)
class ViconSettings:
    expected_rate: float = 100.0      # Hz (lab.yaml mocap.expected_rate)
    thr_pos: float = 0.3              # m, jump thresholds as in the adapter (lab.yaml defaults)
    thr_yaw: float = 0.5              # rad
    z_floor: float = -0.2             # m
    max_gap: float = 0.05             # s, longest gap bridged by interpolation
    sg_window: float = 0.15           # s, Savitzky-Golay window
    sg_order: int = 2


def quat_to_euler(qx, qy, qz, qw):
    """ZYX Euler angles (roll, pitch, yaw), radians, from unit quaternions (arrays)."""
    roll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return roll, pitch, yaw


def euler_to_quat(roll, pitch, yaw):
    """(qw, qx, qy, qz) from ZYX Euler angles (arrays)."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy)


def validate(times, xyz, quat, s: ViconSettings) -> np.ndarray:
    """Offline jump filter (spec 9.2 step 3): MocapTracker forward and backward; True where both accept."""
    n = times.size
    fwd, bwd = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    tracker = MocapTracker(s.thr_pos, s.thr_yaw, s.z_floor)
    for i in range(n):
        fwd[i] = tracker.update(float(times[i]), tuple(xyz[i]), tuple(quat[i])) is not None
    tracker = MocapTracker(s.thr_pos, s.thr_yaw, s.z_floor)
    t_end = float(times[-1])
    for i in range(n - 1, -1, -1):                 # reversed time, kept positive and increasing
        bwd[i] = tracker.update(t_end - float(times[i]) + 1.0, tuple(xyz[i]), tuple(quat[i])) is not None
    return fwd & bwd


@dataclass
class ViconTrack:
    fit: ClockFit
    stamps: np.ndarray                # stamps passed to align_vicon (frozen repeats removed)
    received: int
    rejected: int                     # samples dropped: frozen repeats, offline validation, or merged fallback frames
    cols: dict[str, np.ndarray]       # on the grid: pos_x/y/z, roll, pitch, yaw (unwrapped, uncorrected),
    #                                   vel_x/y/z, acc_x/y/z, yaw_rate, mocap_valid


def vicon_track(vicon: Series, grid, rate: float, s: ViconSettings = ViconSettings()) -> ViconTrack:
    """Steps 2-5 of spec 9.2 on the Vicon series, sampled on `grid` (laptop times, regular at `rate`)."""
    raw_pose = np.column_stack([vicon.cols[k] for k in ("x", "y", "z", "qx", "qy", "qz", "qw")])
    fresh = np.ones(raw_pose.shape[0], dtype=bool)
    if raw_pose.shape[0] >= 2:        # frozen source: identical consecutive raw poses are dropped before sync
        fresh[1:] = np.any(raw_pose[1:] != raw_pose[:-1], axis=1)
    stamps, arrivals = vicon.stamp[fresh], vicon.arrival[fresh]
    fit = align_vicon(stamps, arrivals, s.expected_rate)
    times = fit.times
    keep = np.concatenate([[True], np.diff(times) > 0])          # fallback may map two samples to one frame
    c = {k: v[fresh][keep] for k, v in vicon.cols.items()}
    times = times[keep]
    xyz = np.column_stack([c["x"], c["y"], c["z"]])
    quat = np.column_stack([c["qx"], c["qy"], c["qz"], c["qw"]])
    ok = validate(times, xyz, quat, s)
    roll, pitch, yaw = quat_to_euler(quat[ok, 0], quat[ok, 1], quat[ok, 2], quat[ok, 3])
    samples = np.column_stack([xyz[ok], roll, pitch, np.unwrap(yaw)])
    w = savgol_window(s.sg_window, rate, s.sg_order)
    dt = 1.0 / rate
    margin = w // 2 + 1                                           # derivatives need samples beyond the grid
    grid = np.asarray(grid, dtype=float)
    ext = np.concatenate([grid[0] - dt * np.arange(margin, 0, -1), grid, grid[-1] + dt * np.arange(1, margin + 1)])
    on_grid, valid = interp_with_gaps(times[ok], samples, ext, s.max_gap)
    crop = slice(margin, margin + grid.size)
    cols = {"pos_x": on_grid[crop, 0], "pos_y": on_grid[crop, 1], "pos_z": on_grid[crop, 2],
            "roll": on_grid[crop, 3], "pitch": on_grid[crop, 4], "yaw": on_grid[crop, 5]}
    for i, axis in enumerate("xyz"):
        cols[f"vel_{axis}"] = savgol(on_grid[:, i], w, s.sg_order, 1, dt)[crop]
        cols[f"acc_{axis}"] = savgol(on_grid[:, i], w, s.sg_order, 2, dt)[crop]
    cols["yaw_rate"] = savgol(on_grid[:, 5], w, s.sg_order, 1, dt)[crop]
    cols["mocap_valid"] = valid[crop]
    rejected = int(np.count_nonzero(~fresh)) + int(np.count_nonzero(~keep)) + int(np.count_nonzero(~ok))
    return ViconTrack(fit, stamps, int(vicon.stamp.size), rejected, cols)


def estimate_heading_offset(vel_x, vel_y, yaw, mask, u_x, rate: float, min_speed: float = 0.2):
    """Heading offset theta0 (spec 9.2 step 4): the median angle from the Vicon yaw to the direction of travel
    during forward excite segments (`mask`) with speed > min_speed. Returns (theta0, spread, samples,
    sign_resolved).

    Forward and backward travel are folded together by angle doubling: a circular mean, then refined by the
    median of the doubled deviations, so samples drifting sideways do not bias it. The pi ambiguity is resolved
    by the sign of the correlation between the x command `u_x` and the velocity along the estimated heading.
    When that correlation is not sharp (sharpness below 0.1, e.g. no x command), the sign stays unresolved:
    theta0 may then be off by pi, and sign_resolved is False. theta0 is the rigid body's rotation about its own
    z axis relative to the drone (see apply_heading_offset). (0, NaN, 0, False) when there are too few samples."""
    sel = mask & np.isfinite(vel_x) & np.isfinite(vel_y) & np.isfinite(yaw) & (np.hypot(vel_x, vel_y) > min_speed)
    n = int(np.count_nonzero(sel))
    if n < 10:
        return 0.0, math.nan, n, False
    phi = np.arctan2(vel_y[sel], vel_x[sel]) - yaw[sel]
    theta = 0.5 * math.atan2(float(np.mean(np.sin(2 * phi))), float(np.mean(np.cos(2 * phi))))
    theta += 0.5 * float(np.median(np.angle(np.exp(2j * (phi - theta)))))       # the median (spec 9.2 step 4)
    heading = yaw + theta
    v_along = np.where(np.isfinite(vel_x), np.cos(heading) * vel_x + np.sin(heading) * vel_y, 0.0)
    t = np.arange(yaw.size) / rate
    est = xcorr_delay(t, np.nan_to_num(u_x), t, v_along, lag_min=0.0, lag_max=1.2, step=1.0 / rate)
    resolved = math.isfinite(est.peak) and est.sharpness >= 0.1
    if resolved and est.peak < 0:
        theta += math.pi
    theta = math.atan2(math.sin(theta), math.cos(theta))
    dev = 0.5 * np.angle(np.exp(2j * (phi - theta)))
    spread = float(1.4826 * np.median(np.abs(dev)))
    return float(theta), spread, n, bool(resolved)


def apply_heading_offset(roll, pitch, yaw, theta0: float):
    """The drone's attitude from the rigid body's, for a body mounted at theta0 about its own z axis: q_drone =
    q_rb * Rz(theta0), a body-frame rotation, so roll and pitch are corrected too (adding theta0 to yaw alone
    would rotate a tilted attitude about the world z axis instead). `yaw` may be unwrapped; the returned yaw
    stays continuous with it. Returns (roll, pitch, yaw, qw, qx, qy, qz)."""
    qw, qx, qy, qz = euler_to_quat(roll, pitch, yaw)
    c, s = math.cos(theta0 / 2), math.sin(theta0 / 2)
    w, x, y, z = qw * c - qz * s, qx * c + qy * s, qy * c - qx * s, qz * c + qw * s
    r2, p2, y2 = quat_to_euler(x, y, z, w)
    yaw_out = yaw + theta0 + np.angle(np.exp(1j * (y2 - yaw - theta0)))
    return r2, p2, yaw_out, w, x, y, z
