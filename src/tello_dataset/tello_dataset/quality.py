"""quality.json content (spec 9.3) and the pass thresholds (spec 9.4). A failed threshold flags the flight; the
builder never deletes anything."""
from __future__ import annotations

import collections
import math

import numpy as np

from . import __version__

THRESHOLDS = {"vicon_jitter_p95_ms": 5.0, "vicon_loss_pct": 2.0, "telemetry_sharpness": 0.5,
              "battery_end_pct": 20.0}
FAILSAFE_EVENTS = ("volume_hard_land", "mocap_lost_land", "link_lost")


def _num(x, digits: int = 6):
    """JSON-safe number: None for NaN/inf, plain Python types, rounded for stable output."""
    if x is None:
        return None
    x = float(x)
    return round(x, digits) if math.isfinite(x) else None


def _first_last(values) -> tuple:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return (float(v[0]), float(v[-1])) if v.size else (None, None)


def sim_recovery(raw, vt, tel_delay, fits) -> dict | None:
    """Fake/sim only: the injected values (/sim/mocap_sim/config, /sim/backend/config) and the recovery errors."""
    out = {}
    m, fit = raw.mocap_sim_config, vt.fit
    if m:
        vic = {"clock_offset_s": m.get("clock_offset"), "clock_drift_ppm": m.get("clock_drift_ppm"),
               "delay_s": m.get("delay"), "stamp_mode": m.get("stamp_mode")}
        if fit.mode == "source" and m.get("t0") is not None:
            dr = float(m["clock_drift_ppm"]) * 1e-6
            t_true = (vt.stamps - float(m["clock_offset"]) + dr * float(m["t0"])) / (1.0 + dr)
            err = float(np.median(fit.times - t_true))
            vic.update(time_error_ms=_num(err * 1e3, 3),
                       offset_error_ms=_num((err - float(m["delay"])) * 1e3, 3),
                       drift_error_ppm=_num((fit.b - (1.0 / (1.0 + dr) - 1.0)) * 1e6, 3))
        out["vicon"] = vic
    b = raw.backend_config
    if b:
        true_delay = b.get("telemetry_delay")
        out["telemetry"] = {"delay_s": true_delay,
                            "error_ms": _num((tel_delay.lag - true_delay) * 1e3, 3) if true_delay is not None
                            else None}
        gains, cmd_delay = b.get("K"), b.get("cmd_delay")
        if gains and cmd_delay:
            out["cmd_to_motion"] = {}
            for i, axis in enumerate(("x", "y", "z", "yaw")):
                f = fits[axis]
                out["cmd_to_motion"][axis] = {
                    "delay_s": cmd_delay, "gain": gains[i],
                    "delay_error_pct": _num(100.0 * (f.delay - cmd_delay) / cmd_delay, 2),
                    "gain_error_pct": _num(100.0 * (f.gain - gains[i]) / gains[i], 2)}
    return out or None


def quality_report(raw, vt, table: dict, heading: tuple, tel_delay, tel_per: dict, fits: dict, rate: float,
                   window: tuple[float, float]) -> dict:
    fit = vt.fit
    rejected_pct = 100.0 * vt.rejected / vt.received if vt.received else 0.0
    loss_pct = fit.dropped_pct + rejected_pct
    valid_pct = 100.0 * float(np.mean(table["mocap_valid"]))
    window_invalid_pct = 100.0 * float(np.mean(~table["mocap_valid"]))
    median_rate_hz = 1.0 / fit.period if fit.period > 0.0 else math.nan
    battery_start, battery_end = _first_last(table["tel_battery"])
    fy = raw.flight.get("battery", {}) or {}
    battery_start = fy.get("start") if battery_start is None else battery_start
    battery_end = fy.get("end") if battery_end is None else battery_end
    t_start, t_end = window
    counts = collections.Counter(e.type for e in raw.events)
    failsafe = sorted(t for t in counts if t in FAILSAFE_EVENTS)
    failsafe_in_flight = sorted({e.type for e in raw.events
                                 if e.type in FAILSAFE_EVENTS and t_start <= e.stamp <= t_end})
    # Only excite segments are cut short, and the runner announces the recenter goto before it publishes the
    # segment_truncated event, so each event belongs to the latest excite segment started at or before it.
    truncated = set()
    for e in raw.events:
        if e.type == "segment_truncated":
            cut = [i for i, s in enumerate(raw.segments) if s.type == "excite" and s.stamp <= e.stamp]
            if cut:
                truncated.add(cut[-1])
    segments = []
    for i, s in enumerate(raw.segments):
        end = raw.segments[i + 1].stamp if i + 1 < len(raw.segments) else t_end
        segments.append({"index": s.index, "type": s.type, "name": s.name, "closed_loop": s.closed_loop,
                         "t_start": _num(s.stamp - t_start, 3), "duration": _num(end - s.stamp, 3),
                         "truncated": i in truncated})
    theta0, spread, n_theta, sign_resolved, theta0_source = heading
    checks = {
        "vicon_jitter": fit.jitter_p95 * 1e3 <= THRESHOLDS["vicon_jitter_p95_ms"],
        "vicon_loss": max(loss_pct, window_invalid_pct) <= THRESHOLDS["vicon_loss_pct"],
        "telemetry_sharpness": tel_delay.sharpness >= THRESHOLDS["telemetry_sharpness"],
        "battery_end": battery_end is not None and battery_end >= THRESHOLDS["battery_end_pct"],
        "no_failsafe_events": not failsafe_in_flight,
    }
    return {
        "flight_id": raw.flight.get("flight_id", raw.path.name),
        "session": raw.flight.get("session"),
        "started": raw.flight.get("started"),
        "backend": raw.flight.get("backend"),
        "plan": (raw.flight.get("plan") or {}).get("name"),
        "result": raw.flight.get("result"),
        "builder": f"tello_dataset {__version__}",
        "rate_hz": rate,
        "rows": int(table["t"].size),
        "duration_s": _num(t_end - t_start, 3),
        "vicon": {"stamp_mode": fit.mode, "offset_s": _num(fit.a), "drift_ppm": _num(fit.drift_ppm, 3),
                  "period_s": _num(fit.period, 9), "median_rate_hz": _num(median_rate_hz, 3),
                  "jitter_p95_ms": _num(fit.jitter_p95 * 1e3, 3),
                  "frames": fit.frames, "dropped_pct": _num(fit.dropped_pct, 3), "merged": fit.merged,
                  "rejected_pct": _num(rejected_pct, 3), "loss_pct": _num(loss_pct, 3),
                  "valid_pct": _num(valid_pct, 3), "window_invalid_pct": _num(window_invalid_pct, 3)},
        "telemetry": {"delay_ms": _num(tel_delay.lag * 1e3, 3), "sharpness": _num(tel_delay.sharpness, 3),
                      "signals": {k: {"lag_ms": _num(e.lag * 1e3, 3), "peak": _num(e.peak, 3),
                                      "sharpness": _num(e.sharpness, 3)} for k, e in tel_per.items()},
                      "valid_pct": _num(100.0 * float(np.mean(table["tel_valid"])), 3)},
        "heading": {"theta0_rad": _num(theta0), "spread_rad": _num(spread), "samples": n_theta,
                    "sign_resolved": bool(sign_resolved), "theta0_source": theta0_source},
        "cmd_to_motion": {a: {"delay_s": _num(f.delay, 3), "gain": _num(f.gain, 4), "rate": _num(f.rate, 4),
                              "r2": _num(f.r2, 4), "rows": f.rows} for a, f in fits.items()},
        "battery": {"start": _num(battery_start, 2), "end": _num(battery_end, 2)},
        "events": {"counts": dict(sorted(counts.items())), "failsafe": failsafe,
                   "failsafe_in_flight": failsafe_in_flight},
        "segments": segments,
        "sim": sim_recovery(raw, vt, tel_delay, fits),
        "thresholds": THRESHOLDS,
        "checks": checks,
        "passed": all(checks.values()),
    }
