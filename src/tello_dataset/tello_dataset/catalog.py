"""Dataset catalogue of a processed folder (spec 9.3): manifest.csv, splits.yaml and the README.md dataset card.

All three are derived from the <flight_id>.quality.json files, so they can be regenerated at any time. Splits
are by flight, never by sample, and an existing splits.yaml is never overwritten unless asked.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from . import __version__
from .bag import FlightError
from .build import COLUMNS

SOURCES = {"fake": "fake", "sim": "sim", "sdk": "real"}
AXES = ("x", "y", "z", "yaw")
MANIFEST_FIELDS = (["flight_id", "source", "session", "started", "plan", "duration_s", "battery_start",
                    "battery_end", "passed", "failed_checks", "stamp_mode", "vicon_jitter_p95_ms", "vicon_loss_pct",
                    "telemetry_delay_ms", "telemetry_sharpness", "theta0_rad"]
                   + [f"{k}_{a}" for a in AXES for k in ("delay", "gain")])

# Units and meaning of every output column, for the dataset card (spec 9.3).
COLUMN_DOCS = {
    "t": "s since takeoff, laptop clock (sim: sim time)", "t_abs": "s, laptop epoch",
    "segment_index": "flight-plan segment (-1 before the first)", "segment_type": "takeoff | goto | sync | ...",
    "closed_loop": "true for goto and arena (Vicon feedback)",
    "flight_state": "TelloStatus state: 0 disconnected, 1 landed, 2 taking off, 3 flying, 4 landing, 5 emergency",
    "cmd_source": "none | runner | hold | safety", "mocap_valid": "Vicon pose valid (gaps over 50 ms are invalid)",
    "tel_valid": "telemetry valid (gaps over 0.3 s are invalid)",
}
for _a in AXES:
    COLUMN_DOCS[f"cmd_sent_{_a}"] = "stick actually sent, normalised [-1, 1] (REP 103 axes)"
    COLUMN_DOCS[f"cmd_req_{_a}"] = "stick requested by the runner, normalised (NaN when none for 0.1 s)"
for _a in "xyz":
    COLUMN_DOCS[f"pos_{_a}"] = "m, arena frame"
    COLUMN_DOCS[f"vel_{_a}"] = "m/s, arena frame"
    COLUMN_DOCS[f"velh_{_a}"] = "m/s, heading frame"
    COLUMN_DOCS[f"acc_{_a}"] = "m/s^2, arena frame"
for _a in "wxyz":
    COLUMN_DOCS[f"q{_a}"] = "orientation quaternion, heading-corrected"
COLUMN_DOCS.update({"roll": "rad", "pitch": "rad", "yaw": "rad, unwrapped, heading-corrected",
                    "yaw_rate": "rad/s"})
for _n in ("roll", "pitch", "yaw"):
    COLUMN_DOCS[f"tel_{_n}"] = "rad, SDK telemetry, delay-corrected"
for _n in ("vel_x", "vel_y", "vel_z"):
    COLUMN_DOCS[f"tel_{_n}"] = "m/s, SDK telemetry (axes per tello_core.sdk), delay-corrected"
for _n in ("acc_x", "acc_y", "acc_z"):
    COLUMN_DOCS[f"tel_{_n}"] = "m/s^2, SDK telemetry, delay-corrected"
COLUMN_DOCS.update({"tel_height": "m, SDK h", "tel_tof": "m, SDK tof", "tel_baro": "SDK baro value, unconverted (as TelloTelemetry)",
                    "tel_battery": "%, held", "tel_temp_low": "degC, held", "tel_temp_high": "degC, held"})


def load_quality(processed_dir) -> list[dict]:
    """Every <flight_id>.quality.json in the folder, sorted by flight id. FlightError if the folder is missing
    or a file is not a quality report."""
    folder = Path(processed_dir)
    if not folder.is_dir():
        raise FlightError(f"{folder}: no such processed folder")
    qs = []
    for p in sorted(folder.glob("*.quality.json")):
        try:
            q = json.loads(p.read_text(encoding="utf-8"))
        except ValueError as e:
            raise FlightError(f"{p}: not valid JSON ({e})") from e
        if not (isinstance(q, dict) and isinstance(q.get("flight_id"), str)):
            raise FlightError(f"{p}: not a tello_dataset quality report (no flight_id)")
        qs.append(q)
    return sorted(qs, key=lambda q: q["flight_id"])


def manifest_row(q: dict) -> dict:
    fits = q.get("cmd_to_motion", {})
    row = {"flight_id": q["flight_id"], "source": SOURCES.get(q.get("backend"), q.get("backend")),
           "session": q.get("session"), "started": q.get("started"), "plan": q.get("plan"),
           "duration_s": q.get("duration_s"), "battery_start": q["battery"]["start"],
           "battery_end": q["battery"]["end"], "passed": q["passed"],
           "failed_checks": ";".join(sorted(k for k, ok in q["checks"].items() if not ok)),
           "stamp_mode": q["vicon"]["stamp_mode"], "vicon_jitter_p95_ms": q["vicon"]["jitter_p95_ms"],
           "vicon_loss_pct": q["vicon"]["loss_pct"], "telemetry_delay_ms": q["telemetry"]["delay_ms"],
           "telemetry_sharpness": q["telemetry"]["sharpness"], "theta0_rad": q["heading"]["theta0_rad"]}
    for a in AXES:
        row[f"delay_{a}"] = fits.get(a, {}).get("delay_s")
        row[f"gain_{a}"] = fits.get(a, {}).get("gain")
    return row


def write_manifest(processed_dir) -> Path:
    """manifest.csv: one row per flight (spec 9.3). Empty cells for unknown values."""
    rows = []
    for q in load_quality(processed_dir):
        try:
            rows.append(manifest_row(q))
        except (KeyError, TypeError, AttributeError) as e:
            raise FlightError(f"{q['flight_id']}: incomplete quality report (missing {e})") from e
    path = Path(processed_dir) / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return path


def write_card(processed_dir) -> Path:
    """README.md: the dataset card (spec 9.3), generated from the quality files."""
    qs = load_quality(processed_dir)
    n_pass = sum(q["passed"] for q in qs)
    hours = sum(q.get("duration_s") or 0.0 for q in qs) / 3600.0
    sources = sorted({SOURCES.get(q.get("backend"), str(q.get("backend"))) for q in qs})
    lines = [
        "# Tello flight dataset", "",
        f"Built by tello_dataset {__version__}. {len(qs)} flights ({n_pass} pass the quality thresholds), "
        f"{hours:.2f} h of flight, sources: {', '.join(sources) or 'none'}.", "",
        "## Files", "",
        "- `<flight_id>.parquet`: one row per grid time (default 100 Hz), takeoff to landing.",
        "- `<flight_id>.quality.json`: alignment, delays, heading offset, command-to-motion fits, events, checks.",
        "- `manifest.csv`: one row per flight. `splits.yaml`: train/val/test lists by flight.", "",
        "## Columns", "", "| Column | Type | Units / meaning |", "|---|---|---|"]
    lines += [f"| `{name}` | {typ} | {COLUMN_DOCS.get(name, '')} |" for name, typ in COLUMNS]
    lines += [
        "", "## Method", "",
        "- Vicon stamps are mapped to the laptop clock from the lower envelope of arrival minus stamp (robust "
        "line fit); without usable stamps, from a frame clock rebuilt from the arrival times.",
        "- Vicon is validated offline (jump filter forward and backward); gaps up to 50 ms are interpolated.",
        "- Derivatives: Savitzky-Golay, 0.15 s window, order 2. Yaw is unwrapped and corrected by the heading "
        "offset theta0 estimated from forward excite segments.",
        "- Telemetry delay: cross-correlation of yaw rate, vertical speed and height against Vicon, combined by "
        "the sharpness-weighted median; telemetry is shifted by it.",
        "- Commands are held between their stamps. `cmd_sent` is what was actually sent to the drone.", "",
        "## Known limitations", "",
        "- The Vicon processing delay (a few ms) is not corrected.",
        "- Clock drift is poorly determined on flights shorter than about a minute.",
        "- SDK telemetry is quantised (deg, dm/s, cm) and its axis signs depend on the hand-carry check.",
        "- Flights that fail a quality check are flagged in the manifest, never removed.", ""]
    path = Path(processed_dir) / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_splits(processed_dir, seed: int = 0, val: float = 0.15, test: float = 0.15, passed_only: bool = False,
                 force: bool = False) -> Path:
    """splits.yaml with fixed train/val/test lists of flight ids (spec 9.3), shuffled with `seed`. Refuses to
    replace an existing file unless `force`."""
    if not (0.0 <= val and 0.0 <= test and val + test < 1.0):
        raise ValueError("split: need val >= 0, test >= 0 and val + test < 1")
    path = Path(processed_dir) / "splits.yaml"
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; splits are fixed once written (use --force to replace)")
    ids = [q["flight_id"] for q in load_quality(processed_dir) if q.get("passed") or not passed_only]
    if not ids:
        raise ValueError(f"split: no {'passing ' if passed_only else ''}flights in {processed_dir}")
    order = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]
    n_test, n_val = int(round(test * len(ids))), int(round(val * len(ids)))
    data = {"seed": seed, "passed_only": passed_only, "test": sorted(order[:n_test]),
            "val": sorted(order[n_test:n_test + n_val]), "train": sorted(order[n_test + n_val:])}
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path
