# Tello Flight Dataset Structure

This document explains the on-disk layout, file formats, coordinate conventions, and column schema produced by the Tello twin data stack (`tello_bringup` + `tello_dataset`).

The `dataset/` folder lives at the repository root and is **git-ignored** (never committed).

---

## 1. Directory Layout

```text
dataset/
└── <source>/                              # real | sim | fake
    ├── raw/                               # IMMUTABLE source of truth (never modified by builder)
    │   └── <session>/                     # e.g. 2026-12-01_session01 or sim_demo
    │       ├── session.yaml               # session metadata, lab.yaml snapshot, DDS/RMW info
    │       ├── clock_check.yaml           # Vicon stream timing check (rate, drops, offset, jitter, drift)
    │       └── <flight_id>/               # e.g. sim_demo_01_ident_short
    │           ├── flight.yaml            # per-flight provenance, plan hash, start_stamp, result
    │           └── bag/                   # ROS 2 rosbag2 MCAP recording
    │               ├── metadata.yaml
    │               └── bag_0.mcap
    └── processed/
        └── v1.0/                          # versioned output from `python3 -m tello_dataset`
            ├── <flight_id>.parquet        # 100 Hz time-aligned table (52 columns, zstd-compressed)
            ├── <flight_id>.quality.json   # alignment metrics, delays, FOPDT fits, events, pass/fail checks
            ├── manifest.csv               # one summary row per flight
            ├── splits.yaml                # train / val / test split by flight (never by sample)
            └── README.md                  # auto-generated dataset card
```

- **Sources:** `real` (`backend:=sdk`), `sim` (`backend:=sim`, Gazebo Harmonic), and `fake` (`backend:=fake`, in-process dynamics). All three produce the exact same processed schema, so identification and digital-twin code runs identically on simulated and real data.
- **Immutability:** `tello_dataset` refuses to write inside `raw/`. You can regenerate `processed/vX.Y/` at any time without re-flying.

---

## 2. Raw Layer (`raw/<session>/`)

### `session.yaml`
Written once by the first flight in a session. Records:
- `session`, `created` (ISO-8601), `backend`, `operator`, `drone` (`serial`, `sdk`);
- `lab_file`, `lab_name`, `lab_sha256`, and the full `lab` configuration snapshot (volumes, limits, safety, preflight, Vicon settings, hardware setup);
- `dds_profile`, `ros_domain_id`, `rmw`.

### `clock_check.yaml`
Written by `clock_check` on session shutdown. Reports sliding-window Vicon health (`frames`, `span_s`, `rate_hz`, `dropped_pct`, `offset_ms`, `jitter_ms`, `drift_ppm`, `stamps_usable`, `age_s`, pass/fail `checks`).

### `<flight_id>/flight.yaml`
Written by `flight_runner` at start and updated on completion/abort. Records:
- `flight_id`, `session`, `started`, `ended`, `start_stamp` (ROS clock seconds when the runner started; captured lazily under `use_sim_time`), `result` (`completed` or `aborted:<reason>`);
- `plan`: `path`, `name`, `sha256`, `seed`, `volume_shrink`, `stick_max`;
- `backend`, `lab` (`name`, `path`, `sha256`), `drone`, `battery` (`start`, `end`);
- `vicon`: `source`, `topic`, `type`, `rigid_body`, `marker_layout`, `expected_rate`, `thr_pos`, `thr_yaw`, `z_floor`, `heading_offset` (the builder reads these back so offline processing matches what flew);
- `volume`, `limits`, `setup`, `software` (git commit SHA), `notes`, `segments`, `events`, `safety_event_count`.

### `<flight_id>/bag/` (MCAP rosbag2)
Recorded topics (defined in `src/tello_bringup/config/record_topics.yaml`):
- **Always recorded (`common`):** `/tello/cmd`, `/tello/cmd_sent`, `/tello/telemetry`, `/tello/telemetry_raw`, `/tello/status`, `/tello/events`, `/tello/info`, `/tello/flight/segment`, `/tello/mocap/pose`, `/tello/mocap/odom`, `/diagnostics`, `/rosout`, plus the raw Vicon topic from `lab.yaml` (`mocap.raw_topic` or `/vrpn_mocap/<rigid_body>/pose`).
- **Simulated backends (`fake` and `sim`):** `/sim/truth/odom`, `/sim/backend/config`, `/sim/mocap_sim/config`.
- **Gazebo Harmonic only (`sim`):** `/clock` (recorded with `--use-sim-time`).

---

## 3. Processed Layer (`processed/v1.0/`)

### 3.1 `<flight_id>.parquet` (52 Columns)

Each flight is resampled onto a uniform grid from **takeoff** (first airborne `/tello/status` at or after `start_stamp`) to **landing** (first non-airborne status after takeoff), at **100 Hz** by default (`--rate`). Files use `zstd` compression and embed `flight_id` and `builder` in Parquet schema metadata.

#### Time, Segment & State Labels (7 columns)
| Column | Type | Units / Meaning |
|---|---|---|
| `t` | `float64` | Seconds since takeoff (`0.00, 0.01, 0.02, ...`), exact uniform grid |
| `t_abs` | `float64` | Laptop epoch time in seconds (sim time in `backend:=sim`) |
| `segment_index` | `int32` | Zero-based flight-plan segment index (`-1` before the first segment) |
| `segment_type` | `string` | `takeoff` \| `goto` \| `sync` \| `excite` \| `arena` \| `hover` \| `land` |
| `closed_loop` | `bool` | `True` for feedback segments (`goto`, `arena`); `False` for open-loop (`excite`, `sync`, `hover`, …). **Filter `closed_loop == False` for open-loop system identification.** |
| `flight_state` | `int8` | `TelloStatus` enum: `0` DISCONNECTED, `1` LANDED, `2` TAKING_OFF, `3` FLYING, `4` LANDING, `5` EMERGENCY |
| `cmd_source` | `string` | Active command owner: `none` \| `runner` \| `hold` \| `safety` |

#### Commands (8 columns)
All stick values are normalised to `[-1, 1]` in **REP 103 FLU** (`+x` forward, `+y` left, `+z` up, `+yaw` counter-clockwise).

| Column | Type | Units / Meaning |
|---|---|---|
| `cmd_sent_x`, `cmd_sent_y`, `cmd_sent_z`, `cmd_sent_yaw` | `float64` | **Primary model input:** stick actually transmitted to the drone (post-clamp, post-SDK-rounding, post-safety override), held between `/tello/cmd_sent` stamps |
| `cmd_req_x`, `cmd_req_y`, `cmd_req_z`, `cmd_req_yaw` | `float64` | Stick requested by `flight_runner` on `/tello/cmd` (`NaN` if no request for > `0.1 s`) |

#### Vicon Ground Truth (21 columns)
Aligned to the laptop clock, validated offline (frozen-frame rejection + bidirectional jump filter), interpolated across gaps `≤ 50 ms`, differentiated with a 0.15 s order-2 Savitzky-Golay filter, and heading-corrected by `θ0`.

| Column | Type | Units / Meaning |
|---|---|---|
| `pos_x`, `pos_y`, `pos_z` | `float64` | Position in metres, **arena frame** |
| `qw`, `qx`, `qy`, `qz` | `float64` | Unit orientation quaternion (body → arena), heading-corrected by `θ0` |
| `roll`, `pitch`, `yaw` | `float64` | ZYX Euler angles in radians (REP 103: roll right-wing-down `+`, pitch nose-down `+`, yaw CCW `+`); `yaw` is **unwrapped** and heading-corrected |
| `vel_x`, `vel_y`, `vel_z` | `float64` | Linear velocity in m/s, **arena frame** |
| `velh_x`, `velh_y`, `velh_z` | `float64` | Linear velocity in m/s, **heading frame** (horizontal velocity rotated by `yaw` into the drone's forward/left axes; `velh_z == vel_z`) |
| `yaw_rate` | `float64` | Yaw angular velocity in rad/s (CCW `+`) |
| `acc_x`, `acc_y`, `acc_z` | `float64` | Linear acceleration in m/s², **arena frame** |
| `mocap_valid` | `bool` | `True` where Vicon is valid; rows inside gaps > `50 ms` (or before/after the Vicon stream) have `mocap_valid == False` and `NaN` kinematics |

#### Onboard SDK Telemetry (16 columns)
Time-shifted by the estimated telemetry delay (`quality.json` → `telemetry.delay_ms`) and converted from Tello FRD to **REP 103 FLU** (`tello_core.sdk`: keeps `x`, negates `y` and `z`).

| Column | Type | Units / Meaning |
|---|---|---|
| `tel_roll`, `tel_pitch`, `tel_yaw` | `float64` | Attitude in rad (delay-corrected; `tel_yaw` unwrapped over finite samples; quantised to 1° in SDK) |
| `tel_vel_x`, `tel_vel_y`, `tel_vel_z` | `float64` | Onboard optical-flow/IMU velocity in m/s (quantised to 0.1 m/s) |
| `tel_acc_x`, `tel_acc_y`, `tel_acc_z` | `float64` | Specific force in m/s² (rest `tel_acc_z ≈ +9.81 m/s²`) |
| `tel_height` | `float64` | Onboard relative height (`h`) in m (cm resolution) |
| `tel_tof` | `float64` | Downward Time-of-Flight range (`tof`) in m (cm resolution; `0.10 m` floor on ground) |
| `tel_baro` | `float64` | Raw SDK barometer value (unconverted) |
| `tel_battery` | `float64` | Battery percentage `%` (zero-order held up to `1.0 s`) |
| `tel_temp_low`, `tel_temp_high` | `float64` | Board min/max temperature in °C (held up to `1.0 s`) |
| `tel_valid` | `bool` | `True` where telemetry is valid (gaps > `0.3 s` become `False` / `NaN`) |

---

### 3.2 `<flight_id>.quality.json`

Structured per-flight audit report containing:
- **Metadata:** `flight_id`, `session`, `started`, `backend`, `plan`, `result`, `builder`, `rate_hz`, `rows`, `duration_s`.
- **`vicon`:** `stamp_mode` (`source` or `fallback`), `offset_s`, `drift_ppm`, `period_s`, `median_rate_hz`, `jitter_p95_ms`, `frames`, `dropped_pct`, `merged`, `rejected_pct`, `loss_pct`, `valid_pct`, `window_invalid_pct`.
- **`telemetry`:** `delay_ms`, `sharpness`, per-signal lags/peaks (`yaw_rate`, `vel_z`, `height`), `valid_pct`.
- **`heading`:** `theta0_rad`, `spread_rad`, `samples`, `sign_resolved`, `theta0_source` (`estimated` \| `lab` \| `default`).
- **`cmd_to_motion`:** per-axis (`x`, `y`, `z`, `yaw`) quick first-order-plus-delay (FOPDT) diagnostic fit on open-loop segments (`sync`, `excite`, `hover`): `delay_s`, `gain`, `rate`, `r2`, `rows`.
- **`battery`:** `start`, `end`.
- **`events`:** `counts`, `failsafe`, `failsafe_in_flight`.
- **`segments`:** list of every segment with `index`, `type`, `name`, `closed_loop`, `t_start`, `duration`, `truncated`.
- **`sim`** *(fake & sim only)*: injected ground-truth delays/offsets/gains and recovery errors (`offset_error_ms`, `drift_error_ppm`, `telemetry.error_ms`, per-axis FOPDT errors).
- **`checks` & `passed`:** flights that fail any threshold are **flagged, never deleted**:

| Check | Threshold | Pass condition |
|---|---|---|
| `vicon_jitter` | `5.0 ms` | `vicon.jitter_p95_ms <= 5.0` |
| `vicon_loss` | `2.0 %` | `max(loss_pct, window_invalid_pct) <= 2.0` |
| `telemetry_sharpness` | `0.5` | `telemetry.sharpness >= 0.5` |
| `battery_end` | `20.0 %` | `battery.end >= 20.0` |
| `no_failsafe_events` | `[]` | no `volume_hard_land`, `mocap_lost_land`, or `link_lost` within `[takeoff, landing]` |

*(Note: in `fake`/`sim`, `mocap_sim`'s default 1% burst drops lose ~2.5–3% of frames, so demo flights are intentionally flagged on `vicon_loss` unless `drop_prob` is lowered.)*

---

### 3.3 `manifest.csv`, `splits.yaml`, and `README.md`

- **`manifest.csv`:** one row per flight derived from `*.quality.json` (`flight_id`, `source`, `session`, `started`, `plan`, `duration_s`, `battery_start`, `battery_end`, `passed`, `failed_checks`, `stamp_mode`, `vicon_jitter_p95_ms`, `vicon_loss_pct`, `telemetry_delay_ms`, `telemetry_sharpness`, `theta0_rad`, plus `delay_*` and `gain_*` for `x`, `y`, `z`, `yaw`).
- **`splits.yaml`:** deterministic `train` / `val` / `test` lists partitioned **strictly by flight** (preventing time-series leakage across splits). Once written, `tello_dataset split` refuses to overwrite it unless `--force` is passed.
- **`README.md`:** auto-generated dataset card summarising flight count, total flight hours, column schema, alignment method, and known limitations.

---

## 4. Building and Loading the Dataset

### Build commands (run from repo root)
```bash
# Build one flight
scripts/in_jazzy.sh "python3 -m tello_dataset build dataset/sim/raw/<session>/<flight_id> --out dataset/sim/processed/v1.0"

# Build all flights for a source, then generate manifest, dataset card, and splits
scripts/in_jazzy.sh "python3 -m tello_dataset build-all dataset/sim/raw --out dataset/sim/processed/v1.0"
scripts/in_jazzy.sh "python3 -m tello_dataset manifest dataset/sim/processed/v1.0"
scripts/in_jazzy.sh "python3 -m tello_dataset split dataset/sim/processed/v1.0 --seed 0 --val 0.15 --test 0.15"
```

### Reading in Python
```python
import json, yaml
import pyarrow.parquet as pq

out = "dataset/sim/processed/v1.0"
splits = yaml.safe_load(open(f"{out}/splits.yaml"))
fid = splits["train"][0]

table = pq.read_table(f"{out}/{fid}.parquet")
df = table.to_pandas()                       # or use table["velh_x"].to_numpy()
quality = json.load(open(f"{out}/{fid}.quality.json"))

# Filter to valid, open-loop samples for system identification
open_loop = df[df["mocap_valid"] & ~df["closed_loop"]]
```

### Exporting a flight to CSV (for quick inspection)
```bash
scripts/in_jazzy.sh "python3 -c 'import pyarrow.parquet as pq, pyarrow.csv as pc; pc.write_csv(pq.read_table(\"dataset/sim/processed/v1.0/<flight_id>.parquet\"), \"/tmp/flight.csv\")'"
```
