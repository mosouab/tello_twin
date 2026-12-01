# Tello Digital Twin — System Architecture

This document provides block schematics of the entire Tello digital twin stack (ROS 2 Jazzy + Gazebo Harmonic): runtime dataflow, package boundaries, safety/state machine, offline time-alignment pipeline, and how Milestone 2 (identification, twin synchronisation, and supervision) plugs into the same data contract.

---

## 1. End-to-End Block Schematic

```mermaid
flowchart TD
    subgraph CFG["Configuration & Pre-Flight Gate"]
        LAB["lab.yaml\n(volumes, limits, safety, Vicon)"]
        PLAN["Flight Plan YAML\n(takeoff -> sync -> excite -> arena -> land)"]
        DRY["tello_core.dry_run\n(mandatory fake-model pre-flight check)"]
        LAB --> DRY
        PLAN --> DRY
    end

    subgraph AUTO["Autonomy & Operator Control"]
        RUNNER["flight_runner\n(RunnerCore + Executor + Goto/Arena + Signals)"]
        CONSOLE["safety_console\n(steady-clock TTY: H / R / Space / E / T)"]
    end

    DRY -->|"pass (exit 0)"| RUNNER
    LAB --> RUNNER

    subgraph CORE_HUB["Single Safety & Control Hub"]
        NODE["tello_node (50 Hz loop)\nDroneCore + FlightStateMachine + Safety Rules\nPriority: Emergency > Safety > Hold > Runner"]
    end

    LAB --> NODE
    RUNNER -->|"/tello/cmd (TwistStamped)"| NODE
    RUNNER -->|"/tello/takeoff, /tello/land"| NODE
    CONSOLE -->|"/tello/hold, /tello/land, /tello/emergency, /tello/takeoff"| NODE
    CONSOLE -->|"/flight_runner/abort"| RUNNER
    NODE -->|"/tello/status, /tello/events, /tello/info"| RUNNER
    NODE -->|"/tello/status, /tello/events"| CONSOLE

    subgraph BACKENDS["Swappable Drone Backends (I/O only)"]
        SDK["SdkBackend\n(UDP 8889/8890 via wlan1)"]
        SIMB["SimBackend\n(tello_core.sim.SimController)"]
        FAKE["FakeBackend\n(tello_core.fake.FakeDynamics)"]
    end

    NODE -->|"rc a b c d / takeoff / land / emergency"| SDK
    NODE -->|"rc a b c d / takeoff / land / emergency"| SIMB
    NODE -->|"rc a b c d / takeoff / land / emergency"| FAKE

    subgraph PLANT["Physical Drone or Simulation"]
        TELLO["Real Tello EDU\n(SDK 2.0, 192.168.10.1)"]
        GZ["Gazebo Harmonic + ros_gz_bridge\n(tello_sim: 87 g quadcopter + arena.sdf, 2 ms step)"]
    end

    SDK <-->|"UDP 8889 cmd / UDP 8890 state (10 Hz)"| TELLO
    SIMB -->|"/sim/cmd_vel, /sim/enable"| GZ
    GZ -->|"/sim/truth/odom (100 Hz), /clock"| SIMB

    subgraph MOCAP["Motion Capture & Timing"]
        VICON_REAL["Lab Vicon Source\n(lab ROS node OR vrpn_mocap :3883)"]
        MSIM["mocap_sim\n(noise, bursts, 0.35 s offset, 20 ppm drift)"]
        ADAPT["mocap_adapter\n(MocapTracker: frozen + jump filter, vel)"]
        CCHK["clock_check\n(rate, drops, offset, jitter, drift)"]
    end

    GZ -->|"/sim/truth/odom (pose)"| MSIM
    FAKE -->|"/sim/truth/odom"| MSIM
    VICON_REAL -->|"/vicon/tello/pose (source stamps)"| ADAPT
    VICON_REAL -->|"/vicon/tello/pose"| CCHK
    MSIM -->|"/vicon/tello/pose (emulated stamps)"| ADAPT
    MSIM -->|"/vicon/tello/pose"| CCHK
    ADAPT -->|"/tello/mocap/odom (arena frame)"| NODE
    ADAPT -->|"/tello/mocap/odom"| RUNNER

    subgraph REC["Recording (Immutable Raw Data)"]
        BAG["ros2 bag record (MCAP)\n/tello/cmd_sent, /vicon/..., /tello/telemetry,\n/tello/status, /tello/events, /tello/flight/segment, /clock"]
        META["session.yaml + flight.yaml + clock_check.yaml"]
        RAW["dataset/<source>/raw/<session>/<flight_id>/"]
    end

    NODE -->|"/tello/cmd_sent, /tello/telemetry, /tello/status, /tello/events"| BAG
    RUNNER -->|"/tello/flight/segment"| BAG
    ADAPT -->|"/tello/mocap/pose, /tello/mocap/odom, /diagnostics"| BAG
    CCHK --> META
    RUNNER --> META
    BAG --> RAW
    META --> RAW

    subgraph OFFLINE["Offline Dataset Builder (ROS-free)"]
        DS["tello_dataset\n(build / build-all / manifest / split)"]
        PROC["dataset/<source>/processed/v1.0/\n*.parquet (52 cols, 100 Hz) + *.quality.json\nmanifest.csv + splits.yaml + README.md"]
    end

    RAW --> DS
    DS --> PROC

    subgraph M2["Milestone 2 (Next — Digital Twin & Supervision)"]
        IDENT["System Identification\n(Grey-box, KNODE, LSTM, Neural ODE\n+ 1 s / 5 s / 10 s rollout benchmark)"]
        TWIN["Live Twin & Supervision\n(EKF / Observer + Residual Fault Detection)"]
    end

    PROC -.-> IDENT
    IDENT -.-> TWIN
    NODE -.-> TWIN
    ADAPT -.-> TWIN
```

### Quick Plain-Text Overview
```text
lab.yaml + plan.yaml --> dry_run (gate)
                             |
  safety_console ----+--> flight_runner --(/tello/cmd)--> tello_node (50 Hz safety hub)
  (H/R/Space/E/T)    |        ^                               |          ^
                     +--------+                               v          |
                                                [ SdkBackend | SimBackend | FakeBackend ]
                                                       |          |              |
                                                  Real Tello   Gazebo (87g)   In-process
                                                       |          |              |
                                                  Lab Vicon / mocap_sim ---------+
                                                       |
                                                       v
                                             mocap_adapter + clock_check
                                                       |
                                                       v
                                        ros2 bag (MCAP) + flight/session YAML
                                                       |
                                                       v
                                          tello_dataset (ROS-free offline)
                                                       |
                                                       v
                                   Parquet (100 Hz, 52 cols) + quality.json + splits
                                                       |
                                                       v
                                  [Milestone 2: SysID -> EKF Twin -> Supervision]
```

---

## 2. Package Architecture & ROS-Free Boundary

All decision logic, safety rules, signal generation, clock alignment, and dataset construction live in **pure Python packages with zero ROS imports** (`tello_core`, `tello_dataset`). ROS 2 nodes are thin message/service wrappers around them.

```mermaid
flowchart LR
    subgraph PURE["Pure Python (ZERO rclpy / ROS imports)"]
        CORE["tello_core\nsticks, sdk, safety, flight_state,\nfake, sim, signals, control, plan,\nexecutor, dry_run, drone, runner,\nmocap, sync, lab"]
        DATASET["tello_dataset\nbag (mcap_ros2), vicon, telemetry,\nresample, build, quality, catalog, cli"]
        CORE --> DATASET
    end

    subgraph ROS_IF["Interfaces & Sim Assets"]
        IFACE["tello_interfaces\nTelloTelemetry, TelloStatus,\nTelloEvent, FlightSegment"]
        SIMPKG["tello_sim\nmodels/tello/model.sdf (87 g)\nworlds/arena.sdf (6x6x3 m, 2 ms)\nconfig/bridge.yaml"]
    end

    subgraph ROS_NODES["Thin ROS 2 Nodes"]
        DRV["tello_driver\ntello_node, backends (sdk/sim/fake),\nfake_tello_udp, tello_bench"]
        MOC["tello_mocap\nmocap_adapter, mocap_sim, clock_check"]
        FLT["tello_flight\nflight_runner, safety_console,\nplans/*.yaml"]
    end

    subgraph LAUNCH["Orchestration & Config"]
        BRING["tello_bringup\nsession.launch.py, flight.launch.py,\nsim.launch.py, lab.yaml,\nrecord_topics.yaml, fastdds_lab.xml"]
    end

    CORE --> DRV
    IFACE --> DRV
    CORE --> MOC
    DRV --> MOC
    CORE --> FLT
    IFACE --> FLT
    DRV --> FLT

    DRV --> BRING
    MOC --> BRING
    FLT --> BRING
    SIMPKG --> BRING
```

---

## 3. Safety Layer & Flight State Machine (`tello_node` / `tello_core`)

Every backend (`sdk`, `sim`, `fake`) shares the exact same `DroneCore`, `FlightStateMachine`, and `safety.evaluate()` rules. All safety ages are computed from **arrival times on the laptop's monotonic clock** (sim time under `use_sim_time`), never from message header stamps.

```mermaid
stateDiagram-v2
    [*] --> DISCONNECTED
    DISCONNECTED --> LANDED : first telemetry (on ground & not airborne on disconnect)
    DISCONNECTED --> LANDING : first telemetry (airborne on disconnect OR z >= land_z -> reconnect_land)

    LANDED --> TAKING_OFF : /tello/takeoff (preflight OK, hold=false, battery >= 30%, mocap >= 90% rate, recording)
    TAKING_OFF --> FLYING : takeoff_done (or timeout/error -> LANDING if airborne else LANDED)
    FLYING --> LANDING : /tello/land OR failsafe LAND rule
    TAKING_OFF --> LANDING : /tello/land OR failsafe LAND rule
    LANDING --> LANDED : land_done OR Vicon z < 0.15 m for 1.0 s

    DISCONNECTED --> EMERGENCY : /tello/emergency
    LANDED --> EMERGENCY : /tello/emergency
    TAKING_OFF --> EMERGENCY : /tello/emergency
    FLYING --> EMERGENCY : /tello/emergency
    LANDING --> EMERGENCY : /tello/emergency
    EMERGENCY --> LANDED : /tello/reset (sticky until explicit reset)

    LANDED --> DISCONNECTED : link lost
    TAKING_OFF --> DISCONNECTED : link lost (remembers airborne_on_disconnect)
    FLYING --> DISCONNECTED : link lost (remembers airborne_on_disconnect)
    LANDING --> DISCONNECTED : link lost (remembers airborne_on_disconnect)
```

### Command Priority & Safety Rules
1. **Priority order:** `EMERGENCY` (motor cut, stop keepalive) > **Safety rules** (override sticks or land) > **Hold** (`H` key / `/tello/hold`, zeroes sticks & aborts runner) > **Runner** (`/tello/cmd`).
2. **Default safety thresholds (`lab.yaml`):**
   - **Command watchdog:** zero sticks after `0.3 s` (`watchdog_hover`), land after `5.0 s` (`watchdog_land`).
   - **Vicon loss:** zero sticks after `0.5 s` (`mocap_lost_hover`), land after `1.5 s` (`mocap_lost_land`); frozen Vicon frames are rejected before updating pose age.
   - **Telemetry loss:** land after `1.0 s` (`link_lost`).
   - **Battery:** refuse takeoff `< 30 %`, land `≤ 15 %` (`battery_land`).
   - **Flight volume:** zero sticks if predicted `p + v * (0.7 + 0.5 s)` leaves `hard_box` (`volume_predicted`); land immediately if `p` leaves `hard_box` (`volume_hard_land`). Runner truncates `excite` and recenters before `soft_box`.
3. **Keepalive gating:** `rc` is transmitted and `/tello/cmd_sent` is published only when `send_sticks` is true (suppressed in `DISCONNECTED`/`EMERGENCY` so Tello's 15 s hardware auto-land stays active) and the backend send succeeds.

---

## 4. Three-Clock Alignment Pipeline (`tello_dataset`)

Real flights combine **three unsynchronised clocks**: the laptop (reference), the Vicon computer, and the Tello onboard controller. `tello_dataset` aligns them offline onto one uniform 100 Hz grid:

```mermaid
flowchart LR
    BAG["MCAP Bag\n(raw Vicon, cmd_sent, telemetry, status, segments)"]

    BAG --> V1["1. Vicon Clock Alignment\nLower-envelope Huber line fit\n(arrival - stamp)\nor frame-clock fallback"]
    V1 --> V2["2. Offline Validation\nReject frozen frames\nBidirectional jump filter\nInterpolate gaps <= 50 ms"]
    V2 --> V3["3. Kinematics & Heading\nSavitzky-Golay (0.15 s, ord 2)\nUnwrap yaw, estimate theta0\nRotate to heading frame (velh)"]

    BAG --> T1["4. Telemetry Delay\nCross-correlate yaw_rate,\nvel_z, height vs Vicon\n(sharpness-weighted median)"]
    T1 --> T2["5. Shift & Resample\nShift telemetry stamps by lag\nFlag gaps > 0.3 s invalid"]

    BAG --> C1["6. Commands & Labels\nZero-order hold cmd_sent\nAttach segment_type, closed_loop,\nflight_state, cmd_source"]

    V3 --> GRID["7. Uniform 100 Hz Grid\n(takeoff -> landing)\n52-column Parquet + quality.json"]
    T2 --> GRID
    C1 --> GRID
```

---

## 5. Coordinate & Sign Conventions

| Signal | Frame / Convention | Notes |
|---|---|---|
| **Sticks (`/tello/cmd`, `/tello/cmd_sent`)** | **REP 103 FLU**, `[-1, 1]` | `+x` forward, `+y` left, `+z` up, `+yaw` CCW |
| **SDK `rc a b c d`** | Tello SDK, `[-100, 100]` | `a = -round(100*y)`, `b = round(100*x)`, `c = round(100*z)`, `d = -round(100*yaw)` |
| **SDK telemetry (`tello_core.sdk`)** | FRD → **REP 103 FLU** | Keeps `x` (`roll`, `vgx`, `agx`), negates `y` (`pitch`, `vgy`, `agy`) and `z` (`yaw`, `vgz`, `agz`) |
| **`/tello/mocap/odom`** | **Arena frame** (all backends) | Pose + twist in `arena` frame |
| **`/sim/truth/odom`** | `fake`: arena frame; `sim`: **body frame (`tello`)** | Bridged directly from Gazebo `OdometryPublisher` (Spec §18.1) |

For the complete processed dataset schema, see [dataset-structure.md](dataset-structure.md). For the binding design specification and amendments, see [2026-11-21-tello-dataset-stack-design.md](design/2026-11-21-tello-dataset-stack-design.md).
