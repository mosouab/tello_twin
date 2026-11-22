"""Read one recorded flight folder (spec 8 and 9.2 step 1): its MCAP bag, flight.yaml and session.yaml.

ROS-free: messages are decoded with mcap_ros2 from the schemas stored in the bag, so custom tello_interfaces
messages need no ROS install. Every series keeps both the header stamp and the bag receive time ("arrival").
Only the topics the builder uses are decoded (TOPICS plus the flight's raw Vicon topic). /sim/truth/odom is not
read: recovery is checked against the injected values in the config topics.

    flight = read_flight("dataset/fake/raw/<session>/<flight_id>")
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

TELEMETRY_FIELDS = ("roll", "pitch", "yaw", "vel_x", "vel_y", "vel_z", "acc_x", "acc_y", "acc_z", "height",
                    "tof", "baro", "battery", "temp_low", "temp_high", "motor_time")
STICK_AXES = ("x", "y", "z", "yaw")
TOPICS = ("/tello/telemetry", "/tello/cmd_sent", "/tello/cmd", "/tello/status", "/tello/events",
          "/tello/flight/segment", "/tello/info", "/sim/mocap_sim/config", "/sim/backend/config")


class FlightError(ValueError):
    """The flight folder cannot be read or lacks a required topic."""


@dataclass
class Series:
    """One topic: `stamp` (header stamp, s), `arrival` (bag receive time, s) and named columns."""
    stamp: np.ndarray
    arrival: np.ndarray
    cols: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.stamp.size)

    @staticmethod
    def empty(names=()) -> "Series":
        return Series(np.empty(0), np.empty(0), {n: np.empty(0) for n in names})


@dataclass(frozen=True)
class Event:
    stamp: float
    type: str
    detail: str


@dataclass(frozen=True)
class Segment:
    stamp: float
    index: int
    type: str
    name: str
    closed_loop: bool
    params: str


@dataclass
class RawFlight:
    path: Path
    flight: dict                     # flight.yaml
    session: dict                    # session.yaml of the parent folder ({} if absent)
    vicon: Series                    # raw Vicon topic: x y z qx qy qz qw
    telemetry: Series                # TELEMETRY_FIELDS
    cmd_sent: Series                 # x y z yaw
    cmd: Series                      # x y z yaw (requested by the runner)
    status: Series                   # state, hold, cmd_source (object)
    events: list[Event]              # replayed history from earlier flights removed (spec 15.15)
    segments: list[Segment]
    mocap_sim_config: dict | None    # last /sim/mocap_sim/config
    backend_config: dict | None      # last /sim/backend/config
    info: dict | None                # last /tello/info


def _stamp(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _pose(type_name: str, msg):
    if type_name.endswith("TransformStamped"):
        p, q = msg.transform.translation, msg.transform.rotation
    elif type_name.endswith("Odometry"):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
    else:
        p, q = msg.pose.position, msg.pose.orientation
    return (p.x, p.y, p.z, q.x, q.y, q.z, q.w)


def _series(rows: list, names: tuple[str, ...], dtype=float) -> Series:
    if not rows:
        return Series.empty(names)
    stamp = np.array([r[0] for r in rows], dtype=float)
    arrival = np.array([r[1] for r in rows], dtype=float)
    cols = {n: np.array([r[2][i] for r in rows], dtype=dtype) for i, n in enumerate(names)}
    return Series(stamp, arrival, cols)


def _load_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise FlightError(f"cannot read {path}: {e}") from e
    if not isinstance(data, dict):
        raise FlightError(f"{path}: not a mapping")
    return data


def read_flight(flight_dir) -> RawFlight:
    """Read a flight folder (dataset/<source>/raw/<session>/<flight_id>/ with bag/ and flight.yaml)."""
    path = Path(flight_dir)
    flight = _load_yaml(path / "flight.yaml")
    session = _load_yaml(path.parent / "session.yaml") if (path.parent / "session.yaml").exists() else {}
    bags = sorted((path / "bag").glob("*.mcap"))
    if not bags:
        raise FlightError(f"{path}: no bag/*.mcap")
    vicon_topic = flight.get("vicon", {}).get("topic")
    if not vicon_topic:
        raise FlightError(f"{path}/flight.yaml: vicon.topic missing")

    by_topic: dict[str, list] = {}
    for bag in bags:
        with open(bag, "rb") as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])
            for schema, channel, message, msg in reader.iter_decoded_messages(
                    topics=[vicon_topic, *TOPICS], log_time_order=True):
                by_topic.setdefault(channel.topic, []).append((schema.name, message.log_time * 1e-9, msg))
    for msgs in by_topic.values():          # files are read in name order (bag_10 sorts before bag_2):
        msgs.sort(key=lambda r: r[1])       # restore receive-time order per topic across all files

    def rows(topic):
        return by_topic.get(topic, [])

    vic = [(_stamp(m.header), a, _pose(t, m)) for t, a, m in rows(vicon_topic)]
    if not vic:
        raise FlightError(f"{path}: no messages on the Vicon topic {vicon_topic}")
    tel = [(_stamp(m.header), a, tuple(getattr(m, n) for n in TELEMETRY_FIELDS)) for _, a, m in
           rows("/tello/telemetry")]
    sticks = lambda topic: [(_stamp(m.header), a, (m.twist.linear.x, m.twist.linear.y, m.twist.linear.z,  # noqa: E731
                                                   m.twist.angular.z)) for _, a, m in rows(topic)]
    st_rows = [(_stamp(m.header), a, (m.state, m.hold, m.cmd_source)) for _, a, m in rows("/tello/status")]
    status = _series(st_rows, ("state", "hold", "cmd_source"), dtype=object)
    status.cols["state"] = status.cols["state"].astype(np.int64)
    status.cols["hold"] = status.cols["hold"].astype(bool)

    start = flight.get("start_stamp")
    cut = -math.inf if start is None else float(start)
    events = [Event(_stamp(m.header), m.type, m.detail) for _, _, m in rows("/tello/events")
              if _stamp(m.header) >= cut]
    segments = sorted((Segment(_stamp(m.header), int(m.index), m.type, m.name, bool(m.closed_loop), m.params_json)
                       for _, _, m in rows("/tello/flight/segment") if _stamp(m.header) >= cut),
                      key=lambda s: s.stamp)

    def last_yaml(topic):
        msgs = rows(topic)
        if not msgs:
            return None
        data = yaml.safe_load(msgs[-1][2].data)
        return data if isinstance(data, dict) else None

    return RawFlight(path=path, flight=flight, session=session,
                     vicon=_series(vic, ("x", "y", "z", "qx", "qy", "qz", "qw")),
                     telemetry=_series(tel, TELEMETRY_FIELDS),
                     cmd_sent=_series(sticks("/tello/cmd_sent"), STICK_AXES),
                     cmd=_series(sticks("/tello/cmd"), STICK_AXES),
                     status=status, events=events, segments=segments,
                     mocap_sim_config=last_yaml("/sim/mocap_sim/config"),
                     backend_config=last_yaml("/sim/backend/config"), info=last_yaml("/tello/info"))
