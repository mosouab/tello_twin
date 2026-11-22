"""Reading a recorded flight folder (spec 9.2 step 1), on the fake fixture made by make_fixture.py."""
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from tello_dataset.bag import FlightError, read_flight

FLIGHT = Path(__file__).parent / "data" / "fixture" / "raw" / "fixture" / "fixture_01_ident_short"


@pytest.fixture(scope="module")
def raw():
    return read_flight(FLIGHT)


def test_reader_keeps_stamps_and_arrivals(raw):
    assert raw.flight["flight_id"] == "fixture_01_ident_short" and raw.session["backend"] == "fake"
    assert len(raw.vicon) > 2500 and len(raw.telemetry) > 250 and len(raw.cmd_sent) > 1200
    d = raw.vicon.arrival - raw.vicon.stamp
    assert -0.36 < float(np.median(d)) < -0.34                       # the emulated 0.35 s clock offset
    assert [s.type for s in raw.segments][:3] == ["takeoff", "goto", "sync"] and len(raw.segments) == 12
    assert raw.mocap_sim_config["t0"] is not None and raw.backend_config["cmd_delay"] == 0.6
    assert raw.info["serial"] == "FAKE0001"


def test_reader_errors_are_clear(tmp_path):
    with pytest.raises(FlightError, match="flight.yaml"):
        read_flight(tmp_path)
    (tmp_path / "flight.yaml").write_text("vicon: {topic: /v}\n")
    with pytest.raises(FlightError, match="no bag"):
        read_flight(tmp_path)


def test_events_and_segments_before_start_stamp_are_ignored(tmp_path, raw):
    dst = tmp_path / "raw" / "s" / FLIGHT.name
    shutil.copytree(FLIGHT, dst)
    rec = yaml.safe_load((dst / "flight.yaml").read_text())
    rec["start_stamp"] = raw.segments[3].stamp                       # as if segments 0-2 were replayed history
    (dst / "flight.yaml").write_text(yaml.safe_dump(rec))
    assert [s.index for s in read_flight(dst).segments] == list(range(3, 12))


def test_a_bag_split_into_several_files_reads_the_same(tmp_path, raw):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from make_fixture import trim                           # the fixture tool's MCAP copier (mcap only, no ROS)

    dst = tmp_path / "raw" / "s" / FLIGHT.name
    (dst / "bag").mkdir(parents=True)
    shutil.copy(FLIGHT / "flight.yaml", dst / "flight.yaml")
    bag = FLIGHT / "bag"
    trim(bag, dst / "bag" / "part_0.mcap", ["/vicon/tello/pose", "/tello/status"])
    trim(bag, dst / "bag" / "part_1.mcap", ["/tello/telemetry", "/tello/cmd_sent", "/tello/cmd", "/tello/events",
                                            "/tello/flight/segment", "/tello/info", "/sim/mocap_sim/config",
                                            "/sim/backend/config"])
    split = read_flight(dst)
    assert len(split.vicon) == len(raw.vicon) and len(split.telemetry) == len(raw.telemetry)
    assert np.array_equal(split.vicon.arrival, raw.vicon.arrival) and len(split.segments) == len(raw.segments)


def test_split_files_are_read_in_receive_time_order(tmp_path, raw):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from make_fixture import trim                       # the fixture tool's MCAP copier (mcap only, no ROS)
    from tello_dataset.bag import TOPICS

    dst = tmp_path / "raw" / "s" / FLIGHT.name
    (dst / "bag").mkdir(parents=True)
    shutil.copy(FLIGHT / "flight.yaml", dst / "flight.yaml")
    topics = [raw.flight["vicon"]["topic"], *TOPICS]
    mid = int(np.median(raw.vicon.arrival) * 1e9)
    trim(FLIGHT / "bag", dst / "bag" / "bag_2.mcap", topics, until=mid)       # first half of the flight
    trim(FLIGHT / "bag", dst / "bag" / "bag_10.mcap", topics, since=mid)      # second half, but sorts first by name
    split = read_flight(dst)
    assert np.array_equal(split.vicon.arrival, raw.vicon.arrival)
    assert np.all(np.diff(split.telemetry.arrival) >= 0) and len(split.telemetry) == len(raw.telemetry)
