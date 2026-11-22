"""The builder on the recorded fake fixture (spec 11.1): fixture/raw/fixture/fixture_01_ident_short, made by
make_fixture.py (ident_short on the fake backend, mocap_sim defaults: 0.35 s offset, 20 ppm drift, 1 % drops)."""
import copy
import math
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from tello_dataset.bag import Event, FlightError, Segment, read_flight
from tello_dataset.build import COLUMNS, BuildOptions, build_flight, build_one, flight_window
from tello_dataset.vicon import quat_to_euler

FLIGHT = Path(__file__).parent / "data" / "fixture" / "raw" / "fixture" / "fixture_01_ident_short"


@pytest.fixture(scope="module")
def raw():
    return read_flight(FLIGHT)


@pytest.fixture(scope="module")
def built(raw):
    return build_flight(raw)


def test_table_layout(built):
    table, q = built
    assert list(table) == [name for name, _ in COLUMNS]
    n = table["t"].size
    assert n == q["rows"] and all(table[k].size == n for k in table)
    assert table["t"][0] == 0.0 and np.allclose(np.diff(table["t"]), 0.01)
    assert table["flight_state"][0] == 2 and set(np.unique(table["flight_state"])) <= {2, 3, 4}
    assert table["mocap_valid"].mean() > 0.95 and table["tel_valid"].mean() > 0.95
    assert sorted(set(table["segment_index"].tolist())) == list(range(12))
    goto = table["segment_type"] == "goto"
    assert table["closed_loop"][goto].all() and not table["closed_loop"][~goto].any()


def test_quality_recovers_the_fake(built):
    _, q = built
    assert q["vicon"]["stamp_mode"] == "source" and q["vicon"]["jitter_p95_ms"] < 5.0
    assert abs(q["sim"]["vicon"]["offset_error_ms"]) < 2.0
    assert abs(q["sim"]["telemetry"]["error_ms"]) < 30.0             # spec 1.1 criterion 1 tolerance
    for axis in ("x", "y", "z", "yaw"):
        c = q["sim"]["cmd_to_motion"][axis]
        assert abs(c["delay_error_pct"]) < 10.0 and abs(c["gain_error_pct"]) < 10.0, (axis, c)
    assert abs(q["heading"]["theta0_rad"]) < 0.02 and q["heading"]["samples"] > 20
    assert q["heading"]["sign_resolved"] is True and q["vicon"]["merged"] == 0
    assert q["battery"]["start"] == 100.0 and q["events"]["failsafe"] == []
    # mocap_sim's default 1 % drops in bursts lose about 3 % of the frames: above the 2 % threshold (spec 9.4)
    assert q["checks"]["vicon_loss"] is False and q["passed"] is False
    assert all(q["checks"][k] for k in ("vicon_jitter", "telemetry_sharpness", "battery_end", "no_failsafe_events"))


def test_unusable_stamps_use_the_fallback(raw, built):
    zeroed = copy.deepcopy(raw)
    zeroed.vicon.stamp[:] = 0.0                                      # stamp_mode none
    table, q = build_flight(zeroed)
    assert q["vicon"]["stamp_mode"] == "fallback" and q["vicon"]["offset_s"] is None
    ref = built[0]
    both = table["mocap_valid"] & ref["mocap_valid"]
    assert both.mean() > 0.95
    # the fake's frames are up to 5 ms irregular (truth comes from a 200 Hz loop), so the frame-clock mapping
    # differs from the stamps by a few ms; while flying that is a few mm at most
    flying = both & (table["flight_state"] == 3)
    for axis in "xyz":
        assert float(np.max(np.abs(table[f"pos_{axis}"][flying] - ref[f"pos_{axis}"][flying]))) < 0.003


def test_heading_offset_is_estimated_and_removed(raw, built):
    turned = copy.deepcopy(raw)
    c = turned.vicon.cols
    half = 0.15                                                      # rotate the rigid body by +0.3 rad in yaw
    qz, qw = c["qz"].copy(), c["qw"].copy()
    c["qw"], c["qz"] = qw * math.cos(half) - qz * math.sin(half), qz * math.cos(half) + qw * math.sin(half)
    table, q = build_flight(turned)
    assert q["heading"]["theta0_rad"] == pytest.approx(-0.3, abs=0.02)
    ok = table["mocap_valid"] & built[0]["mocap_valid"]
    assert float(np.max(np.abs(table["yaw"][ok] - built[0]["yaw"][ok]))) < 0.03
    _, _, yaw_q = quat_to_euler(table["qx"][ok], table["qy"][ok], table["qz"][ok], table["qw"][ok])
    assert float(np.max(np.abs(np.angle(np.exp(1j * (yaw_q - table["yaw"][ok])))))) < 1e-6


def test_long_vicon_gap_is_invalid_short_one_bridged(raw):
    holed = copy.deepcopy(raw)
    t0, _ = flight_window(raw)
    a = holed.vicon.arrival
    cut = ((a > t0 + 8.0) & (a < t0 + 8.2)) | ((a > t0 + 12.0) & (a < t0 + 12.025))
    holed.vicon.stamp, holed.vicon.arrival = holed.vicon.stamp[~cut], a[~cut]
    holed.vicon.cols = {k: v[~cut] for k, v in holed.vicon.cols.items()}
    table, _ = build_flight(holed)
    t = table["t"]
    assert not table["mocap_valid"][(t > 8.06) & (t < 8.14)].any()
    assert np.isnan(table["pos_x"][(t > 8.06) & (t < 8.14)]).all()
    assert table["mocap_valid"][(t > 12.005) & (t < 12.02)].all()


def test_build_one_writes_parquet_deterministically(tmp_path):
    q1 = build_one(FLIGHT, tmp_path / "a")
    build_one(FLIGHT, tmp_path / "b")
    name = f"{q1['flight_id']}.parquet"
    assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    qname = f"{q1['flight_id']}.quality.json"
    assert (tmp_path / "a" / qname).read_bytes() == (tmp_path / "b" / qname).read_bytes()
    t = pq.read_table(tmp_path / "a" / name)
    assert t.column_names == [n for n, _ in COLUMNS] and t.num_rows == q1["rows"]
    assert t.schema.metadata[b"flight_id"] == q1["flight_id"].encode()


def test_build_one_refuses_to_write_into_raw(tmp_path):
    dst = tmp_path / "raw" / "s" / FLIGHT.name
    shutil.copytree(FLIGHT, dst)
    with pytest.raises(FlightError, match="raw tree"):
        build_one(dst, dst.parent / "processed")


def test_rate_option(raw):
    table, q = build_flight(raw, BuildOptions(rate=50.0))
    assert np.allclose(np.diff(table["t"]), 0.02) and q["rate_hz"] == 50.0
    with pytest.raises(ValueError):
        BuildOptions(rate=0.0)


def test_truncation_is_credited_to_the_cut_excite_segment(raw):
    cut = copy.deepcopy(raw)
    ex = next(i for i, s in enumerate(cut.segments) if s.type == "excite")
    t = (cut.segments[ex].stamp + cut.segments[ex + 1].stamp) / 2
    # as the runner publishes a cut: the recenter goto first, then the event, in the same tick
    cut.segments.insert(ex + 1, Segment(t, 99, "goto", "recenter", True, "{}"))
    cut.events.append(Event(t + 0.0005, "segment_truncated", cut.flight["flight_id"]))
    _, q = build_flight(cut)
    flags = [(s["type"], s["name"], s["truncated"]) for s in q["segments"]]
    assert flags[ex] == ("excite", cut.segments[ex].name, True)
    assert flags[ex + 1] == ("goto", "recenter", False)
    assert sum(f[2] for f in flags) == 1
