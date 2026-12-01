"""The builder on the recorded fake fixture (spec 11.1): fixture/raw/fixture/fixture_01_ident_short, made by
make_fixture.py (ident_short on the fake backend, mocap_sim defaults: 0.35 s offset, 20 ppm drift, 1 % drops)."""
import copy
import dataclasses
import math
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from tello_dataset.bag import Event, FlightError, Segment, read_flight
from tello_dataset.build import COLUMNS, BuildOptions, build_flight, build_one, flight_window, vicon_settings
from tello_dataset.quality import THRESHOLDS
from tello_dataset.vicon import ViconSettings, quat_to_euler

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


@pytest.mark.parametrize("same_stamp", [True, False])
def test_a_frozen_vicon_source_gives_invalid_rows(raw, same_stamp):
    # 2 s inside the x doublet where the source republishes the sample just before: the same stamp and pose
    # (a cached message on a timer), or a frozen pose under fresh increasing stamps; arrivals are kept
    frozen = copy.deepcopy(raw)
    t0, _ = flight_window(raw)
    v = frozen.vicon
    idx = np.flatnonzero((v.arrival > t0 + 10.5) & (v.arrival < t0 + 12.5))
    before = idx[0] - 1
    if same_stamp:
        v.stamp[idx] = v.stamp[before]
    for k in v.cols:
        v.cols[k][idx] = v.cols[k][before]
    table, q = build_flight(frozen)
    assert q["vicon"]["stamp_mode"] == "source"            # repeats are dropped, not taken for bad stamps
    t = table["t"]
    assert not table["mocap_valid"][(t > 10.51) & (t < 12.49)].any()
    assert q["vicon"]["rejected_pct"] >= 100.0 * idx.size / len(raw.vicon)


def test_vicon_lost_at_mid_flight_fails_the_loss_check(raw):
    cut = copy.deepcopy(raw)
    t0, t1 = flight_window(raw)
    keep = cut.vicon.arrival < (t0 + t1) / 2                # the stream stops half way: no interior gap
    cut.vicon.stamp, cut.vicon.arrival = cut.vicon.stamp[keep], cut.vicon.arrival[keep]
    cut.vicon.cols = {k: c[keep] for k, c in cut.vicon.cols.items()}
    _, q = build_flight(cut)
    assert q["vicon"]["window_invalid_pct"] > 40.0
    assert q["vicon"]["window_invalid_pct"] == pytest.approx(100.0 - q["vicon"]["valid_pct"], abs=1e-3)
    assert q["checks"]["vicon_loss"] is False and q["passed"] is False


@pytest.mark.parametrize("when, fails", [("after_landing", False), ("mid_flight", True)])
def test_only_failsafe_events_within_the_flight_count(raw, when, fails):
    ev = copy.deepcopy(raw)
    t0, t1 = flight_window(raw)
    ev.events.append(Event(t1 + 1.0 if when == "after_landing" else (t0 + t1) / 2, "link_lost", "test"))
    _, q = build_flight(ev)
    assert q["events"]["counts"]["link_lost"] == 1 and q["events"]["failsafe"] == ["link_lost"]
    assert q["events"]["failsafe_in_flight"] == (["link_lost"] if fails else [])
    assert q["checks"]["no_failsafe_events"] is (not fails)


def test_quality_reports_the_window_rate_result_and_heading_source(built):
    _, q = built
    assert q["vicon"]["window_invalid_pct"] == pytest.approx(100.0 - q["vicon"]["valid_pct"], abs=1e-3)
    assert q["vicon"]["window_invalid_pct"] <= THRESHOLDS["vicon_loss_pct"]
    assert q["vicon"]["median_rate_hz"] == pytest.approx(100.0, abs=1.0)
    assert q["result"] == "completed" and q["events"]["failsafe_in_flight"] == []
    assert q["heading"]["theta0_source"] == "estimated"


def test_vicon_settings_override_only_the_recorded_keys(raw):
    base = ViconSettings()
    assert vicon_settings(raw.flight, base) == base                # the fixture predates the recorded settings
    rec = {"vicon": {"topic": "/vicon/tello/pose", "expected_rate": 200.0, "thr_yaw": 0.4}}
    assert vicon_settings(rec, base) == dataclasses.replace(base, expected_rate=200.0, thr_yaw=0.4)
    junk = {"vicon": {"thr_pos": math.nan, "z_floor": None, "expected_rate": "fast", "thr_yaw": True}}
    assert vicon_settings(junk, base) == base
    full = {"vicon": {"expected_rate": 120, "thr_pos": 0.25, "thr_yaw": 0.6, "z_floor": -0.1}}
    assert vicon_settings(full, dataclasses.replace(base, max_gap=0.04)) == ViconSettings(
        expected_rate=120.0, thr_pos=0.25, thr_yaw=0.6, z_floor=-0.1, max_gap=0.04)


def test_the_build_uses_the_recorded_z_floor(raw, built):
    high = copy.deepcopy(raw)
    high.flight["vicon"]["z_floor"] = 0.5                  # the takeoff below 0.5 m is then rejected
    table, q = build_flight(high)
    t = table["t"]
    # the fixture's first Vicon message arrives ~45 ms after takeoff, so check the climb after t = 0.1 s
    assert not table["mocap_valid"][t < 0.5].any() and built[0]["mocap_valid"][(t >= 0.1) & (t < 0.5)].all()
    assert q["vicon"]["rejected_pct"] > built[1]["vicon"]["rejected_pct"]


def test_an_unestimable_heading_uses_the_lab_offset(raw):
    hovering = copy.deepcopy(raw)
    hovering.flight["vicon"]["heading_offset"] = 0.3
    hovering.segments = [dataclasses.replace(s, type="hover") if s.type == "excite" else s
                         for s in hovering.segments]       # no forward excite: theta0 cannot be estimated
    table, q = build_flight(hovering)
    assert q["heading"]["samples"] < 10 and q["heading"]["theta0_source"] == "lab"
    assert q["heading"]["theta0_rad"] == pytest.approx(0.3)
    ok = table["mocap_valid"]
    _, _, yaw_q = quat_to_euler(table["qx"][ok], table["qy"][ok], table["qz"][ok], table["qw"][ok])
    assert float(np.max(np.abs(np.angle(np.exp(1j * (yaw_q - table["yaw"][ok])))))) < 1e-6
