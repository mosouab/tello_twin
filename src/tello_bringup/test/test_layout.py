import copy
from pathlib import Path

import pytest
import yaml

from tello_bringup.layout import check_plan, next_flight_id, parse_start_xy, record_topics, session_dir
from tello_core.lab import load_lab, parse_lab
from tello_core.plan import load_plan, parse_plan

HERE = Path(__file__).parent
PKG = HERE.parent
LAB = load_lab(HERE / "data" / "lab_test.yaml")


def test_session_dir_layout(tmp_path):
    assert session_dir(str(tmp_path), "fake", "2026-11-21_a") == tmp_path.resolve() / "fake" / "raw" / "2026-11-21_a"
    assert session_dir(str(tmp_path), "sim", "s").parts[-3] == "sim"
    assert session_dir(str(tmp_path), "sdk", "s").parts[-3] == "real"
    with pytest.raises(ValueError):
        session_dir(str(tmp_path), "gazebo", "s")
    with pytest.raises(ValueError):
        session_dir(str(tmp_path), "fake", "../escape")


def test_flight_ids_increment(tmp_path):
    assert next_flight_id(tmp_path, "s", "p") == "s_01_p"
    (tmp_path / "s_01_p").mkdir()
    (tmp_path / "s_07_other").mkdir()
    (tmp_path / "unrelated").mkdir()
    assert next_flight_id(tmp_path, "s", "p") == "s_08_p"


def test_record_topics():
    real = record_topics(str(PKG / "config" / "record_topics.yaml"), LAB, "sdk")
    fake = record_topics(str(PKG / "config" / "record_topics.yaml"), LAB, "fake")
    sim = record_topics(str(PKG / "config" / "record_topics.yaml"), LAB, "sim")
    assert "/tello/cmd_sent" in real and "/vicon/tello/pose" in real and "/sim/truth/odom" not in real
    assert "/clock" not in real
    assert "/sim/mocap_sim/config" in fake and len(fake) == len(set(fake))
    assert "/clock" not in fake
    assert "/sim/mocap_sim/config" in sim and "/sim/truth/odom" in sim and "/clock" in sim
    assert len(sim) == len(set(sim))


def test_check_plan_uses_lab_limits():
    assert not check_plan(load_plan(HERE / "data" / "too_fast.yaml"), LAB).ok


def test_record_topics_uses_vrpn_effective_topic():
    data = copy.deepcopy(LAB.raw_data)
    data["mocap"]["source"] = "vrpn"
    data["mocap"]["rigid_body"] = "tello_real"
    vrpn_lab = parse_lab(data)
    topics = record_topics(str(PKG / "config" / "record_topics.yaml"), vrpn_lab, "sdk")
    assert "/vrpn_mocap/tello_real/pose" in topics and "/vicon/tello/pose" not in topics


def test_parse_start_xy_and_check_plan_start():
    assert parse_start_xy("") is None
    assert parse_start_xy("0.5, -0.3") == (0.5, -0.3, 0.0)
    for bad in ("0.5", "0.5,0.2,0.1", "a,b", "nan,0.0"):
        with pytest.raises(ValueError):
            parse_start_xy(bad)
    step = parse_plan({"name": "s", "limits": {"stick_max": [0.3] * 4}, "segments": [
        {"type": "takeoff"},
        {"type": "excite", "axes": ["x"], "signal": "step", "amplitude": 0.3, "duration": 2.0},
        {"type": "land"}]})
    assert check_plan(step, LAB, start=(0.0, 0.0, 0.0)).ok
    assert not check_plan(step, LAB, start=(1.8, 0.0, 0.0)).ok


def test_fastdds_lab_xml_is_valid_xml():
    import xml.etree.ElementTree as ET
    root = ET.parse(PKG / "config" / "fastdds_lab.xml").getroot()
    assert root.tag.endswith("profiles")
