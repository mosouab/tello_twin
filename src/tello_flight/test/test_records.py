"""flight.yaml / session.yaml helpers (spec section 8)."""
import yaml

from tello_flight.records import session_record, software_version, write_yaml


def test_session_record_has_the_operator_and_drone(monkeypatch):
    monkeypatch.setenv("FASTRTPS_DEFAULT_PROFILES_FILE", "/etc/fastdds_lab.xml")
    rec = session_record(session="s", backend="fake", drone_info={"serial": "FAKE0001", "sdk": "fake"},
                         lab_file="/lab.yaml", lab_name="lab", operator="ops",
                         lab_sha256="abc123", lab_data={"lab": {"name": "lab"}})
    assert rec["operator"] == "ops" and rec["drone"] == {"serial": "FAKE0001", "sdk": "fake"}
    assert rec["lab_sha256"] == "abc123" and rec["lab"] == {"lab": {"name": "lab"}}
    assert rec["dds_profile"] == "/etc/fastdds_lab.xml"
    assert session_record(session="s", backend="fake", drone_info={}, lab_file="", lab_name="")["operator"] == ""


def test_write_yaml_is_atomic(tmp_path):
    path = tmp_path / "a" / "flight.yaml"
    write_yaml(path, {"k": 1})
    assert yaml.safe_load(path.read_text()) == {"k": 1}
    assert not list(path.parent.glob("*.tmp"))


def test_software_version_outside_git(tmp_path):
    assert software_version(str(tmp_path)) == "unversioned"
