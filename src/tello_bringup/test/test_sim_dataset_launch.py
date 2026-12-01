"""Launch test (spec 1.1 criterion 1, 11.1): the full Gazebo Harmonic chain flies ident_short and records a bag;
the dataset builder turns it into Parquet and recovers what the simulation injected: the Vicon clock offset
(within 2 ms) and the telemetry delay (within 30 ms).
"""
import math
import os
import secrets
import tempfile
import unittest
from pathlib import Path

import launch
import launch_testing
import launch_testing.actions
import pyarrow.parquet as pq
import pytest
import yaml
from ament_index_python.packages import get_package_share_directory
from launch.launch_description_sources import PythonLaunchDescriptionSource
from mcap.reader import make_reader

from tello_dataset.build import COLUMNS, build_one
from tello_driver.testing import Probe, isolate_domain

isolate_domain()

HERE = Path(__file__).parent
SHARE = Path(get_package_share_directory("tello_bringup"))
LAB = str(HERE / "data" / "lab_test.yaml")
PLAN = str(Path(get_package_share_directory("tello_flight")) / "plans" / "ident_short.yaml")
ROOT = Path(tempfile.mkdtemp(prefix="tello_sim_dataset_launch_"))
SESSION = "sim_ds"
FLIGHT = ROOT / "sim" / "raw" / SESSION / f"{SESSION}_01_ident_short"
OUT = ROOT / "sim" / "processed" / "v1.0"
GZ_PARTITION = f"tello_sim_ds_{os.getpid()}_{secrets.token_hex(4)}"


@pytest.mark.launch_test
def generate_test_description():
    def include(name, **args):
        return launch.actions.IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(SHARE / "launch" / name)),
            launch_arguments={k: str(v) for k, v in args.items()}.items())
    return launch.LaunchDescription([
        include("session.launch.py", backend="sim", session=SESSION, lab_file=LAB, console="none",
                gui="false", dataset_root=ROOT, gz_partition=GZ_PARTITION),
        launch.actions.TimerAction(period=5.0, actions=[
            include("flight.launch.py", plan=PLAN, backend="sim", session=SESSION, lab_file=LAB,
                    dataset_root=ROOT, shutdown_on_exit="false")]),
        launch_testing.actions.ReadyToTest()])


class TestSimFlight(unittest.TestCase):
    def test_flight_completes(self):
        p = Probe()
        try:
            flight = FLIGHT / "flight.yaml"

            def load_flight():
                return yaml.safe_load(flight.read_text()) if flight.exists() else {}

            def result():
                return load_flight().get("result")

            assert p.wait_for(lambda: result() not in (None, "running"), 180.0), result()
            data = load_flight()
            assert data.get("result") == "completed", data
            start_stamp = data.get("start_stamp")
            assert isinstance(start_stamp, (int, float)) and not isinstance(start_stamp, bool) and start_stamp > 0.0, (
                f"expected positive float start_stamp, got {start_stamp!r}")
        finally:
            p.close()


@launch_testing.post_shutdown_test()
class TestSimDataset(unittest.TestCase):
    def test_bag_records_clock_and_builder_recovers_sim(self):
        mcap_files = sorted((FLIGHT / "bag").glob("*.mcap"))
        assert mcap_files, f"no .mcap files found in {FLIGHT / 'bag'}"
        clock_msgs = 0
        for path in mcap_files:
            with open(path, "rb") as f:
                reader = make_reader(f)
                for _schema, channel, _message in reader.iter_messages(topics=["/clock"]):
                    if channel.topic == "/clock":
                        clock_msgs += 1
        assert clock_msgs > 0, "expected /clock messages in recorded MCAP bag"

        q = build_one(FLIGHT, OUT)
        print("quality:", q)
        assert q["vicon"]["stamp_mode"] == "source" and q["checks"]["vicon_jitter"]
        sim = q["sim"]
        assert abs(sim["vicon"]["offset_error_ms"]) < 2.0, sim["vicon"]
        assert abs(sim["telemetry"]["error_ms"]) < 30.0, sim["telemetry"]

        table = pq.read_table(OUT / f"{q['flight_id']}.parquet")
        assert table.column_names == [name for name, _ in COLUMNS] and table.num_rows == q["rows"]
        valid = sum(table.column("mocap_valid").to_pylist())
        assert valid > 0.90 * table.num_rows, (valid, table.num_rows)

        roll = table.column("roll").to_pylist()
        pitch = table.column("pitch").to_pylist()
        assert max(abs(x) for x in pitch if math.isfinite(x)) > 0.01
        assert max(abs(x) for x in roll if math.isfinite(x)) > 0.01

        cc_path = FLIGHT.parent / "clock_check.yaml"
        assert cc_path.exists()
        cc = yaml.safe_load(cc_path.read_text())
        report = cc.get("report")
        assert isinstance(report, dict), cc
        assert report["stamps_usable"] is True, report
        assert report["jitter_ms"] < 5.0, report
