"""Launch test (spec 11.1, integration): the full fake chain flies ident_short and records a bag; the dataset
builder turns it into Parquet and recovers what the fake injected: the Vicon clock (offset within 2 ms), the
telemetry delay (within 30 ms, spec 1.1 criterion 1), and the command delay and gain of every axis (within 10 %,
spec 11.1). A 28 s flight is too short to measure the 20 ppm drift, so drift is not checked here."""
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

from tello_dataset.build import COLUMNS, build_one
from tello_driver.testing import Probe, isolate_domain

isolate_domain()

HERE = Path(__file__).parent
SHARE = Path(get_package_share_directory("tello_bringup"))
LAB = str(HERE / "data" / "lab_test.yaml")
PLAN = str(Path(get_package_share_directory("tello_flight")) / "plans" / "ident_short.yaml")
ROOT = Path(tempfile.mkdtemp(prefix="tello_dataset_launch_"))
SESSION = "ds_session"
FLIGHT = ROOT / "fake" / "raw" / SESSION / f"{SESSION}_01_ident_short"
OUT = ROOT / "fake" / "processed" / "v1.0"


@pytest.mark.launch_test
def generate_test_description():
    def include(name, **args):
        return launch.actions.IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(SHARE / "launch" / name)),
            launch_arguments={k: str(v) for k, v in args.items()}.items())
    return launch.LaunchDescription([
        include("session.launch.py", backend="fake", session=SESSION, lab_file=LAB, console="none",
                dataset_root=ROOT),
        launch.actions.TimerAction(period=2.0, actions=[
            include("flight.launch.py", plan=PLAN, backend="fake", session=SESSION, lab_file=LAB,
                    dataset_root=ROOT, shutdown_on_exit="false")]),
        launch_testing.actions.ReadyToTest()])


class TestFlight(unittest.TestCase):
    def test_flight_completes(self):
        p = Probe()
        try:
            flight = FLIGHT / "flight.yaml"

            def result():
                return yaml.safe_load(flight.read_text()).get("result") if flight.exists() else None

            assert p.wait_for(lambda: result() not in (None, "running"), 150.0), result()
            assert result() == "completed"
        finally:
            p.close()


@launch_testing.post_shutdown_test()
class TestDataset(unittest.TestCase):
    def test_builder_recovers_the_fake(self):
        q = build_one(FLIGHT, OUT)
        print("quality:", q)
        assert q["vicon"]["stamp_mode"] == "source" and q["checks"]["vicon_jitter"]
        sim = q["sim"]
        assert abs(sim["vicon"]["offset_error_ms"]) < 2.0
        assert abs(sim["telemetry"]["error_ms"]) < 30.0
        for axis in ("x", "y", "z", "yaw"):
            c = sim["cmd_to_motion"][axis]
            assert abs(c["delay_error_pct"]) < 10.0, (axis, c)
            assert abs(c["gain_error_pct"]) < 10.0, (axis, c)
        table = pq.read_table(OUT / f"{q['flight_id']}.parquet")
        assert table.column_names == [name for name, _ in COLUMNS] and table.num_rows == q["rows"]
        assert sum(table.column("mocap_valid").to_pylist()) > 0.95 * table.num_rows
        assert (FLIGHT.parent / "clock_check.yaml").exists()
