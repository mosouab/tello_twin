"""Launch test: flight_runner refuses a flight whose lab_file differs from the running session's (spec 17.6)."""
import tempfile
import unittest
from pathlib import Path

import launch
import launch_testing.actions
import pytest
import yaml
from ament_index_python.packages import get_package_share_directory
from launch.launch_description_sources import PythonLaunchDescriptionSource

from tello_driver.testing import Probe, isolate_domain

isolate_domain()

HERE = Path(__file__).parent
SHARE = Path(get_package_share_directory("tello_bringup"))
LAB_SESSION = HERE / "data" / "lab_test.yaml"
PLAN = str(Path(get_package_share_directory("tello_flight")) / "plans" / "fake_short.yaml")
ROOT = Path(tempfile.mkdtemp(prefix="tello_provenance_launch_"))
LAB_MISMATCH = ROOT / "lab_other.yaml"
SESSION = "prov_session"
FLIGHT = ROOT / "fake" / "raw" / SESSION / f"{SESSION}_01_fake_short"


@pytest.mark.launch_test
def generate_test_description():
    data = yaml.safe_load(LAB_SESSION.read_text())
    data["lab"]["name"] = "Different lab file"
    LAB_MISMATCH.write_text(yaml.safe_dump(data, sort_keys=False))

    def include(name, **args):
        return launch.actions.IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(SHARE / "launch" / name)),
            launch_arguments={k: str(v) for k, v in args.items()}.items())

    return launch.LaunchDescription([
        include("session.launch.py", backend="fake", session=SESSION, lab_file=str(LAB_SESSION),
                console="none", dataset_root=ROOT),
        launch.actions.TimerAction(period=2.0, actions=[
            include("flight.launch.py", plan=PLAN, backend="fake", session=SESSION,
                    lab_file=str(LAB_MISMATCH), dataset_root=ROOT, shutdown_on_exit="false")]),
        launch_testing.actions.ReadyToTest()])


class TestProvenanceMismatch(unittest.TestCase):
    def test_mismatched_lab_aborts_before_takeoff(self):
        p = Probe()
        try:
            flight = FLIGHT / "flight.yaml"

            def rec():
                return yaml.safe_load(flight.read_text()) if flight.exists() else {}

            assert p.wait_for(lambda: rec().get("result") not in (None, "running"), 30.0), rec()
            data = rec()
            assert data["result"] == "aborted:provenance_mismatch"
            assert data["segments"] == 0
            assert data["events"].get("provenance_mismatch", 0) >= 1
        finally:
            p.close()
