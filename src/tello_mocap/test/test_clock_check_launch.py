"""Launch test: clock_check on the emulated Vicon (spec 6.3) logs its statistics and writes clock_check.yaml."""
import tempfile
import time
import unittest
from pathlib import Path

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import pytest
import yaml

from tello_driver.testing import isolate_domain

isolate_domain()

LAB = str(Path(__file__).parent / "data" / "lab_test.yaml")
OUT = tempfile.mkdtemp(prefix="clock_check_")
CLOCK_CHECK = launch_ros.actions.Node(package="tello_mocap", executable="clock_check", name="clock_check",
                                      parameters=[{"lab_file": LAB, "output_dir": OUT, "print_period": 1.0}])


@pytest.mark.launch_test
def generate_test_description():
    nodes = [launch_ros.actions.Node(package="tello_driver", executable="tello_node", name="tello_node",
                                     parameters=[{"lab_file": LAB, "backend": "fake"}]),
             launch_ros.actions.Node(package="tello_mocap", executable="mocap_sim", name="mocap_sim",
                                     parameters=[{"lab_file": LAB, "drop_prob": 0.0}]),
             CLOCK_CHECK]
    return launch.LaunchDescription([*nodes, launch_testing.actions.ReadyToTest()])


class TestClockCheckLive(unittest.TestCase):
    def test_prints_statistics(self, proc_output):
        proc_output.assertWaitFor("stamps usable", process=CLOCK_CHECK, timeout=20)
        time.sleep(6.0)                       # enough data for a drift fit over several 2 s windows


@launch_testing.post_shutdown_test()
class TestClockCheckReport(unittest.TestCase):
    def test_report_written_on_exit(self):
        data = yaml.safe_load((Path(OUT) / "clock_check.yaml").read_text())
        assert data["topic"] == "/vicon/tello/pose" and data["source"] == "lab_node"
        r = data["report"]
        assert r["stamps_usable"] is True
        assert abs(r["rate_hz"] - 100.0) < 5.0
        assert -360.0 < r["offset_ms"] < -340.0                # mocap_sim clock_offset 0.35 s, plus the delay
        assert r["dropped_pct"] < 1.0 and r["jitter_ms"] < 5.0
        assert r["ok"] is True
