"""Unit test: SafetyConsole attaches its UI and keyboard timers to a steady clock even under use_sim_time."""
from __future__ import annotations

import sys

import pytest
import rclpy
from rclpy.clock import ClockType
from rclpy.parameter import Parameter

from tello_driver.testing import isolate_domain
from tello_flight.safety_console import SafetyConsole

isolate_domain()


@pytest.fixture
def ros_ctx():
    rclpy.init()
    try:
        yield
    finally:
        rclpy.try_shutdown()


def test_safety_console_uses_steady_clock_under_use_sim_time(ros_ctx, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    node = SafetyConsole(parameter_overrides=[Parameter("use_sim_time", value=True)])
    try:
        timers = list(node.timers)
        assert len(timers) == 2
        for timer in timers:
            assert timer.clock.clock_type == ClockType.STEADY_TIME
    finally:
        node.destroy_node()
