"""Drone backends behind tello_node (`fake`, `sdk` and `sim`)."""
from __future__ import annotations

from typing import Callable

from tello_core.fake import FakeParams
from tello_core.sim import SimParams

from .base import Backend, BackendError
from .fake import FakeBackend, FakeBackendParams
from .sdk import SdkBackend, SdkBackendParams
from .sim import SimBackend

__all__ = ["Backend", "BackendError", "FakeBackend", "FakeBackendParams",
           "SdkBackend", "SdkBackendParams", "SimBackend", "make_backend"]


def make_backend(
    name: str,
    clock: Callable[[], float],
    options: dict | None = None,
    node=None,
) -> Backend:
    options = options or {}
    if name == "fake":
        dyn = FakeParams(delay=float(options.get("delay", FakeParams().delay)),
                         battery_start=float(options.get("battery_start", FakeParams().battery_start)))
        start = tuple(float(v) for v in options.get("start", (0.0, 0.0, 0.0)))
        return FakeBackend(clock, FakeBackendParams(dynamics=dyn, start=start, seed=int(options.get("seed", 0))))
    if name == "sdk":
        defaults = SdkBackendParams()
        prm = SdkBackendParams(
            tello_ip=str(options.get("tello_ip", defaults.tello_ip)),
            cmd_port=int(options.get("cmd_port", defaults.cmd_port)),
            state_port=int(options.get("state_port", defaults.state_port)),
            local_ip=str(options.get("local_ip", defaults.local_ip)),
            local_cmd_port=int(options.get("local_cmd_port", defaults.local_cmd_port)),
            state_bind_ip=str(options.get("state_bind_ip", defaults.state_bind_ip)),
            connect_retries=int(options.get("connect_retries", defaults.connect_retries)),
            connect_timeout=float(options.get("connect_timeout", defaults.connect_timeout)),
            query_timeout=float(options.get("query_timeout", defaults.query_timeout)),
            cmd_timeout=float(options.get("cmd_timeout", defaults.cmd_timeout)),
        )
        return SdkBackend(clock, prm)
    if name == "sim":
        if node is None:
            raise BackendError("backend 'sim' requires a ROS node")
        defaults = SimParams()
        stick_scale = tuple(float(v) for v in options.get("stick_scale", defaults.stick_scale))
        prm = SimParams(
            cmd_delay=float(options.get("cmd_delay", defaults.cmd_delay)),
            stick_scale=stick_scale,
            battery_start=float(options.get("battery_start", defaults.battery_start)),
            seed=int(options.get("seed", defaults.seed)),
        )
        return SimBackend(node, clock, prm)
    raise BackendError(f"unknown backend '{name}' (expected fake, sdk or sim)")
