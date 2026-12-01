"""Hardware bring-up tools (spec section 11.2, steps 1 and 2).

- `tello_bench bench`: Step 1 on the bench (drone powered, NEVER takes off). Connects via SdkBackend,
  queries sn?/sdk?/battery?, streams `rc 0 0 0 0` at `--rate` (default 50 Hz) for `--duration` (default 60 s),
  captures raw state strings for parser fixtures, measures telemetry rate & gaps, checks responsiveness with
  a follow-up `battery?` query, and writes a YAML report.
- `tello_bench netcheck`: Step 2 lab network & DDS check. Inspects IPv4 interfaces to flag clashes with
  192.168.10.0/24 on non-Wi-Fi/Ethernet interfaces, checks FASTRTPS_DEFAULT_PROFILES_FILE and ROS_DOMAIN_ID.
"""
from __future__ import annotations

import argparse
import datetime
import ipaddress
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .backends.sdk import SdkBackend, SdkBackendParams

TELLO_NET = ipaddress.ip_network("192.168.10.0/24")


def run_bench(*, tello_ip: str = "192.168.10.1", local_ip: str = "0.0.0.0", cmd_port: int = 8889,
              state_port: int = 8890, state_bind_ip: str = "0.0.0.0", rate: float = 50.0,
              duration: float = 60.0, capture_path: str | None = None,
              connect_timeout: float = 1.0) -> dict:
    """Execute Step 1 bench check (never sends takeoff). Returns a structured report dict."""
    if not (0.0 < rate <= 50.0):
        raise ValueError(f"rate must be in (0, 50], got {rate}")
    if duration <= 0.0:
        raise ValueError(f"duration must be > 0, got {duration}")
    prm = SdkBackendParams(tello_ip=tello_ip, cmd_port=cmd_port, state_port=state_port,
                           local_ip=local_ip, state_bind_ip=state_bind_ip,
                           connect_timeout=connect_timeout)
    backend = SdkBackend(time.monotonic, prm)
    samples: list[tuple[float, str]] = []
    backend.on_telemetry = lambda s: samples.append((time.monotonic(), s.raw))

    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    backend.connect()
    try:
        info = backend.info()
        bat_start = backend.initial_battery
        t0 = time.monotonic()
        t_end = t0 + duration
        period = 1.0 / rate
        rc_sent = 0
        next_rc = t0
        while True:
            now = time.monotonic()
            if now >= t_end:
                break
            if now >= next_rc:
                backend.send_sticks((0, 0, 0, 0))
                rc_sent += 1
                next_rc += period
            backend.update()
            time.sleep(min(0.005, max(0.0, next_rc - time.monotonic())))
        backend.update()
        elapsed = time.monotonic() - t0
        post_bat = backend.query("battery?", timeout=1.0)
        responsive = post_bat is not None
    finally:
        backend.close()

    if capture_path:
        p = Path(capture_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(raw for _, raw in samples) + ("\n" if samples else ""), encoding="utf-8")

    times = [t for t, _ in samples]
    tel_rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) >= 2 and times[-1] > times[0] else 0.0
    max_gap = max((times[i + 1] - times[i] for i in range(len(times) - 1)), default=0.0)
    recommendation = f"send_rate {rate:.0f} Hz OK" if responsive else "unresponsive at this rate: try send_rate 30 Hz"
    return {
        "started": started,
        "tello_ip": tello_ip,
        "local_ip": local_ip,
        "serial": info.get("serial", "unknown"),
        "sdk": info.get("sdk", "unknown"),
        "battery_start": bat_start,
        "battery_after": post_bat,
        "responsive": responsive,
        "rc_rate_hz": round(rc_sent / elapsed, 2) if elapsed > 0 else 0.0,
        "rc_sent": rc_sent,
        "duration_s": round(elapsed, 2),
        "telemetry_count": len(samples),
        "telemetry_rate_hz": round(tel_rate, 2),
        "telemetry_max_gap_s": round(max_gap, 4),
        "capture_file": capture_path or "",
        "recommendation": recommendation,
    }


def _host_interfaces() -> list[tuple[str, str]]:
    """Return list of (ifname, ipv4_cidr) from `ip -j -4 addr`."""
    try:
        r = subprocess.run(["ip", "-j", "-4", "addr"], capture_output=True, text=True, timeout=5, check=True)
        data = json.loads(r.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    out: list[tuple[str, str]] = []
    for iface in data:
        name = str(iface.get("ifname", ""))
        for info in iface.get("addr_info", []):
            local, prefix = info.get("local"), info.get("prefixlen")
            if local and prefix is not None:
                out.append((name, f"{local}/{prefix}"))
    return out


def check_network(interfaces: list[tuple[str, str]] | None = None, env: dict | None = None) -> dict:
    """Check Step 2 lab network & DDS prerequisites (spec 2.2 / 11.2)."""
    ifaces = _host_interfaces() if interfaces is None else interfaces
    e = os.environ if env is None else env
    tello_ifaces: list[str] = []
    conflicts: list[str] = []
    for name, cidr in ifaces:
        try:
            net = ipaddress.ip_interface(cidr).network
        except ValueError:
            continue
        if net.overlaps(TELLO_NET):
            tello_ifaces.append(f"{name} ({cidr})")
            if name.startswith(("en", "eth")):
                conflicts.append(f"wired interface {name} ({cidr}) overlaps Tello subnet {TELLO_NET}")
    if len(tello_ifaces) > 1:
        conflicts.append(f"multiple interfaces on {TELLO_NET}: {', '.join(tello_ifaces)}")
    profile = e.get("FASTRTPS_DEFAULT_PROFILES_FILE", "")
    warnings: list[str] = []
    if not profile:
        warnings.append("FASTRTPS_DEFAULT_PROFILES_FILE is not set (source scripts/lab_env.sh before lab flights)")
    elif not Path(profile).is_file():
        conflicts.append(f"FASTRTPS_DEFAULT_PROFILES_FILE does not exist: {profile}")
    return {
        "interfaces": [{"name": n, "cidr": c} for n, c in ifaces],
        "tello_subnet_interfaces": tello_ifaces,
        "ros_domain_id": e.get("ROS_DOMAIN_ID", "0"),
        "discovery_range": e.get("ROS_AUTOMATIC_DISCOVERY_RANGE", ""),
        "dds_profile": profile,
        "conflicts": conflicts,
        "warnings": warnings,
        "ok": not conflicts,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tello_bench", description="Tello hardware bring-up tools (spec 11.2).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="Step 1: bench check (no takeoff)")
    b.add_argument("--tello-ip", default="192.168.10.1")
    b.add_argument("--local-ip", default="0.0.0.0", help="USB Wi-Fi dongle IP to bind")
    b.add_argument("--cmd-port", type=int, default=8889)
    b.add_argument("--state-port", type=int, default=8890)
    b.add_argument("--state-bind-ip", default="0.0.0.0")
    b.add_argument("--rate", type=float, default=50.0, help="rc keepalive rate in Hz (default 50)")
    b.add_argument("--duration", type=float, default=60.0, help="test duration in s (default 60)")
    b.add_argument("--capture", default="", help="save raw state strings to this file")
    b.add_argument("--out", default="", help="write YAML report to this path")
    sub.add_parser("netcheck", help="Step 2: check network subnets and Fast DDS env")
    a = ap.parse_args(argv)
    if a.cmd == "bench":
        rep = run_bench(tello_ip=a.tello_ip, local_ip=a.local_ip, cmd_port=a.cmd_port,
                        state_port=a.state_port, state_bind_ip=a.state_bind_ip,
                        rate=a.rate, duration=a.duration, capture_path=a.capture or None)
        text = yaml.safe_dump(rep, sort_keys=False)
        print(text, end="")
        if a.out:
            p = Path(a.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return 0 if rep["responsive"] else 1
    rep = check_network()
    print(yaml.safe_dump(rep, sort_keys=False), end="")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
