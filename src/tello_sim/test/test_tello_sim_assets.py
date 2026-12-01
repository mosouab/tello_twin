"""Asset validation and headless Gazebo Harmonic physics smoke tests for tello_sim."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import pytest
import yaml


PKG_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PKG_ROOT / "models"
TELLO_DIR = MODELS_DIR / "tello"
MODEL_CONFIG = TELLO_DIR / "model.config"
MODEL_SDF = TELLO_DIR / "model.sdf"
WORLD_SDF = PKG_ROOT / "worlds" / "arena.sdf"
BRIDGE_YAML = PKG_ROOT / "config" / "bridge.yaml"
PACKAGE_XML = PKG_ROOT / "package.xml"
CMAKELISTS = PKG_ROOT / "CMakeLists.txt"


def _parse_floats(text: str | None) -> list[float]:
    assert text is not None, "Expected numeric text content"
    return [float(tok) for tok in text.split()]


def _quat_to_euler(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert quaternion (w, x, y, z) to REP 103 roll, pitch, yaw (rad)."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _parse_gz_odometry(text: str) -> dict[str, float]:
    """Parse key scalar fields from `gz topic -e -t /model/tello/odometry` output."""
    pos_match = re.search(
        r"pose\s*\{.*?position\s*\{([^}]*)\}", text, flags=re.DOTALL
    )
    ori_match = re.search(
        r"pose\s*\{.*?orientation\s*\{([^}]*)\}", text, flags=re.DOTALL
    )
    lin_match = re.search(
        r"twist\s*\{.*?linear\s*\{([^}]*)\}", text, flags=re.DOTALL
    )
    ang_match = re.search(
        r"twist\s*\{.*?angular\s*\{([^}]*)\}", text, flags=re.DOTALL
    )
    assert pos_match and ori_match, f"Could not parse pose from odometry:\n{text}"

    def _fields(block: str | None, defaults: dict[str, float]) -> dict[str, float]:
        out = dict(defaults)
        if block is None:
            return out
        for key, val in re.findall(r"([xyzw])\s*:\s*([-+0-9.eE]+)", block):
            out[key] = float(val)
        return out

    pos = _fields(pos_match.group(1), {"x": 0.0, "y": 0.0, "z": 0.0})
    ori = _fields(ori_match.group(1), {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0})
    lin = _fields(lin_match.group(1) if lin_match else None, {"x": 0.0, "y": 0.0, "z": 0.0})
    ang = _fields(ang_match.group(1) if ang_match else None, {"x": 0.0, "y": 0.0, "z": 0.0})
    roll, pitch, yaw = _quat_to_euler(ori["w"], ori["x"], ori["y"], ori["z"])
    return {
        "x": pos["x"],
        "y": pos["y"],
        "z": pos["z"],
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "vx": lin["x"],
        "vy": lin["y"],
        "vz": lin["z"],
        "wx": ang["x"],
        "wy": ang["y"],
        "wz": ang["z"],
    }


def test_package_files_exist() -> None:
    for path in (PACKAGE_XML, CMAKELISTS, MODEL_CONFIG, MODEL_SDF, WORLD_SDF, BRIDGE_YAML):
        assert path.is_file(), f"Missing required package file: {path}"


def test_package_xml_metadata() -> None:
    root = ET.parse(PACKAGE_XML).getroot()
    assert root.findtext("name") == "tello_sim"
    assert root.findtext("license") == "MIT"
    maintainer = root.find("maintainer")
    assert maintainer is not None
    assert maintainer.text == "mo"
    assert maintainer.attrib.get("email") == "mo@tello-twin.local"
    assert root.findtext("export/build_type") == "ament_cmake"


def test_model_config_valid() -> None:
    root = ET.parse(MODEL_CONFIG).getroot()
    assert root.tag == "model"
    assert root.findtext("name") == "tello"
    sdf_el = root.find("sdf")
    assert sdf_el is not None
    assert sdf_el.text == "model.sdf"


def test_tello_sdf_mass_geometry_and_plugins() -> None:
    root = ET.parse(MODEL_SDF).getroot()
    model = root.find("model")
    assert model is not None
    assert model.attrib.get("name") == "tello"

    links = {link.attrib["name"]: link for link in model.findall("link")}
    expected_links = {"base_link", "rotor_0", "rotor_1", "rotor_2", "rotor_3"}
    assert expected_links.issubset(links.keys())

    total_mass = 0.0
    for name, link in links.items():
        mass_text = link.findtext("inertial/mass")
        assert mass_text is not None, f"Link {name} missing inertial/mass"
        mass = float(mass_text)
        assert mass > 0.0
        total_mass += mass
        for axis in ("ixx", "iyy", "izz"):
            val = float(link.findtext(f"inertial/inertia/{axis}") or "0")
            assert val > 0.0, f"Link {name} has non-positive {axis}"
    assert math.isclose(total_mass, 0.087, abs_tol=1e-6), f"Total mass={total_mass}"

    # Verify X-configuration rotor positions
    expected_rotor_xyz = {
        "rotor_0": (0.045, -0.045, 0.015),
        "rotor_1": (-0.045, 0.045, 0.015),
        "rotor_2": (0.045, 0.045, 0.015),
        "rotor_3": (-0.045, -0.045, 0.015),
    }
    for rname, (ex, ey, ez) in expected_rotor_xyz.items():
        pose = _parse_floats(links[rname].findtext("pose"))
        assert math.isclose(pose[0], ex, abs_tol=1e-6)
        assert math.isclose(pose[1], ey, abs_tol=1e-6)
        assert math.isclose(pose[2], ez, abs_tol=1e-6)

    plugins = model.findall("plugin")
    motors = [
        p
        for p in plugins
        if p.attrib.get("filename") == "gz-sim-multicopter-motor-model-system"
        and p.attrib.get("name") == "gz::sim::systems::MulticopterMotorModel"
    ]
    assert len(motors) == 4
    expected_dirs = {0: "ccw", 1: "ccw", 2: "cw", 3: "cw"}
    motor_constants: dict[int, float] = {}
    moment_constants: dict[int, float] = {}
    for m in motors:
        assert m.findtext("robotNamespace") == "tello"
        assert m.findtext("commandSubTopic") == "gazebo/command/motor_speed"
        act = int(m.findtext("actuator_number") or "-1")
        assert act in expected_dirs
        assert m.findtext("turningDirection") == expected_dirs[act]
        assert m.findtext("jointName") == f"rotor_{act}_joint"
        assert m.findtext("linkName") == f"rotor_{act}"
        motor_constants[act] = float(m.findtext("motorConstant") or "0")
        moment_constants[act] = float(m.findtext("momentConstant") or "0")
        assert motor_constants[act] > 0.0
        assert moment_constants[act] > 0.0

    ctrls = [
        p
        for p in plugins
        if p.attrib.get("filename") == "gz-sim-multicopter-control-system"
        and p.attrib.get("name") == "gz::sim::systems::MulticopterVelocityControl"
    ]
    assert len(ctrls) == 1
    ctrl = ctrls[0]
    assert ctrl.findtext("robotNamespace") == "tello"
    assert ctrl.findtext("commandSubTopic") == "cmd_vel"
    assert ctrl.findtext("enableSubTopic") == "enable"
    assert ctrl.findtext("comLinkName") == "base_link"
    assert _parse_floats(ctrl.findtext("linearVelocityNoiseStdDev")) == [0.0, 0.0, 0.0]
    assert _parse_floats(ctrl.findtext("angularVelocityNoiseStdDev")) == [0.0, 0.0, 0.0]

    rotors = ctrl.findall("rotorConfiguration/rotor")
    assert len(rotors) == 4
    expected_dir_num = {
        "rotor_0_joint": (0, 1),
        "rotor_1_joint": (1, 1),
        "rotor_2_joint": (2, -1),
        "rotor_3_joint": (3, -1),
    }
    for r in rotors:
        jname = r.findtext("jointName")
        assert jname in expected_dir_num
        idx, d = expected_dir_num[jname]
        assert int(r.findtext("direction") or "0") == d
        assert math.isclose(
            float(r.findtext("forceConstant") or "0"), motor_constants[idx], rel_tol=1e-6
        )
        assert math.isclose(
            float(r.findtext("momentConstant") or "0"), moment_constants[idx], rel_tol=1e-6
        )

    odoms = [
        p
        for p in plugins
        if p.attrib.get("filename") == "gz-sim-odometry-publisher-system"
        and p.attrib.get("name") == "gz::sim::systems::OdometryPublisher"
    ]
    assert len(odoms) == 1
    odom = odoms[0]
    assert odom.findtext("dimensions") == "3"
    assert float(odom.findtext("odom_publish_frequency") or "0") == 100.0
    assert odom.findtext("odom_topic") == "/model/tello/odometry"
    assert odom.findtext("odom_frame") == "arena"
    assert odom.findtext("robot_base_frame") == "tello"


def test_arena_world_sdf() -> None:
    root = ET.parse(WORLD_SDF).getroot()
    world = root.find("world")
    assert world is not None

    physics = world.find("physics")
    assert physics is not None
    assert math.isclose(float(physics.findtext("max_step_size") or "0"), 0.002, abs_tol=1e-9)
    assert math.isclose(float(physics.findtext("real_time_factor") or "0"), 1.0, abs_tol=1e-9)

    plugin_pairs = {
        (p.attrib.get("filename"), p.attrib.get("name"))
        for p in world.findall("plugin")
    }
    assert ("gz-sim-physics-system", "gz::sim::systems::Physics") in plugin_pairs
    assert ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster") in plugin_pairs
    assert ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands") in plugin_pairs

    includes = [inc.findtext("uri") for inc in world.findall("include")]
    assert any(uri and uri.strip() == "model://tello" for uri in includes)

    models = {m.attrib.get("name"): m for m in world.findall("model")}
    assert "soft_box" in models
    assert "hard_box" in models
    # Volume visualizations must be visual-only (zero collisions)
    assert models["soft_box"].findall(".//collision") == []
    assert models["hard_box"].findall(".//collision") == []
    assert len(models["soft_box"].findall(".//visual")) >= 1
    assert len(models["hard_box"].findall(".//visual")) >= 1
    assert "arena_walls" in models


def test_bridge_yaml_topics_and_directions() -> None:
    data = yaml.safe_load(BRIDGE_YAML.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    by_ros_topic = {entry["ros_topic_name"]: entry for entry in data}

    assert set(by_ros_topic.keys()) == {
        "/clock",
        "/sim/cmd_vel",
        "/sim/enable",
        "/sim/truth/odom",
    }

    assert by_ros_topic["/clock"] == {
        "ros_topic_name": "/clock",
        "gz_topic_name": "/clock",
        "ros_type_name": "rosgraph_msgs/msg/Clock",
        "gz_type_name": "gz.msgs.Clock",
        "direction": "GZ_TO_ROS",
    }
    assert by_ros_topic["/sim/cmd_vel"] == {
        "ros_topic_name": "/sim/cmd_vel",
        "gz_topic_name": "/tello/cmd_vel",
        "ros_type_name": "geometry_msgs/msg/Twist",
        "gz_type_name": "gz.msgs.Twist",
        "direction": "ROS_TO_GZ",
    }
    assert by_ros_topic["/sim/enable"] == {
        "ros_topic_name": "/sim/enable",
        "gz_topic_name": "/tello/enable",
        "ros_type_name": "std_msgs/msg/Bool",
        "gz_type_name": "gz.msgs.Boolean",
        "direction": "ROS_TO_GZ",
    }
    assert by_ros_topic["/sim/truth/odom"] == {
        "ros_topic_name": "/sim/truth/odom",
        "gz_topic_name": "/model/tello/odometry",
        "ros_type_name": "nav_msgs/msg/Odometry",
        "gz_type_name": "gz.msgs.Odometry",
        "direction": "GZ_TO_ROS",
    }


def _kill_group(proc: subprocess.Popen[str] | subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)


def _gz_pub(topic: str, msg_type: str, payload: str, env: dict[str, str]) -> None:
    subprocess.run(
        ["gz", "topic", "-t", topic, "-m", msg_type, "-p", payload],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=5.0,
    )


class _OdomSubscriber:
    """Single-process gz-transport odometry listener for fast, deterministic tests."""

    def __init__(self, env: dict[str, str]) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, float] | None = None
        self._max_pitch = -math.inf
        self._min_roll = math.inf
        self._proc = subprocess.Popen(
            ["gz", "topic", "-e", "-t", "/model/tello/odometry"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        buf: list[str] = []
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            if line.strip() == "" and buf:
                chunk = "".join(buf)
                buf.clear()
                if "pose" in chunk and "twist" in chunk:
                    try:
                        parsed = _parse_gz_odometry(chunk)
                    except Exception:
                        continue
                    with self._lock:
                        self._latest = parsed
                        if parsed["pitch"] > self._max_pitch:
                            self._max_pitch = parsed["pitch"]
                        if parsed["roll"] < self._min_roll:
                            self._min_roll = parsed["roll"]
            else:
                buf.append(line)

    def latest(self) -> dict[str, float] | None:
        with self._lock:
            return None if self._latest is None else dict(self._latest)

    def reset_peaks(self) -> None:
        with self._lock:
            self._max_pitch = -math.inf
            self._min_roll = math.inf

    def peaks(self) -> tuple[float, float]:
        with self._lock:
            return self._max_pitch, self._min_roll

    def close(self) -> None:
        _kill_group(self._proc)
        if self._proc.stdout is not None:
            try:
                self._proc.stdout.close()
            except OSError:
                pass
        self._thread.join(timeout=2.0)


@pytest.mark.skipif(shutil.which("gz") is None, reason="Gazebo Harmonic (gz) not installed")
def test_gazebo_headless_climb_hover_and_axis_steps() -> None:
    """Headless Gazebo Harmonic physics check: climb, hover, +x, +y, +yaw with real tilt."""
    env = os.environ.copy()
    existing = env.get("GZ_SIM_RESOURCE_PATH", "")
    env["GZ_SIM_RESOURCE_PATH"] = (
        f"{MODELS_DIR}:{existing}" if existing else str(MODELS_DIR)
    )
    env["GZ_PARTITION"] = f"tello_sim_test_{os.getpid()}_{secrets.token_hex(4)}"
    env["GZ_IP"] = "127.0.0.1"

    proc = subprocess.Popen(
        ["gz", "sim", "-s", "-r", str(WORLD_SDF)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    sub: _OdomSubscriber | None = None
    try:
        sub = _OdomSubscriber(env)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and sub.latest() is None:
            assert proc.poll() is None, f"gz sim exited early with code {proc.returncode}"
            time.sleep(0.1)
        assert sub.latest() is not None, "Gazebo failed to publish /model/tello/odometry"

        # Enable and climb at +0.4 m/s
        _gz_pub("/tello/enable", "gz.msgs.Boolean", "data: true", env)
        _gz_pub("/tello/cmd_vel", "gz.msgs.Twist", "linear: {x: 0.0 y: 0.0 z: 0.4}", env)
        time.sleep(2.2)

        # Hover
        _gz_pub("/tello/cmd_vel", "gz.msgs.Twist", "linear: {x: 0.0 y: 0.0 z: 0.0}", env)
        time.sleep(1.0)
        hover = sub.latest()
        assert hover is not None
        assert 0.5 < hover["z"] < 1.6, f"Unexpected hover altitude: {hover}"
        assert abs(hover["roll"]) < 0.15, f"Unstable roll during hover: {hover}"
        assert abs(hover["pitch"]) < 0.15, f"Unstable pitch during hover: {hover}"

        # Forward step (+x) -> +x motion and positive pitch (nose down, REP 103)
        sub.reset_peaks()
        _gz_pub("/tello/cmd_vel", "gz.msgs.Twist", "linear: {x: 0.5 y: 0.0 z: 0.0}", env)
        time.sleep(1.1)
        after_x = sub.latest()
        max_pitch, _ = sub.peaks()
        assert after_x is not None
        assert after_x["x"] > hover["x"] + 0.25, f"No +x motion: {hover} -> {after_x}"
        assert max_pitch > 0.02, f"Expected peak nose-down pitch > 0.02 rad: max_pitch={max_pitch}"
        assert abs(after_x["roll"]) < 0.15, f"Unexpected roll during +x step: {after_x}"

        # Left step (+y) -> +y motion and negative roll (left tilt, REP 103)
        sub.reset_peaks()
        _gz_pub("/tello/cmd_vel", "gz.msgs.Twist", "linear: {x: 0.0 y: 0.5 z: 0.0}", env)
        time.sleep(1.1)
        after_y = sub.latest()
        _, min_roll = sub.peaks()
        assert after_y is not None
        assert after_y["y"] > after_x["y"] + 0.25, f"No +y motion: {after_x} -> {after_y}"
        assert min_roll < -0.02, f"Expected peak left roll < -0.02 rad: min_roll={min_roll}"

        # Yaw CCW (+angular.z) -> yaw increases
        _gz_pub("/tello/cmd_vel", "gz.msgs.Twist", "angular: {z: 0.6}", env)
        time.sleep(0.8)
        after_yaw = sub.latest()
        assert after_yaw is not None
        assert after_yaw["yaw"] > after_y["yaw"] + 0.2, (
            f"Expected CCW (+yaw) rotation: {after_y} -> {after_yaw}"
        )
    finally:
        if sub is not None:
            sub.close()
        _kill_group(proc)
