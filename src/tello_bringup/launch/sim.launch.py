"""Gazebo Harmonic simulation launch (spec section 10): `gz sim` + `ros_gz_bridge`.

    ros2 launch tello_bringup sim.launch.py [gui:=false] [batch:=false] [world:=...]
                                            [bridge_config:=...] [gz_partition:=...]
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _join_path(first: str, existing: str) -> str:
    return f"{first}{os.pathsep}{existing}" if existing else first


def setup(context):
    arg = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    gui = arg("gui").strip().lower() == "true"
    batch = arg("batch").strip().lower() == "true"
    world = arg("world")
    bridge_config = arg("bridge_config")
    gz_partition = arg("gz_partition").strip()

    sim_share = get_package_share_directory("tello_sim")
    models_dir = os.path.join(sim_share, "models")
    resource_path = _join_path(models_dir, os.environ.get("GZ_SIM_RESOURCE_PATH", ""))
    gz_ip = os.environ.get("GZ_IP") or "127.0.0.1"

    gz_env = {
        "GZ_SIM_RESOURCE_PATH": resource_path,
        "GZ_IP": gz_ip,
    }
    bridge_env = {
        "GZ_IP": gz_ip,
    }
    if gz_partition:
        gz_env["GZ_PARTITION"] = gz_partition
        bridge_env["GZ_PARTITION"] = gz_partition

    # Headless server (`-r -s`) by default and in batch mode; full GUI (`-r`) when gui:=true and batch:=false.
    gz_cmd = ["gz", "sim", "-r", world] if (gui and not batch) else ["gz", "sim", "-r", "-s", world]
    gz_sim = ExecuteProcess(
        cmd=gz_cmd,
        output="screen",
        additional_env=gz_env,
        name="gz_sim",
    )
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="ros_gz_bridge",
        output="screen",
        parameters=[{"config_file": bridge_config, "use_sim_time": True}],
        additional_env=bridge_env,
    )
    return [gz_sim, bridge]


def generate_launch_description():
    sim_share = get_package_share_directory("tello_sim")
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="false", description="launch Gazebo GUI (true/false)"),
        DeclareLaunchArgument("batch", default_value="false", description="headless batch mode (true/false)"),
        DeclareLaunchArgument("world", default_value=os.path.join(sim_share, "worlds", "arena.sdf"),
                              description="path to Gazebo SDF world"),
        DeclareLaunchArgument("bridge_config", default_value=os.path.join(sim_share, "config", "bridge.yaml"),
                              description="path to ros_gz_bridge YAML config"),
        DeclareLaunchArgument("gz_partition", default_value="",
                              description="optional GZ_PARTITION for transport isolation"),
        OpaqueFunction(function=setup),
    ])
