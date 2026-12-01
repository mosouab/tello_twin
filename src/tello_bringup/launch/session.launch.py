"""Session launch (spec section 8): tello_node, the Vicon adapter, clock_check (writes clock_check.yaml into the
session folder on exit), Gazebo + ros_gz_bridge (sim backend), the emulated Vicon (fake/sim) and the safety console.

    ros2 launch tello_bringup session.launch.py [backend:=fake|sdk|sim] [session:=YYYY-MM-DD_a] [lab_file:=...]
                                                [console:=xterm|none] [dataset_root:=./dataset]
                                                [gui:=false] [batch:=false]
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from tello_bringup.layout import default_session, session_dir
from tello_core.lab import load_lab


def setup(context):
    arg = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    backend, lab_file = arg("backend"), arg("lab_file")
    lab_cfg = load_lab(lab_file)                          # fail now, with all problems listed, if the lab is invalid
    sdir = session_dir(arg("dataset_root"), backend, arg("session"))
    sdir.mkdir(parents=True, exist_ok=True)
    use_sim_time = backend == "sim"
    common = [{"lab_file": lab_file, "use_sim_time": use_sim_time}]
    tello_params = {"lab_file": lab_file, "backend": backend, "use_sim_time": use_sim_time}
    if backend == "sdk":
        tello_params.update({
            "sdk_tello_ip": arg("tello_ip"),
            "sdk_local_ip": arg("local_ip"),
            "sdk_cmd_port": int(arg("cmd_port")),
            "sdk_state_port": int(arg("state_port")),
        })
    actions = [
        LogInfo(msg=f"session {arg('session')}: backend {backend}, data in {sdir}"),
    ]
    if backend == "sim":
        share = get_package_share_directory("tello_bringup")
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, "launch", "sim.launch.py")),
            launch_arguments={
                "gui": arg("gui"),
                "batch": arg("batch"),
                "gz_partition": arg("gz_partition"),
            }.items(),
        ))
    actions.extend([
        Node(package="tello_driver", executable="tello_node", name="tello_node", output="screen",
             parameters=[tello_params]),
        Node(package="tello_mocap", executable="mocap_adapter", name="mocap_adapter", output="screen",
             parameters=common),
        Node(package="tello_mocap", executable="clock_check", name="clock_check", output="screen",
             parameters=[{"lab_file": lab_file, "output_dir": str(sdir), "use_sim_time": use_sim_time}]),
    ])
    if backend in ("fake", "sim"):
        actions.append(Node(package="tello_mocap", executable="mocap_sim", name="mocap_sim", output="screen",
                            parameters=common))
    elif lab_cfg.mocap.source == "vrpn":
        actions.append(Node(
            package="vrpn_mocap", executable="client_node", namespace="vrpn_mocap",
            name="vrpn_mocap_client_node", output="screen",
            parameters=[{
                "server": lab_cfg.mocap.vrpn_server,
                "port": lab_cfg.mocap.vrpn_port,
                "frame_id": "arena",
                "update_freq": lab_cfg.mocap.expected_rate,
                "refresh_freq": 1.0,
                "multi_sensor": False,
                "use_vrpn_timestamps": False,
            }]))
    if arg("console") == "xterm" and arg("batch").strip().lower() != "true":
        actions.append(Node(package="tello_flight", executable="safety_console", name="safety_console",
                            parameters=[{"use_sim_time": use_sim_time}],
                            prefix="xterm -geometry 160x8 -title tello_safety_console -e", output="screen"))
    return actions


def generate_launch_description():
    share = get_package_share_directory("tello_bringup")
    return LaunchDescription([
        DeclareLaunchArgument("backend", default_value="fake", description="fake, sdk or sim"),
        DeclareLaunchArgument("session", default_value=default_session()),
        DeclareLaunchArgument("lab_file", default_value=os.path.join(share, "config", "lab.yaml")),
        DeclareLaunchArgument("console", default_value="xterm", description="xterm or none"),
        DeclareLaunchArgument("dataset_root", default_value=os.path.join(os.getcwd(), "dataset")),
        DeclareLaunchArgument("gui", default_value="false", description="sim: launch Gazebo GUI"),
        DeclareLaunchArgument("batch", default_value="false", description="sim: headless batch mode"),
        DeclareLaunchArgument("gz_partition", default_value="", description="sim: Gazebo transport partition"),
        DeclareLaunchArgument("tello_ip", default_value="192.168.10.1", description="SDK: Tello IP"),
        DeclareLaunchArgument("local_ip", default_value="0.0.0.0", description="SDK: Wi-Fi dongle IP to bind"),
        DeclareLaunchArgument("cmd_port", default_value="8889", description="SDK: command UDP port"),
        DeclareLaunchArgument("state_port", default_value="8890", description="SDK: telemetry UDP port"),
        OpaqueFunction(function=setup),
    ])
