"""Full lap in Gazebo without a window, with the odometry spoiled as on a real robot.

    ros2 launch <this file> scale:=0.02 turn:=0.005 drift:=4

The heading comes from the same spoiled odometry, as in robocar_real.launch.py.
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    lane = FindPackageShare("autorace_lane")
    errors = ("scale", "turn", "drift")
    # "--scale=-0.02" in one word: argparse would take a separate -0.02 for an option.
    options = [[f"--{name}=", LaunchConfiguration(name)] for name in errors]
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value="0") for name in errors),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare("robot_bringup"), "launch", "autorace_2026.launch.py",
            ])),
            launch_arguments={
                "rviz": "false",
                "gz_args": "-s -r --headless-rendering autorace_2026.sdf",
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                lane, "launch", "lane_detector.launch.py",
            ])),
            launch_arguments={
                "image_topic": "/camera/image_raw",
                "params_file": PathJoinSubstitution([lane, "config", "lane_detector_2026.yaml"]),
            }.items(),
        ),
        Node(
            package="autorace_lane",
            executable="autorace_lap",
            parameters=[{"use_sim_time": True, "use_imu_heading": False}],
            remappings=[("/odom", "/odom_spoiled")],
            output="screen",
        ),
        ExecuteProcess(
            cmd=["python3", str(Path(__file__).with_name("spoil_odometry.py")), *options],
            output="screen",
        ),
    ])
