"""Start one AutoRace driver for the full course in Gazebo."""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    lane = FindPackageShare("autorace_lane")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("gz_args", default_value="-r autorace_2026.sdf"),
        # The robot does not drive without pictures, so the simulator must not lose them on the way.
        GroupAction([
            SetEnvironmentVariable("FASTDDS_DEFAULT_PROFILES_FILE", PathJoinSubstitution([
                lane, "config", "camera_buffer.xml"])),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(PathJoinSubstitution([
                    FindPackageShare("robot_bringup"), "launch", "autorace_2026.launch.py",
                ])),
                launch_arguments={
                    "rviz": LaunchConfiguration("rviz"),
                    "gz_args": LaunchConfiguration("gz_args"),
                }.items(),
            ),
        ]),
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
            parameters=[{"use_sim_time": True}],
            output="screen",
        ),
    ])
