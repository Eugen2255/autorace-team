"""Start the camera-based stop gate for the legacy Twist command topic."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=PathJoinSubstitution([
            FindPackageShare("autorace_lane"), "config", "lane_guard.yaml",
        ])),
        Node(
            package="autorace_lane",
            executable="lane_guard",
            output="screen",
            parameters=[LaunchConfiguration("params_file")],
        ),
    ])
