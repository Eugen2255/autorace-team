"""Start the first-turn controller and safety gate in course.sdf."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare("autorace_lane")
    return LaunchDescription([
        DeclareLaunchArgument("controller_params", default_value=PathJoinSubstitution([
            share, "config", "lane_turn.yaml",
        ])),
        Node(
            package="autorace_lane",
            executable="turn_controller",
            output="screen",
            parameters=[LaunchConfiguration("controller_params")],
        ),
        Node(
            package="autorace_lane",
            executable="lane_guard",
            output="screen",
            parameters=[PathJoinSubstitution([share, "config", "lane_guard.yaml"])],
            remappings=[("/lane_detector/center", "/lane_controller/outer_observation")],
        ),
    ])
