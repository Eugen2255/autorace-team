"""Launch the AutoRace 2026 gate and finish section and its protected controller."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("simulation", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("gz_args", default_value="-r autorace_2026.sdf"),
        DeclareLaunchArgument("params_file", default_value=PathJoinSubstitution([
            FindPackageShare("autorace_lane"), "config", "gate_finish_2026.yaml",
        ])),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare("robot_bringup"), "launch", "autorace_2026.launch.py",
            ])),
            condition=IfCondition(LaunchConfiguration("simulation")),
            launch_arguments={
                "rviz": LaunchConfiguration("rviz"),
                "gz_args": LaunchConfiguration("gz_args"),
            }.items(),
        ),
        Node(
            package="autorace_lane",
            executable="gate_finish",
            output="screen",
            parameters=[LaunchConfiguration("params_file")],
        ),
    ])
