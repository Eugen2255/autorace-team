"""Start perception, PID control, and the stop gate with an existing simulator."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare("autorace_lane")
    return LaunchDescription([
        DeclareLaunchArgument("image_topic", default_value="/color/image"),
        DeclareLaunchArgument("detector_params", default_value=PathJoinSubstitution([
            share, "config", "lane_detector.yaml",
        ])),
        DeclareLaunchArgument("controller_params", default_value=PathJoinSubstitution([
            share, "config", "lane_controller.yaml",
        ])),
        DeclareLaunchArgument("guard_params", default_value=PathJoinSubstitution([
            share, "config", "lane_guard.yaml",
        ])),
        DeclareLaunchArgument("start_brake", default_value="false"),
        DeclareLaunchArgument("start_brake_params", default_value=PathJoinSubstitution([
            share, "config", "start_brake_2026.yaml",
        ])),
        # Each included launch uses its own params_file argument.
        GroupAction([
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(PathJoinSubstitution([
                    share, "launch", "lane_detector.launch.py",
                ])),
                launch_arguments={
                    "image_topic": LaunchConfiguration("image_topic"),
                    "params_file": LaunchConfiguration("detector_params"),
                }.items(),
            ),
        ]),
        GroupAction([
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(PathJoinSubstitution([
                    share, "launch", "lane_guard.launch.py",
                ])),
                launch_arguments={"params_file": LaunchConfiguration("guard_params")}.items(),
            ),
        ]),
        GroupAction([
            SetRemap(
                src="/cmd_vel_raw", dst="/cmd_vel_lane",
                condition=IfCondition(LaunchConfiguration("start_brake")),
            ),
            Node(
                package="autorace_lane",
                executable="lane_controller",
                output="screen",
                parameters=[LaunchConfiguration("controller_params")],
            ),
        ]),
        Node(
            package="autorace_lane",
            executable="start_brake",
            output="screen",
            condition=IfCondition(LaunchConfiguration("start_brake")),
            parameters=[
                LaunchConfiguration("start_brake_params"),
                {"image_topic": LaunchConfiguration("image_topic")},
            ],
        ),
    ])
