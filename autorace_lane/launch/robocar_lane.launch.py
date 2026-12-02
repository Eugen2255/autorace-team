"""Start the AutoRace 2026 world with lane following and the command guard."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    lane = FindPackageShare("autorace_lane")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("gz_args", default_value="-r autorace_2026.sdf"),
        DeclareLaunchArgument("detector_params", default_value=PathJoinSubstitution([
            lane, "config", "lane_detector_2026.yaml",
        ])),
        DeclareLaunchArgument("controller_params", default_value=PathJoinSubstitution([
            lane, "config", "lane_controller.yaml",
        ])),
        DeclareLaunchArgument("guard_params", default_value=PathJoinSubstitution([
            lane, "config", "lane_guard_2026.yaml",
        ])),
        DeclareLaunchArgument("start_brake", default_value="false"),
        DeclareLaunchArgument("start_brake_params", default_value=PathJoinSubstitution([
            lane, "config", "start_brake_2026.yaml",
        ])),
        GroupAction([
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
        GroupAction([
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(PathJoinSubstitution([
                    lane, "launch", "lane_follow.launch.py",
                ])),
                launch_arguments={
                    "image_topic": LaunchConfiguration("image_topic"),
                    "detector_params": LaunchConfiguration("detector_params"),
                    "controller_params": LaunchConfiguration("controller_params"),
                    "guard_params": LaunchConfiguration("guard_params"),
                    "start_brake": LaunchConfiguration("start_brake"),
                    "start_brake_params": LaunchConfiguration("start_brake_params"),
                }.items(),
            ),
        ]),
    ])
