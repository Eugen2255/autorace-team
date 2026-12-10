"""Run the team's nodes on the physical robocar.

No simulator, no robot_state_publisher and no cmd_vel adapter: on the robot
robocar_runtime publishes TF and /odom and takes /cmd_vel. Every node runs on
wall-clock time, and the IMU comes from the autopilot topic instead of /imu.

    ros2 launch autorace_lane robocar_real.launch.py              # full lap
    ros2 launch autorace_lane robocar_real.launch.py mode:=lane   # lane keeping only
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import EqualsSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


# Listed last in each node's parameters, so it overrides use_sim_time in the YAML.
WALL_CLOCK = {"use_sim_time": False}


def generate_launch_description():
    share = FindPackageShare("autorace_lane")
    mode = LaunchConfiguration("mode")
    image_topic = LaunchConfiguration("image_topic")
    imu_topic = LaunchConfiguration("imu_topic")

    def config(name):
        return PathJoinSubstitution([share, "config", name])

    def when(value):
        return IfCondition(EqualsSubstitution(mode, value))

    return LaunchDescription([
        DeclareLaunchArgument(
            "mode", default_value="lap", choices=["lap", "lane"],
            description="lap: full-course controller; lane: lane keeping with lane_guard",
        ),
        DeclareLaunchArgument(
            "image_topic", default_value="/camera/image_raw",
            description="Raw camera image published by the camera driver",
        ),
        DeclareLaunchArgument(
            "imu_topic", default_value="/ap/imu/experimental/data",
            description="IMU topic of the autopilot; the simulator used /imu",
        ),
        DeclareLaunchArgument(
            "use_imu_heading", default_value="true", choices=["true", "false"],
            description="false takes the heading from /odom when the IMU has no orientation",
        ),
        DeclareLaunchArgument("detector_params", default_value=config("lane_detector_2026.yaml")),
        DeclareLaunchArgument("controller_params", default_value=config("lane_controller.yaml")),
        DeclareLaunchArgument("guard_params", default_value=config("lane_guard_2026.yaml")),
        Node(
            package="autorace_lane", executable="lane_detector", output="screen",
            parameters=[
                LaunchConfiguration("detector_params"),
                {"image_topic": image_topic, "imu_topic": imu_topic},
                WALL_CLOCK,
            ],
        ),
        Node(
            package="autorace_lane", executable="autorace_lap", output="screen",
            condition=when("lap"),
            parameters=[
                {"use_imu_heading": ParameterValue(
                    LaunchConfiguration("use_imu_heading"), value_type=bool)},
                WALL_CLOCK,
            ],
            remappings=[("/imu", imu_topic), ("/camera/image_raw", image_topic)],
        ),
        Node(
            package="autorace_lane", executable="lane_controller", output="screen",
            condition=when("lane"),
            parameters=[LaunchConfiguration("controller_params"), WALL_CLOCK],
        ),
        Node(
            package="autorace_lane", executable="lane_guard", output="screen",
            condition=when("lane"),
            parameters=[LaunchConfiguration("guard_params"), WALL_CLOCK],
        ),
    ])
