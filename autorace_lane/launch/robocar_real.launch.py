"""Run the team's nodes on the physical robocar.

No simulator, no robot_state_publisher and no cmd_vel adapter: on the robot
robocar_runtime publishes TF and /odom and takes /cmd_vel. Every node runs on
wall-clock time. The heading comes from /odom: the autopilot's IMU message uses NED
axes and its own quaternion order, so the lap controller cannot steer by it.

    ros2 launch autorace_lane robocar_real.launch.py camera_driver:=v4l2_camera record:=true
    ros2 launch autorace_lane robocar_real.launch.py mode:=lane   # lane keeping only

The controllers publish to /cmd_vel_request; cmd_session forwards to /cmd_vel and
re-enables the runtime's control session after every stop (a zero command ends it).
"""

from datetime import datetime
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction
from launch.conditions import IfCondition
from launch.substitutions import EqualsSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


# Listed last in each node's parameters, so it overrides use_sim_time in the YAML.
WALL_CLOCK = {"use_sim_time": False}
RECORDED_TOPICS = [
    "/camera/camera_info", "/scan", "/odom", "/tf", "/tf_static", "/cmd_vel", "/cmd_vel_request",
    "/ap/status", "/lane_detector/center", "/lane_guard/status",
    "/autorace_lap/stage", "/autorace_lap/status", "/autorace_lap/signal",
    "/autorace_lap/first_block", "/autorace_lap/free_cell", "/autorace_lap/barrier",
    "/autorace_lap/correction", "/rosout",
]


def generate_launch_description():
    share = FindPackageShare("autorace_lane")
    mode = LaunchConfiguration("mode")
    image_topic = LaunchConfiguration("image_topic")
    imu_topic = LaunchConfiguration("imu_topic")
    robot_params = LaunchConfiguration("robot_params")
    session_manager = LaunchConfiguration("session_manager")

    # Only cmd_session tells the controllers whether Safety is released.
    wait_for_autopilot = {"wait_for_autopilot": ParameterValue(session_manager, value_type=bool)}

    def config(name):
        return PathJoinSubstitution([share, "config", name])

    def when(configuration, value):
        return IfCondition(EqualsSubstitution(configuration, value))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # Humble takes the topic names as plain arguments and rejects --topics.
    topics_option = [] if os.environ.get("ROS_DISTRO") == "humble" else ["--topics"]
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
            "use_imu_heading", default_value="false", choices=["true", "false"],
            description="true needs an IMU topic with a ROS (ENU) orientation; false uses /odom",
        ),
        DeclareLaunchArgument(
            "session_manager", default_value="true", choices=["true", "false"],
            description="Re-enable Guided and control after each stop (zero command ends it)",
        ),
        DeclareLaunchArgument(
            "camera_driver", default_value="none", choices=["none", "v4l2_camera"],
            description="Start a camera driver; none when the camera runs elsewhere",
        ),
        DeclareLaunchArgument(
            "record", default_value="false", choices=["true", "false"],
            description="Record camera (compressed), lidar, commands and states to MCAP",
        ),
        DeclareLaunchArgument(
            "bag_dir", default_value=os.path.expanduser(f"~/autorace_bags/run-{stamp}"),
        ),
        DeclareLaunchArgument(
            "run_log", default_value="true", choices=["true", "false"],
            description="Write stages, stop reasons and warnings to <bag_dir>.log",
        ),
        DeclareLaunchArgument(
            "robot_params", default_value=config("robocar_real.yaml"),
            description="Camera model, parking marker colours and camera driver settings",
        ),
        DeclareLaunchArgument("detector_params", default_value=config("lane_detector_2026.yaml")),
        DeclareLaunchArgument("controller_params", default_value=config("lane_controller.yaml")),
        DeclareLaunchArgument("guard_params", default_value=config("lane_guard_2026.yaml")),
        Node(
            package="v4l2_camera", executable="v4l2_camera_node", name="v4l2_camera",
            output="screen", condition=when(LaunchConfiguration("camera_driver"), "v4l2_camera"),
            parameters=[robot_params, WALL_CLOCK],
            # On Humble the compressed picture does not follow the name of the raw one.
            remappings=[("image_raw", image_topic),
                        ("image_raw/compressed", [image_topic, "/compressed"]),
                        ("camera_info", "/camera/camera_info")],
            # Humble knows only this name; Lyrical uses it too, with a deprecation warning.
            additional_env={"FASTRTPS_DEFAULT_PROFILES_FILE": config("camera_buffer.xml")},
        ),
        Node(
            package="autorace_lane", executable="lane_detector", output="screen",
            parameters=[
                LaunchConfiguration("detector_params"),
                robot_params,
                {"image_topic": image_topic, "imu_topic": imu_topic},
                WALL_CLOCK,
            ],
        ),
        GroupAction([
            # The controllers' commands go through cmd_session to the runtime.
            SetRemap(src="/cmd_vel", dst="/cmd_vel_request", condition=IfCondition(session_manager)),
            Node(
                package="autorace_lane", executable="autorace_lap", output="screen",
                condition=when(mode, "lap"),
                parameters=[
                    robot_params,
                    {"use_imu_heading": ParameterValue(
                        LaunchConfiguration("use_imu_heading"), value_type=bool)},
                    wait_for_autopilot,
                    WALL_CLOCK,
                ],
                remappings=[("/imu", imu_topic), ("/camera/image_raw", image_topic)],
            ),
            Node(
                package="autorace_lane", executable="lane_controller", output="screen",
                condition=when(mode, "lane"),
                parameters=[
                    LaunchConfiguration("controller_params"), wait_for_autopilot, WALL_CLOCK],
            ),
            Node(
                package="autorace_lane", executable="lane_guard", output="screen",
                condition=when(mode, "lane"),
                parameters=[LaunchConfiguration("guard_params"), WALL_CLOCK],
            ),
            # Here, so that it hears the controllers' own commands. It only listens.
            Node(
                package="autorace_lane", executable="run_log", output="screen",
                condition=IfCondition(LaunchConfiguration("run_log")),
                parameters=[WALL_CLOCK, {"run": ParameterValue(
                    LaunchConfiguration("bag_dir"), value_type=str)}],
            ),
        ]),
        Node(
            package="autorace_lane", executable="cmd_session", output="screen",
            condition=IfCondition(session_manager), parameters=[WALL_CLOCK],
        ),
        ExecuteProcess(
            condition=IfCondition(LaunchConfiguration("record")), output="screen",
            cmd=["ros2", "bag", "record", "-s", "mcap", "--storage-preset-profile", "zstd_fast",
                 "-o", LaunchConfiguration("bag_dir"), *topics_option,
                 [image_topic, "/compressed"], imu_topic, *RECORDED_TOPICS],
        ),
    ])
