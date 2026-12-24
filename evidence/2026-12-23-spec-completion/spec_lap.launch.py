"""Full lap in Gazebo without a window, driven the way the robot is driven.

    ros2 launch <this file> world:=/tmp/world.sdf              # through robocar_runtime
    ros2 launch <this file> world:=/tmp/world.sdf runtime:=false

With runtime:=true the commands go autorace_lap -> cmd_session -> robocar_runtime -> a stand-in
for the Pixhawk -> Gazebo, as on the robot. robocar_runtime and ardupilot_msgs must be sourced.
The heading always comes from the odometry, which can be spoiled: scale:=0.02 turn:=0.005 drift:=4.
gap:=23 blinds the lidar over so many degrees, by default as on the robot, at gap_at:=-115.
hall:=/path/compass-off.npz puts the hall recorded by the robot around the track, turned by hall_turn.
settings:=FILE is a file like robocar_real.yaml: tell the nodes of another camera than the real one.
camera_fault:=true switches the camera off or covers its lens nine times in a lap.
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node, SetRemap
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


HERE = Path(__file__).resolve().parent


def generate_launch_description():
    lane, sim = FindPackageShare("autorace_lane"), {"use_sim_time": True}
    detector = PathJoinSubstitution([lane, "config", "lane_detector_2026.yaml"])
    buffer = PathJoinSubstitution([lane, "config", "camera_buffer.xml"])
    settings = LaunchConfiguration("settings")
    runtime = LaunchConfiguration("runtime")
    errors = ("scale", "turn", "drift")
    command = PythonExpression(["'/cmd_vel_request' if '", runtime, "' == 'true' else '/cmd_vel'"])
    has_gap = PythonExpression(["float('", LaunchConfiguration("gap"), "') > 0"])
    has_hall = PythonExpression(["'", LaunchConfiguration("hall"), "' != ''"])
    scan = PythonExpression(["'/scan_with_gap' if ", has_gap, " or ", has_hall, " else '/scan'"])
    has_fault = LaunchConfiguration("camera_fault")
    picture = PythonExpression(
        ["'/camera/with_faults' if '", has_fault, "' == 'true' else '/camera/image_raw'"])
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="autorace_2026.sdf"),
        DeclareLaunchArgument("runtime", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("correct_by_blocks", default_value="true"),
        DeclareLaunchArgument("log", default_value="/tmp/spec-lap"),
        *(DeclareLaunchArgument(name, default_value="0") for name in (*errors, "gap")),
        DeclareLaunchArgument("gap_at", default_value="-115"),
        DeclareLaunchArgument("hall", default_value=""),
        DeclareLaunchArgument("hall_turn", default_value="0"),
        DeclareLaunchArgument("settings", default_value=detector),
        DeclareLaunchArgument("camera_fault", default_value="false", choices=["true", "false"]),
        # Without this buffer half of the pictures get lost between the simulator and our nodes.
        GroupAction([
            SetEnvironmentVariable("FASTDDS_DEFAULT_PROFILES_FILE", buffer),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(PathJoinSubstitution([
                    FindPackageShare("robot_bringup"), "launch", "autorace_2026.launch.py"])),
                launch_arguments={
                    "rviz": "false",
                    "gz_args": ["-s -r --headless-rendering ", LaunchConfiguration("world")],
                }.items(),
            ),
        ]),
        Node(package="autorace_lane", executable="lane_detector", output="screen", parameters=[
            detector, {"image_topic": picture, "imu_topic": ""}, settings, sim]),
        # /odom_spoiled: travel along the heading of the IMU, as the autopilot's filter gives it.
        ExecuteProcess(output="screen", cmd=[
            "python3", str(HERE.parent / "2026-12-23-place-correction" / "spoil_odometry.py"),
            *([f"--{name}=", LaunchConfiguration(name)] for name in errors),
        ]),
        ExecuteProcess(output="screen", condition=IfCondition(has_gap), cmd=[
            "python3", str(HERE / "gap_in_scan.py"), ["--gap=", LaunchConfiguration("gap")],
            ["--towards=", LaunchConfiguration("gap_at")]]),
        ExecuteProcess(output="screen", condition=IfCondition(has_hall), cmd=[
            "python3", str(HERE.parent / "2026-12-24-far-walls" / "hall_in_scan.py"),
            ["--hall=", LaunchConfiguration("hall")],
            ["--turn=", LaunchConfiguration("hall_turn")]]),
        ExecuteProcess(output="screen", condition=IfCondition(has_fault), cmd=[
            "python3", str(HERE.parent / "2026-12-24-review-fixes" / "camera_fault.py"),
            [LaunchConfiguration("log"), ".faults.json"]],
            additional_env={"FASTDDS_DEFAULT_PROFILES_FILE": buffer}),
        GroupAction([
            SetRemap(src="/scan", dst=scan),
            SetRemap(src="/camera/image_raw", dst=picture),
            SetRemap(src="/cmd_vel", dst=command),
            SetRemap(src="/odom", dst="/odom_spoiled"),
            Node(package="autorace_lane", executable="autorace_lap", output="screen", parameters=[{
                "use_imu_heading": False,
                "wait_for_autopilot": ParameterValue(runtime, value_type=bool),
                "correct_by_blocks": ParameterValue(
                    LaunchConfiguration("correct_by_blocks"), value_type=bool)}, settings, sim]),
            Node(package="autorace_lane", executable="run_log", output="screen",
                 parameters=[{"run": LaunchConfiguration("log")}, sim]),
        ]),
        Node(package="autorace_lane", executable="cmd_session", output="screen", parameters=[sim],
             remappings=[("/cmd_vel", "/session/cmd_vel")], condition=IfCondition(runtime)),
        ExecuteProcess(output="screen", condition=IfCondition(runtime), cmd=[
            "python3", str(HERE / "gz_pixhawk.py"), [LaunchConfiguration("log"), ".modes.json"],
            "--ros-args", "-p", "use_sim_time:=true"]),
        Node(package="robocar_runtime", executable="runtime", output="screen",
             parameters=[{"ap_estimator_verified": True}], condition=IfCondition(runtime),
             remappings=[("/odom", "/runtime/odom"), ("/tf", "/runtime/tf"),
                         ("/cmd_vel", "/runtime/cmd_vel"), ("/scan", "/ap_scan")]),
    ])
