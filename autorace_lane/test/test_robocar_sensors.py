import importlib.util
import math
from pathlib import Path
import re
from types import SimpleNamespace

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch_ros.actions import Node
import pytest
from sensor_msgs.msg import Image, Imu, LaserScan

from autorace_lane.check_robocar_sensors import (
    CAMERA_MAX_AGE_NS, COMMAND_TYPE, COMMANDERS, SCAN_MAX_AGE_NS, SensorCheck, camera,
    command_path, imu, scan,
)
from gap_scan import scan_with_gap


MS = 1_000_000


def sample_camera(stamp):
    frame = Image(width=2, height=1, step=2, encoding="mono8", data=[0, 1])
    frame.header.frame_id = "camera"
    frame.header.stamp.sec, frame.header.stamp.nanosec = divmod(stamp, 10**9)
    return frame


def test_camera_stream_must_remain_fresh_at_the_end_of_the_check():
    check = SensorCheck(CAMERA_MAX_AGE_NS)
    for stamp in (1000 * MS, 1100 * MS, 1200 * MS):
        check.receive(sample_camera(stamp), camera, stamp + 10 * MS)

    assert check.summary(1210 * MS)["pass"]
    assert check.summary(1210 * MS)["oldest_ms"] == 110
    summary = check.summary(1200 * MS + CAMERA_MAX_AGE_NS + 1)
    assert not summary["pass"]
    assert summary["stale"] == 0


def test_clock_offset_is_reported_even_if_the_latest_frame_is_fresh():
    check = SensorCheck(CAMERA_MAX_AGE_NS)
    check.receive(sample_camera(1000 * MS), camera, 1500 * MS)
    check.receive(sample_camera(1800 * MS), camera, 1750 * MS)
    check.receive(sample_camera(1900 * MS), camera, 1910 * MS)

    summary = check.summary(1920 * MS)
    assert not summary["pass"]
    assert summary["stale"] == summary["future"] == 1
    assert summary["latest_age_ms"] == 20


@pytest.mark.parametrize("pause_ms, passes", [(300, True), (380, True), (400, False), (900, False)])
def test_stream_with_pauses_that_would_stop_the_robot_does_not_pass(pause_ms, passes):
    check = SensorCheck(CAMERA_MAX_AGE_NS)
    stamp = 1000 * MS
    for step_ms in (33, 33, pause_ms, 33, 33):
        check.receive(sample_camera(stamp), camera, stamp + 10 * MS)
        stamp += step_ms * MS
    summary = check.summary(stamp)
    assert summary["stale"] == 0
    assert summary["pass"] is passes
    assert summary["oldest_ms"] == pause_ms + 10  # each picture comes 10 ms after its stamp
    assert summary["age_limit_ms"] == 400


def test_incomplete_image_data_is_invalid():
    frame = sample_camera(1000 * MS)
    frame.step = 3
    assert not camera(frame)[0]


def test_lidar_distinguishes_no_hits_from_invalid_readings():
    msg = LaserScan(
        angle_increment=.1, range_min=.1, range_max=10., ranges=[float("inf")] * 63)
    assert scan(msg, 0.)[0]
    msg.ranges = [float("nan")] * 4
    assert not scan(msg, 0.)[0]


@pytest.mark.parametrize("towards, width, no_return, passes", [
    (0, 100, math.inf, True), (0, 100, math.nan, False),  # Gazebo and RPLIDAR; STL-19P, covered
    (0, 80, math.nan, False), (0, 47, math.nan, False), (0, 43, math.nan, True),
    (180, 100, math.nan, False),  # the robot has to back out of the parking cell
    (0, 34, math.nan, True), (-115, 23, math.nan, True),  # far walls, measured on the robot
])
def test_lidar_check_refuses_what_the_controller_refuses(towards, width, no_return, passes):
    msg = scan_with_gap(towards, width, no_return=no_return)
    valid, details = scan(msg, math.pi)
    assert valid is passes
    assert details["widest_blind_arc_deg"] == pytest.approx(
        0 if math.isinf(no_return) else width, abs=.6)


def test_gaps_are_not_judged_until_the_place_of_the_lidar_is_known():
    valid, details = scan(scan_with_gap(0, 100), None)
    assert valid
    assert "blind_ahead_deg" not in details


def test_report_gives_the_widest_gaps_of_the_whole_check():
    check = SensorCheck(SCAN_MAX_AGE_NS)
    for number, width in enumerate((3, 100, 0), start=10):
        msg = scan_with_gap(0, width)
        msg.header.frame_id, msg.header.stamp.sec = "laser_frame", number
        check.receive(msg, lambda msg: scan(msg, math.pi), number * 1000 * MS + MS)
    summary = check.summary(12_000 * MS + 2 * MS)
    assert summary["invalid"] == 1
    assert summary["blind_ahead_deg"] == pytest.approx(100, abs=.6)
    assert summary["blind_behind_deg"] == 0


def test_autopilot_ned_imu_does_not_pass_as_a_heading():
    msg = Imu()
    msg.header.frame_id = "base_link"
    assert imu(msg)[0]
    msg.header.frame_id = "base_link_ned"
    assert not imu(msg)[0]


def launch_entities():
    path = Path(__file__).resolve().parents[1] / "launch" / "robocar_real.launch.py"
    spec = importlib.util.spec_from_file_location("robocar_real_launch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description().entities


def test_camera_driver_publishes_the_compressed_picture_where_it_is_recorded(monkeypatch):
    monkeypatch.setenv("ROS_DISTRO", "humble")
    context = LaunchContext()
    for entity in launch_entities():
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
        elif isinstance(entity, Node) and entity.node_executable == "v4l2_camera_node":
            driver = entity
    context.launch_configurations["camera_driver"] = "v4l2_camera"
    driver._perform_substitutions(context)
    names = dict(driver.expanded_remapping_rules)
    assert names["image_raw/compressed"] == names["image_raw"] + "/compressed"


def recorded_command(monkeypatch, distro):
    monkeypatch.setenv("ROS_DISTRO", distro)
    entities = launch_entities()
    recorder, = (entity for entity in entities if isinstance(entity, ExecuteProcess)
                 and type(entity) is ExecuteProcess)
    defaults = {entity.name: "".join(part.text for part in entity.default_value)
                for entity in entities if isinstance(entity, DeclareLaunchArgument)
                and all(hasattr(part, "text") for part in entity.default_value or ())}
    words = ["".join(getattr(part, "text", "<arg>") for part in word) for word in recorder.cmd]
    return words, defaults


def test_recording_names_topics_the_way_each_distro_accepts(monkeypatch):
    words, defaults = recorded_command(monkeypatch, "lyrical")
    assert words[words.index("--topics") + 1] == "<arg>/compressed"
    assert "/rosout" in words  # the runtime reports its refusals only there
    assert defaults["use_imu_heading"] == "false"
    assert defaults["run_log"] == "true"
    humble, _ = recorded_command(monkeypatch, "humble")
    assert humble == [word for word in words if word != "--topics"]


def endpoint(name, topic_type=COMMAND_TYPE):
    return SimpleNamespace(node_namespace="/", node_name=name, topic_type=topic_type)


RUNTIME, SESSION = endpoint("robocar_runtime"), endpoint("cmd_session")
# A recorder or "ros2 topic echo" listens to /cmd_vel but does not drive.
LISTENERS = [endpoint("rosbag2_recorder"), endpoint("_ros2cli_4242"), endpoint("run_log")]
TWIST = "geometry_msgs/msg/Twist"


@pytest.mark.parametrize("publishers, subscribers, problems", [
    ([], [RUNTIME], []),
    ([SESSION], [RUNTIME], []),
    ([SESSION], [*LISTENERS, RUNTIME], []),
    ([endpoint("autorace_lap")], [endpoint("cmd_vel_adapter")], []),  # the simulator
    ([SESSION], LISTENERS, ["no_receiver"]),
    ([SESSION], [endpoint("robocar_runtime", TWIST)], ["no_receiver"]),
    ([SESSION], [RUNTIME, RUNTIME], ["several_receivers"]),
    ([SESSION], [RUNTIME, endpoint("cmd_vel_adapter")], ["several_receivers"]),
    ([endpoint("teleop")], [RUNTIME], ["unknown_publisher"]),
    ([SESSION, SESSION], [RUNTIME], ["several_publishers"]),
    ([SESSION, endpoint("teleop")], [RUNTIME], ["several_publishers", "unknown_publisher"]),
    ([endpoint("cmd_session", TWIST)], [RUNTIME], ["wrong_type"]),
])
def test_one_node_of_ours_sends_commands_and_one_carries_them_out(
        publishers, subscribers, problems):
    report = command_path(publishers, subscribers)
    assert report["problems"] == problems
    assert report["pass"] is (not problems)


def test_every_node_that_sends_commands_is_known():
    """A controller that is missing in the list would be refused on the robot."""
    sources = Path(__file__).resolve().parents[1] / "autorace_lane"
    senders = {re.search(r'super\(\).__init__\("(\w+)"', text).group(1)
               for text in map(Path.read_text, sources.glob("*.py"))
               if re.search(r'create_publisher\(\w+, "/cmd_vel",', text)}
    assert senders == set(COMMANDERS)
