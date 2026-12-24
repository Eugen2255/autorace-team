import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch_ros.actions import Node
import pytest
from sensor_msgs.msg import Image, Imu, LaserScan

from autorace_lane.check_robocar_sensors import (
    CAMERA_MAX_AGE_NS, COMMAND_TYPE, SCAN_MAX_AGE_NS, SensorCheck, camera, command_path, imu,
    lidar_mount, scan,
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
    (180, 100, math.nan, False),  # the robot has to back out of the parking cell
    (0, 20, math.nan, True), (-115, 23, math.nan, True),  # far walls, measured on the robot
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


@pytest.mark.parametrize("yaw, forward, passes", [
    (0., True, True), (math.pi, True, False), (-math.pi, False, True),
])
def test_forward_lidar_requires_the_correct_transform(yaw, forward, passes):
    q = SimpleNamespace(x=0., y=0., z=math.sin(yaw / 2), w=math.cos(yaw / 2))
    pose = SimpleNamespace(transform=SimpleNamespace(rotation=q))
    tf = SimpleNamespace(lookup_transform=lambda *_: pose)
    result = lidar_mount(tf, "laser_frame", forward)
    assert result["pass"] is passes
    assert result["yaw_deg"] == pytest.approx(math.degrees(yaw))
    q.z = q.w = 0.
    assert not lidar_mount(tf, "laser_frame", forward)["pass"]
    assert not lidar_mount(tf, None, forward)["pass"]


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


def test_command_path_requires_a_stamped_subscriber_and_at_most_one_publisher():
    def endpoint(name, topic_type=COMMAND_TYPE):
        return SimpleNamespace(node_namespace="/", node_name=name, topic_type=topic_type)

    runtime = endpoint("robocar_runtime")
    session = endpoint("cmd_session")
    assert command_path([], [runtime])["pass"]
    assert command_path([session], [runtime])["pass"]
    assert not command_path([session, endpoint("teleop")], [runtime])["pass"]
    assert not command_path([session], [endpoint("twist_only", "geometry_msgs/msg/Twist")])["pass"]
    # A recorder or "ros2 topic echo" listens to /cmd_vel but does not drive.
    listeners = [endpoint("rosbag2_recorder"), endpoint("_ros2cli_4242"), endpoint("run_log")]
    assert not command_path([session], listeners)["pass"]
    assert command_path([session], [*listeners, runtime])["pass"]
