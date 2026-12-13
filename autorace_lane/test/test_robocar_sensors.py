from types import SimpleNamespace

from sensor_msgs.msg import Image, LaserScan

from autorace_lane.check_robocar_sensors import (
    CAMERA_MAX_AGE_NS, COMMAND_TYPE, SensorCheck, camera, command_path, scan,
)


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
    msg = LaserScan(angle_increment=.1, range_min=.1, range_max=10., ranges=[float("inf")] * 4)
    assert scan(msg)[0]
    msg.ranges = [float("nan")] * 4
    assert not scan(msg)[0]


def test_command_path_requires_a_stamped_subscriber_and_at_most_one_publisher():
    def endpoint(name, topic_type=COMMAND_TYPE):
        return SimpleNamespace(node_namespace="/", node_name=name, topic_type=topic_type)

    runtime = endpoint("robocar_runtime")
    session = endpoint("cmd_session")
    assert command_path([], [runtime])["pass"]
    assert command_path([session], [runtime])["pass"]
    assert not command_path([session, endpoint("teleop")], [runtime])["pass"]
    assert not command_path([session], [endpoint("twist_only", "geometry_msgs/msg/Twist")])["pass"]
