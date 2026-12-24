"""The guard of the lane controller, driven through its own callbacks."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

from geometry_msgs.msg import PointStamped, TransformStamped, Twist
import pytest
from rclpy.time import Time
from sensor_msgs.msg import LaserScan

from autorace_lane.guard import LaneGuard


MS = 1_000_000


class Drive:
    """A guard with clocks set by hand; ages are in milliseconds."""

    def __init__(self):
        self.ros = self.steady = 10**12
        guard = self.guard = LaneGuard.__new__(LaneGuard)
        guard.get_clock = lambda: SimpleNamespace(now=lambda: Time(nanoseconds=self.ros))
        guard.steady_clock = SimpleNamespace(now=lambda: Time(nanoseconds=self.steady))
        guard.last_ros_now, guard.stamped_output, guard.scan_enabled = 0, False, True
        guard.sample = guard.scan = guard.command = guard.status = None
        guard.max_frame_age_ns, guard.max_frame_silence_ns = 400 * MS, 1000 * MS
        guard.max_scan_age_ns, guard.max_scan_silence_ns = 500 * MS, 1000 * MS
        guard.max_command_age_ns = 300 * MS
        guard.stop_distance_m, guard.forward_half_angle_rad = .35, math.radians(25)
        mount = TransformStamped()
        mount.transform.rotation.w = 1.
        guard.tf_buffer = Mock(lookup_transform=Mock(return_value=mount))
        guard.velocity_pub, guard.status_pub, guard.get_logger = Mock(), Mock(), Mock()

    def wait(self, ms):
        self.ros += ms * MS
        self.steady += ms * MS

    def frame(self, age=30, x=.5):
        msg = PointStamped()
        msg.header.stamp = Time(nanoseconds=self.ros - age * MS).to_msg()
        msg.point.x, msg.point.y = x, .6
        self.guard.on_center(msg)

    def scan(self, distance=2., age=20):
        msg = LaserScan(angle_min=-math.pi, angle_increment=math.tau / 360,
                        range_min=.05, range_max=12., ranges=[distance] * 360)
        msg.header.stamp = Time(nanoseconds=self.ros - age * MS).to_msg()
        self.guard.on_scan(msg)

    def ask(self, linear=.1, angular=.2):
        msg = Twist()
        msg.linear.x, msg.angular.z = linear, angular
        self.guard.on_command(msg)

    def result(self):
        self.guard.publish_command()
        command, = self.guard.velocity_pub.publish.call_args.args
        assert bool(command.linear.x) == (self.guard.status == "forwarding")
        return self.guard.status


@pytest.fixture
def drive():
    drive = Drive()
    drive.frame()
    drive.scan()
    drive.ask()
    assert drive.result() == "forwarding"
    return drive


def test_late_clear_scan_does_not_cancel_an_obstacle(drive):
    drive.scan(.20)
    assert drive.result() == "obstacle"
    drive.scan(5., age=70)
    drive.ask()
    assert drive.result() == "obstacle"


def test_robot_needs_a_new_command_after_an_obstacle(drive):
    drive.scan(.20)
    drive.wait(50)
    drive.scan()
    assert drive.result() == "waiting_for_command"
    drive.ask()
    assert drive.result() == "forwarding"


def test_scan_stamped_ahead_of_the_clock_stops_at_once_and_hides_nothing(drive):
    drive.scan(5., age=-400)
    assert drive.result() == "invalid_scan_stamp"
    for _ in range(3):
        drive.wait(100)
        drive.scan(.20, age=0)
    drive.wait(150)
    drive.ask()
    assert drive.result() == "obstacle"


@pytest.mark.parametrize("distance, reason", [
    (math.nan, "invalid_front_scan"), (0., "obstacle"),  # 0: closer than the lidar can measure
])
def test_blind_scan_stops_the_robot(drive, distance, reason):
    drive.wait(50)
    drive.scan(distance)
    drive.ask()
    assert drive.result() == reason


def test_command_is_not_repeated_for_long(drive):
    for expected in ("forwarding", "forwarding", "forwarding", "waiting_for_command"):
        drive.wait(80)
        drive.frame()
        drive.scan()
        assert drive.result() == expected


def test_same_frame_received_again_does_not_live_longer(drive):
    for age in range(19, 8, -1):  # the clock of the stamps stands, so only the other one tells
        drive.steady += 100 * MS
        drive.frame()
        drive.scan(age=age)
        drive.ask()
    assert drive.result() == "camera_silent"


def test_nothing_from_before_a_step_of_the_clock_is_used(drive):
    drive.ros -= 100 * MS
    assert drive.result() == "waiting_for_scan"
    drive.scan()
    assert drive.result() == "waiting_for_frame"
    drive.frame()
    assert drive.result() == "waiting_for_command"
    drive.ask()
    assert drive.result() == "forwarding"


def test_lost_lane_stops_the_robot(drive):
    drive.wait(30)
    drive.frame(x=math.nan)
    assert drive.result() == "lane_lost"
