import math
from types import SimpleNamespace
from unittest.mock import Mock

from geometry_msgs.msg import PointStamped
import pytest
from rclpy.time import Time

from autorace_lane.controller import LaneController, LanePID, PIDConfig
from autorace_lane.watchdog import LaneSample


@pytest.mark.parametrize(
    "center_x, expected_linear, expected_angular",
    [
        (0.35, 0.10, 0.30),
        (0.65, 0.10, -0.30),
        (0.5, 0.10, 0.0),
        (0.0, 0.10, 0.65),
        (1.0, 0.10, -0.65),
        (None, 0.0, 0.0),
        (math.nan, 0.0, 0.0),
        (1.01, 0.0, 0.0),
    ],
)
def test_p_command(center_x, expected_linear, expected_angular):
    assert LanePID(PIDConfig()).velocities(center_x, 1_000_000_000) == pytest.approx(
        (expected_linear, expected_angular)
    )


def test_derivative_uses_elapsed_frame_time():
    controller = LanePID(PIDConfig(kd=0.2))
    assert controller.velocities(0.65, 1_000_000_000)[1] == pytest.approx(-0.30)
    assert controller.velocities(0.60, 1_100_000_000)[1] == pytest.approx(0.0)
    assert controller.velocities(0.55, 1_300_000_000)[1] == pytest.approx(0.0)
    assert controller.velocities(0.50, 1_550_000_000)[1] == pytest.approx(0.08)


def test_integral_updates_once_per_frame():
    controller = LanePID(PIDConfig(ki=0.5))
    assert controller.velocities(0.40, 1_000_000_000)[1] == pytest.approx(0.20)
    assert controller.velocities(0.40, 1_100_000_000)[1] == pytest.approx(0.21)
    assert controller.velocities(0.30, 1_100_000_000)[1] == pytest.approx(0.21)
    assert controller.velocities(0.40, 1_400_000_000)[1] == pytest.approx(0.24)


@pytest.mark.parametrize("sign", [-1, 1])
def test_integral_blocks_saturation_and_can_unwind(sign):
    controller = LanePID(PIDConfig(ki=1.0, kd=0.4))
    saturated_x = (1.0 - sign * 0.9) / 2.0
    returned_x = (1.0 - sign * 0.2) / 2.0
    for i in range(4):
        assert controller.velocities(saturated_x, 1_000_000_000 + i * 100_000_000)[1] == (
            sign * 0.65
        )
    assert controller.integral == 0.0
    # The derivative saturates in the opposite direction to the I increment.
    assert controller.velocities(returned_x, 1_400_000_000)[1] == -sign * 0.65
    assert controller.integral == pytest.approx(sign * 0.02)


@pytest.mark.parametrize("bad_stamp", [800_000_000, 2_000_000_000])
def test_time_jump_discards_state(bad_stamp):
    controller = LanePID(PIDConfig(ki=0.5, kd=0.2))
    controller.velocities(0.4, 1_000_000_000)
    controller.velocities(0.4, 1_100_000_000)
    assert controller.integral > 0
    assert controller.velocities(0.3, bad_stamp)[1] == pytest.approx(0.4)
    assert controller.integral == 0.0


def test_lane_loss_discards_state():
    controller = LanePID(PIDConfig(ki=0.5, kd=0.2))
    controller.velocities(0.4, 1_000_000_000)
    controller.velocities(0.4, 1_100_000_000)
    assert controller.velocities(None, 1_200_000_000) == (0.0, 0.0)
    assert controller.velocities(0.3, 1_300_000_000)[1] == pytest.approx(0.4)


def test_run_ended_and_enabled_again_at_once_stops_the_robot():
    node, now = LaneController.__new__(LaneController), 10**9
    node.pid, node.center_x, node.last_ros_now = LanePID(PIDConfig()), .5, now
    node.sample = LaneSample(now, now, True)
    node.max_frame_age_ns = node.max_frame_silence_ns = 10**9
    node.steady_clock = SimpleNamespace(now=lambda: Time(nanoseconds=now))
    node.get_clock = lambda: node.steady_clock
    node.get_parameter = lambda name: SimpleNamespace(value=True)
    node.switch, node.velocity_pub = Mock(), Mock()
    speeds = []
    for ended in (False, True, False):
        node.switch.take_end.return_value = ended
        node.publish_command()
        speeds.append(node.velocity_pub.publish.call_args.args[0].linear.x)
    assert speeds == pytest.approx([.10, 0., .10])


def test_same_frame_received_again_does_not_live_longer():
    node, wall = LaneController.__new__(LaneController), SimpleNamespace(now=10**9)
    node.pid, node.sample = LanePID(PIDConfig()), None
    node.steady_clock = SimpleNamespace(now=lambda: Time(nanoseconds=wall.now))
    msg = PointStamped()
    msg.header.stamp = Time(nanoseconds=5 * 10**9).to_msg()
    msg.point.x = msg.point.y = .5
    node.on_center(msg)
    wall.now += 10**9
    node.on_center(msg)
    assert node.sample.received_ns == 10**9
    msg.header.stamp = Time(nanoseconds=6 * 10**9).to_msg()
    node.on_center(msg)
    assert node.sample.received_ns == 2 * 10**9
