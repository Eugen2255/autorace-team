import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from rclpy.time import Time

from autorace_lane.lap_node import SPEED, LapController
from autorace_lane.lap_paths import ROADWORKS, START, connections
from autorace_lane.roadworks import RoadworksConfig
from autorace_lane.section_sensors import PlanarPose
from autorace_lane.start_brake import StartBrake, StartBrakeConfig


NOW = 100_000_000_000


@pytest.fixture
def lap():
    node = LapController.__new__(LapController)
    node.start = StartBrake(StartBrakeConfig())
    node.roadworks = RoadworksConfig()
    node.paths = connections()
    node.links = {"to_parking": "parking"}
    node.parking = node.gate = SimpleNamespace(stage="idle")
    node.origin = PlanarPose(0, 0, 0., 0., 0.)
    node.phase, node.time_fault = "start", False
    node.first_block, node.last_frame, node.last_scan = 1, 0, 0
    node.last_time = NOW - 50_000_000
    clock = SimpleNamespace(now=lambda: Time(nanoseconds=NOW))
    node.steady, node.get_clock = clock, lambda: clock
    node.get_parameter = lambda name: SimpleNamespace(value=True)
    node.pub, node.status = Mock(), Mock()
    node.sensors = Mock(odometry=[PlanarPose(NOW, NOW, 0., 0., 0.)])
    node.sensors.readiness.return_value = None
    return node


def published(node):
    command, = node.pub.publish.call_args.args
    return command.twist.linear.x, command.twist.angular.z


def test_section_change_keeps_the_robot_moving(lap):
    lap.phase = "roadworks"
    finish = (ROADWORKS[0] - lap.roadworks.finish_m, ROADWORKS[1], math.pi)
    linear, _, status = lap.command(finish, NOW, NOW, .05)
    assert lap.phase == "to_parking"
    assert (linear, status) == (SPEED["to_parking"], "forwarding")


@pytest.mark.parametrize("travel, state", [(0., "waiting_green"), (.50, "accelerating")])
def test_obstacle_at_the_start_restarts_the_run_up(lap, travel, state):
    lap.start.state, lap.start.speed = "accelerating", .24
    lap.start_command = Mock(return_value=(.24, 0., "forwarding"))
    lap.sensors.odometry = [PlanarPose(NOW, NOW, travel, 0., 0.)]
    lap.sensors.scan.points = np.array([[travel + .15, 0.]])
    lap.tick()
    assert published(lap) == (0., 0.)
    assert (lap.start.state, lap.start.speed) == (state, 0.)


def test_unreadable_frame_stops_the_run_up(lap):
    lap.start.state, lap.start.speed = "accelerating", .20
    lap.sensors.frame.stamp_ns = NOW - 10_000_000
    lap.sensors.nearest_pose.return_value = lap.sensors.odometry[0]
    lap.bridge = Mock()
    lap.bridge.imgmsg_to_cv2.side_effect = TypeError("cannot reshape 1 byte")
    lap.tick()
    assert published(lap) == (0., 0.)
    assert lap.start.speed == 0.
    lap.sensors.reject_frame.assert_called_once()


def test_start_position_is_the_simulated_one(lap):
    assert lap.global_pose(lap.sensors.odometry[0]) == pytest.approx(START)
