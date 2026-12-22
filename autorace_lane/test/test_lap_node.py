import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from rclpy.time import Time

from autorace_lane.camera_model import CameraModel
from autorace_lane.landmarks import block_centres
from autorace_lane.lap_node import SPEED, LapController
from autorace_lane.lap_paths import GATE, ROADWORKS, START, connections
from autorace_lane.roadworks import RoadworksConfig
from autorace_lane.section_sensors import PlanarPose
from autorace_lane.start_brake import StartBrake, StartBrakeConfig
from autorace_lane.watchdog import LaneSample
from block_scan import from_local, lidar_hits


NOW = 100_000_000_000


@pytest.fixture
def lap():
    node = LapController.__new__(LapController)
    node.start = StartBrake(StartBrakeConfig())
    node.roadworks = RoadworksConfig()
    node.paths = connections()
    node.links = {"to_parking": "parking"}
    node.parking = node.gate = SimpleNamespace(stage="idle")
    node.origin = node.first_origin = PlanarPose(0, 0, 0., 0., 0.)
    node.correct_by_blocks, node.last_match, node.last_lane = True, 0, 0
    node.phase, node.time_fault = "start", False
    node.first_block, node.last_frame, node.last_scan = 1, 0, 0
    node.last_time = NOW - 50_000_000
    clock = SimpleNamespace(now=lambda: Time(nanoseconds=NOW))
    node.steady, node.get_clock = clock, lambda: clock
    node.get_parameter = lambda name: SimpleNamespace(value=True)
    node.pub, node.status = Mock(), Mock()
    node.sensors = Mock(odometry=[PlanarPose(NOW, NOW, 0., 0., 0.)])
    node.sensors.scan.points = np.empty((0, 2))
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


PLACE = (.10, 1.71, 3.10)


@pytest.fixture
def lost(lap):
    """The odometry puts the robot 9 cm and 3 degrees away from its real place at the blocks."""
    raw = PlanarPose(NOW, NOW, PLACE[0] + .06 - START[0], PLACE[1] - .07 - START[1], PLACE[2] - .05)
    points = from_local(lidar_hits(PLACE, block_centres(1, lap.roadworks)), raw.x, raw.y, raw.yaw)
    lap.phase, lap.sensors.odometry = "bumps", [raw]
    lap.sensors.scan = SimpleNamespace(stamp=1, points=points)
    return lap


def error_m(node):
    return math.dist(node.global_pose(node.sensors.odometry[0])[:2], PLACE[:2])


def test_blocks_in_the_scan_correct_the_place(lost):
    raw = lost.sensors.odometry[0]
    assert error_m(lost) == pytest.approx(math.hypot(.06, .07))
    for stamp in range(1, 15):
        lost.sensors.scan.stamp = stamp
        lost.correct_place(raw)
    assert lost.global_pose(raw) == pytest.approx(PLACE, abs=.015)
    # The report says where the odometry alone went wrong, seen from the robot.
    key, text = lost.status.call_args.args
    assert key == "correction"
    assert text == "+0.07 m ahead, -0.06 m left, +3 deg"


def test_each_scan_corrects_once_and_in_part(lost):
    raw, before = lost.sensors.odometry[0], error_m(lost)
    lost.correct_place(raw)
    after = error_m(lost)
    assert .6*before < after < .8*before
    lost.correct_place(raw)
    assert error_m(lost) == after


def test_correction_can_be_switched_off(lost):
    lost.correct_by_blocks = False
    lost.correct_place(lost.sensors.odometry[0])
    assert lost.origin == lost.first_origin


def test_section_gets_the_corrected_place(lost):
    lost.command = Mock(return_value=(.1, 0., "forwarding"))
    before = lost.global_pose(lost.sensors.odometry[0])
    lost.tick()
    pose = lost.command.call_args.args[0]
    assert math.dist(pose[:2], PLACE[:2]) < math.dist(before[:2], PLACE[:2]) - .02


def test_gate_section_gets_each_lane_middle_once(lap):
    lap.camera, lap.gate = CameraModel(lateral_m=0.), Mock()
    raw = PlanarPose(NOW, NOW, GATE[0] - .2 - START[0], GATE[1] - START[1], math.pi)
    lap.sensors.nearest_pose.return_value = raw
    lap.sensors.camera = SimpleNamespace(width=640, height=480)
    lap.lane_center, lap.lane_row = .5, .565
    lap.lane_sample = LaneSample(NOW, NOW, True)
    lap.observe_lane()
    lap.observe_lane()
    (ahead, left, pose), = [call.args for call in lap.gate.observe_lane.call_args_list]
    assert (ahead, left) == pytest.approx((.3455, 0.), abs=1e-3)
    assert pose == pytest.approx((.2, 0., 0.), abs=1e-9)
    lap.lane_sample = LaneSample(NOW + 1, NOW, False)
    lap.observe_lane()
    lap.gate.observe_lane.assert_called_once()
