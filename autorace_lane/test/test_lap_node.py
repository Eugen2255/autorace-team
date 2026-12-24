import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
from geometry_msgs.msg import PointStamped
import numpy as np
import pytest
from rclpy.parameter import Parameter
from rclpy.time import Time

from autorace_lane import lap_node
from autorace_lane.camera_model import CameraModel
from autorace_lane.controller import LanePID, PIDConfig
from autorace_lane.enable_switch import EnableSwitch
from autorace_lane.gate_finish import GateFinishConfig
from autorace_lane.landmarks import block_centres
from autorace_lane.lap_node import (
    OBSTACLE_PATIENCE_TICKS, SPEED, ZONE_EDGE_X, LapController, section_pose,
)
from autorace_lane.lap_paths import GATE, PARKING, ROADWORKS, START, connections
from autorace_lane.parking import ParkingConfig
from autorace_lane.roadworks import (
    RoadworksConfig, SeenBlock, SeenSlalom, first_block_side, likely_block_side, path_at,
    seen_blocks, to_local,
)
from autorace_lane.section_sensors import PlanarPose
from autorace_lane.start_brake import StartBrakeConfig
from block_scan import from_local, lidar_hits
from gap_scan import scan_with_gap
from sensor_messages import odometry, picture, sensors_without_ros, stamped


NOW = 100_000_000_000
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


@pytest.fixture
def lap():
    node = LapController.__new__(LapController)
    node.start_config, node.roadworks = StartBrakeConfig(), RoadworksConfig()
    node.parking_config, node.gate_config = ParkingConfig(), GateFinishConfig()
    node.pid = LanePID(PIDConfig(speed_mps=SPEED["bumps"]))
    node.paths = connections()
    node.links = {phase: phase.removeprefix("to_") for phase in node.paths if phase != "bumps"}
    node.forget_lane()
    node.parameters = {"enabled": True, "start_without_signal": False}
    node.get_parameter = lambda name: SimpleNamespace(value=node.parameters[name])
    node.declare_parameter = Mock(return_value=SimpleNamespace(value=False))
    node.add_on_set_parameters_callback = node.create_subscription = Mock()
    node.switch = EnableSwitch(node)
    node.last_time = NOW - 50_000_000
    node.new_lap()
    node.origin = node.first_origin = PlanarPose(0, 0, 0., 0., 0.)
    node.start_place = START
    node.speed, node.max_turn_rps = dict(SPEED), .80
    node.correct_by_blocks, node.first_block = True, 1
    node.time = NOW
    clock = SimpleNamespace(now=lambda: Time(nanoseconds=node.time))
    node.steady, node.get_clock = clock, lambda: clock
    node.get_logger = Mock()

    def set_parameters(changes):
        assert node.switch.check(changes).successful
        node.parameters.update({p.name: p.value for p in changes})

    node.set_parameters = set_parameters
    node.pub, node.status = Mock(), Mock()
    node.sensors = Mock(odometry=[PlanarPose(NOW, NOW, 0., 0., 0.)])
    node.sensors.pose_now = lambda now: node.sensors.odometry[-1]
    node.sensors.scan.points = np.empty((0, 2))
    node.sensors.points_around = lambda pose: to_local(
        node.sensors.scan.points, pose.x, pose.y, pose.yaw)
    node.sensors.readiness.return_value = node.sensors.picture.return_value = None
    node.sensors.pose_is_due.return_value = False
    node.sensors.pictures, node.sensors.lidar_at = [(NOW, None)], (0., 0.)
    node.readable = Mock(return_value=None)
    return node


def enable(node, value):
    node.set_parameters([Parameter("enabled", value=value)])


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


@pytest.mark.parametrize("state, moves", [("waiting_green", False), ("accelerating", True)])
def test_unreadable_frame_is_no_green_but_does_not_stop_the_run_up(lap, state, moves):
    del lap.readable
    lap.bridge = Mock()
    lap.bridge.imgmsg_to_cv2.side_effect = TypeError("cannot reshape 1 byte")
    lap.start.state = state
    lap.sensors.picture.return_value = NOW, None, lap.sensors.odometry[0]
    lap.tick()
    assert (published(lap)[0] > 0.) is moves
    assert lap.start.state == state


@pytest.fixture
def on_the_track(lap):
    """Drive by real SectionSensors; the function moves the time on and gives the readings."""
    def go_on(seconds, camera="good"):
        for _ in range(round(seconds * 20)):
            lap.time += 50_000_000
            pose = lap.sensors.odometry[-1]
            lap.sensors.on_odom(odometry(lap.time, pose.x, pose.y, pose.yaw))
            lap.sensors.on_scan(stamped(scan_with_gap(0, 0, laser_yaw=0.), lap.time))
            if camera != "silent":
                lap.sensors.on_image(picture(lap.time, covered=camera == "covered"))
                see_lane(lap, lap.time, None if camera == "covered" else .5)
            lap.tick()
        return any(published(lap)), lap.status.call_args.args[1]

    def stand(phase):
        place = {"start": START, "roadworks": ROADWORKS, "parking": PARKING, "gate": GATE}.get(
            phase) or tuple(lap.paths[phase][0, :3])
        put(lap, phase, place)
        lap.camera, lap.sensors = CameraModel(), sensors_without_ros(lap.steady)
        lap.sensors.on_odom(odometry(
            lap.time, place[0] - START[0], place[1] - START[1], place[2]))
        lap.start.state = "accelerating" if phase == "start" else "stopped"
        lap.first_block = 1
        return go_on

    return stand


@pytest.mark.parametrize("fault, reason", [
    ("silent", "stale_frame"), ("covered", "camera_covered"),
])
@pytest.mark.parametrize("phase", [
    "start", "to_bumps", "bumps", "to_roadworks", "roadworks", "to_parking", "parking", "to_gate",
    "gate",
])
def test_robot_stands_in_every_section_until_the_camera_is_back(on_the_track, phase, fault, reason):
    go_on = on_the_track(phase)
    assert go_on(.3)[0]
    assert go_on(.4, fault)[0]  # one lost picture is no reason to stop
    assert go_on(.05, fault) == (False, reason)
    assert go_on(20., fault) == (False, reason)  # no wait ends it
    assert go_on(.1)[0]


def test_operator_cannot_send_the_robot_off_without_a_camera(lap, on_the_track):
    go_on = on_the_track("start")
    lap.start.state = "waiting_green"
    lap.parameters["start_without_signal"] = True
    assert go_on(1., "silent") == (False, "waiting_for_frame")
    assert lap.start.state == "waiting_green"
    assert go_on(.1)[0]  # the request has stayed in force


@pytest.mark.parametrize("phase, waited", [
    ("roadworks", lambda lap: (lap.time - lap.entered_ns) / 1e9),
    ("parking", lambda lap: (lap.time - lap.parking.selecting_since_ns) / 1e9),
    ("gate", lambda lap: (lap.time - lap.gate.stopped_ns) / 1e9),
])
def test_time_without_a_camera_is_no_time_spent_on_looking(lap, on_the_track, phase, waited):
    go_on = on_the_track(phase)
    if phase == "roadworks":
        lap.first_block = None
        lap.find_first_block = Mock()
    elif phase == "parking":
        lap.parking.stage = "selecting"
    else:
        lap.gate.stop_at_the_gate(lap.time)
    go_on(1.)
    assert waited(lap) == pytest.approx(1., abs=.06)
    go_on(30., "silent")
    assert waited(lap) == pytest.approx(1.4, abs=.06)  # the last picture has served for 0.4 s
    go_on(.5)
    assert waited(lap) == pytest.approx(1.9, abs=.06)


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


@pytest.mark.parametrize("phase, turned", [("roadworks", True), ("parking", False)])
def test_two_displaced_blocks_seen_from_the_parking_do_not_turn_the_robot(lap, phase, turned):
    parked = -.68, .72, math.pi / 2
    raw = PlanarPose(NOW, NOW, parked[0] - START[0], parked[1] - START[1], parked[2])
    blocks = block_centres(-1, lap.roadworks) + [[0., .045], [0., -.045], [0., .045]]
    lap.phase, lap.first_block, lap.sensors.odometry = phase, -1, [raw]
    lap.sensors.scan = SimpleNamespace(stamp=1, points=from_local(
        lidar_hits(parked, blocks[1:]), raw.x, raw.y, raw.yaw))
    for stamp in range(1, 11):
        lap.sensors.scan.stamp = stamp
        lap.correct_place(raw)
    x, y, yaw = lap.global_pose(raw)
    assert (abs(math.degrees(yaw - parked[2])) > 4.) == turned
    assert math.dist((x, y), parked[:2]) < (.30 if turned else .08)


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
    lap.camera, lap.gate = CameraModel(lateral_m=.03), Mock()  # the detector takes it into account
    raw = PlanarPose(NOW, NOW, GATE[0] - .2 - START[0], GATE[1] - START[1], math.pi)
    lap.sensors.nearest_pose.return_value = raw
    lap.sensors.camera = SimpleNamespace(width=640, height=480)
    see_lane(lap, NOW, .5, .565)
    lap.sensors.pose_is_due.return_value = True  # /odom is late: the middle waits for its pose
    lap.observe_lane(lap.gate.lane, GATE)
    lap.gate.lane.observe.assert_not_called()
    lap.sensors.pose_is_due.return_value = False
    lap.observe_lane(lap.gate.lane, GATE)
    lap.observe_lane(lap.gate.lane, GATE)
    (ahead, left, pose), = [call.args for call in lap.gate.lane.observe.call_args_list]
    assert (ahead, left) == pytest.approx((.3455, 0.), abs=1e-3)
    assert pose == pytest.approx((.2, 0., 0.), abs=1e-9)
    see_lane(lap, NOW + 1, None)
    lap.observe_lane(lap.gate.lane, GATE)
    lap.gate.lane.observe.assert_called_once()


def test_lane_middles_of_another_section_are_not_used(lap):
    lap.start_lane.observe = lap.gate.lane.observe = Mock()
    see_lane(lap, NOW - 1, .5)
    lap.tick()
    assert lap.stage() == "start/waiting_green"
    lap.start.state = "accelerating"
    lap.observe_lane(lap.start_lane, START)
    see_lane(lap, NOW, .5)
    lap.enter("gate")
    lap.observe_lane(lap.gate.lane, GATE)
    lap.gate.lane.observe.assert_not_called()


def test_lane_middle_from_the_future_does_not_hide_the_others(lap):
    lap.camera = CameraModel()
    lap.sensors.camera = SimpleNamespace(width=640, height=480)
    lap.sensors.nearest_pose.return_value = lap.sensors.odometry[0]
    lap.sensors.pose_is_due = lambda stamp: stamp > NOW
    see_lane(lap, NOW + 2_000_000_000, .5)
    see_lane(lap, NOW - 10_000_000, .5)
    lane = Mock()
    lap.observe_lane(lane, GATE)
    lane.observe.assert_called_once()


def test_middle_by_one_tape_steers_but_does_not_turn_the_lane(lap):
    lap.camera, lane = CameraModel(), Mock()
    lap.sensors.camera = SimpleNamespace(width=640, height=480)
    lap.sensors.nearest_pose.return_value = lap.sensors.odometry[0]
    put(lap, "bumps", tuple(lap.paths["bumps"][0, :3]))
    see_lane(lap, NOW, .4, tapes=1.)
    lap.observe_lane(lane, GATE)
    lane.observe.assert_not_called()
    (linear, angular), = drive(lap, .05)
    assert linear == SPEED["bumps"] and angular > .1


def see_lane(node, stamp, center, row=.565, tapes=2.):
    """The detector's message; without a lane its point is not a number."""
    msg = PointStamped()
    msg.header.stamp = Time(nanoseconds=stamp).to_msg()
    if center is None:
        center, row, tapes = math.nan, math.nan, 0.
    msg.point.x, msg.point.y, msg.point.z = center, row, tapes
    node.on_center(msg)


def drive(node, seconds, until=lambda: False):
    """Tick at 20 Hz; the odometry follows the commands exactly. Return the commands."""
    commands = []
    for _ in range(round(seconds * 20)):
        node.time += 50_000_000
        raw = node.sensors.odometry[-1]
        node.sensors.odometry = [PlanarPose(node.time, node.time, raw.x, raw.y, raw.yaw)]
        node.sensors.scan.stamp = node.time
        node.tick()
        linear, angular = published(node)
        yaw = raw.yaw + angular * .05
        node.sensors.odometry = [PlanarPose(
            node.time, node.time, raw.x + linear*.05*math.cos(yaw),
            raw.y + linear*.05*math.sin(yaw), yaw)]
        commands.append((linear, angular))
        if until():
            break
    return commands


def put(node, phase, place):
    """Let the robot stand at a place on the track, at the beginning of a section."""
    node.enter(phase)
    node.start.state = "stopped"
    node.last_time = node.time
    node.entered_ns = node.time
    node.origin = node.first_origin = PlanarPose(0, 0, 0., 0., 0.)
    node.sensors.odometry = [PlanarPose(node.time, node.time, place[0] - START[0],
                                        place[1] - START[1], place[2])]
    node.observation = Mock(return_value=None)


def in_track(node, points):
    """Lidar points of things that stand at the given places on the track."""
    node.sensors.scan.points = np.asarray(points, dtype=float).reshape(-1, 2) - START[:2]


def test_enabling_again_begins_a_new_lap(lap):
    put(lap, "roadworks", ROADWORKS)
    lap.status("first_block", "left")
    enable(lap, False)
    lap.tick()
    assert (lap.phase, lap.start.state, lap.first_block) == ("start", "waiting_green", None)
    enable(lap, True)
    lap.start_command = Mock(return_value=(0., 0., "waiting_green"))
    lap.tick()
    # The start line is where the robot stands now, not where it stood the first time.
    assert lap.global_pose(lap.sensors.odometry[0]) == pytest.approx(START)


def test_enabling_after_the_finish_begins_a_new_lap(lap):
    put(lap, "gate", GATE)
    lap.gate.stage = "finished"
    lap.tick()
    assert lap.phase == "finished"
    drive(lap, 1.)
    assert lap.phase == "finished"
    lap.set_parameters([Parameter("enabled", value=True)])
    lap.sensors.readiness.return_value = "camera_silent"
    lap.tick()
    assert (lap.phase, lap.stage()) == ("start", "start/waiting_green")


def test_run_ended_and_enabled_again_between_two_ticks_begins_a_new_lap(lap):
    put(lap, "to_parking", lap.paths["to_parking"][30, :3])
    assert drive(lap, .1)[-1][0] > 0
    enable(lap, False)
    enable(lap, True)
    assert drive(lap, .05) == [(0., 0.)]
    assert lap.stage() == "start/waiting_green"


def test_new_lap_needs_a_new_green(lap):
    lap.start.state = "stopped"
    enable(lap, False)
    lap.tick()
    enable(lap, True)
    lap.observation = Mock(return_value=None)
    assert not any(any(command) for command in drive(lap, 3.))


def test_robot_moved_by_hand_before_the_green_starts_from_its_new_place(lap):
    lap.observation = Mock(return_value=None)
    lap.sensors.odometry = [PlanarPose(NOW, NOW, .10, -.05, .08)]
    lap.tick()
    assert lap.global_pose(lap.sensors.odometry[0]) == pytest.approx(START)


def test_robot_put_behind_its_place_on_the_start_knows_it(lap):
    lap.start_place = START[0] - .23, *START[1:]
    lap.observation = Mock(return_value=None)
    lap.sensors.odometry = [PlanarPose(NOW, NOW, .10, -.05, .08)]
    lap.tick()
    assert lap.global_pose(lap.sensors.odometry[0]) == pytest.approx(lap.start_place)


@pytest.mark.parametrize("farther", [-.10, 0., .10])
def test_braking_zone_tells_how_far_along_the_lane_the_robot_is(lap, farther):
    """The robot stands behind the place where it was meant to be put, or ahead of it."""
    put(lap, "start", START)
    del lap.observation
    lap.start.state = "accelerating"
    edge = ZONE_EDGE_X - START[0] + farther
    lap.sensors.picture.side_effect = lambda seen, now: (now, None, lap.sensors.odometry[-1])
    lap.readable = Mock(return_value=np.zeros((1, 1, 3), np.uint8))

    def distance(image, config):
        ahead = edge - lap.sensors.odometry[-1].x
        return ahead if .18 <= ahead <= .45 else None

    with patch("autorace_lane.lap_node.braking_entry_distance", distance):
        drive(lap, 40., until=lambda: lap.phase == "to_bumps")
    assert lap.phase == "to_bumps"
    x = lap.global_pose(lap.sensors.odometry[-1])[0]
    assert x == pytest.approx(START[0] + lap.sensors.odometry[-1].x - farther, abs=1e-6)
    assert x == pytest.approx(ZONE_EDGE_X + lap.start_config.stop_inside_m, abs=.03)


def test_robot_stands_long_enough_in_the_braking_zone(lap):
    """The regulations ask for 1 s without motion, and the wheels may roll on for half a second."""
    put(lap, "start", START)
    commands = drive(lap, 5., until=lambda: lap.phase == "to_bumps")
    assert lap.phase == "to_bumps"
    assert 1.5 <= .05 * commands.count((0., 0.)) < 2.


def test_operator_can_start_without_the_signal_once(lap):
    lap.observation = Mock(return_value=None)
    assert not any(any(command) for command in drive(lap, 1.))
    lap.parameters["start_without_signal"] = True
    assert drive(lap, 1.)[-1][0] > 0
    drive(lap, 20., until=lambda: lap.phase == "to_bumps")
    assert not lap.parameters["start_without_signal"]


def test_obstacle_on_the_line_does_not_cancel_the_request_to_start(lap):
    lap.observation = Mock(return_value=None)
    lap.parameters["start_without_signal"] = True
    in_track(lap, [(START[0] + .13, START[1])])
    commands = drive(lap, 5.)
    assert any(any(command) for command in commands[:5])
    assert not any(any(command) for command in commands[-40:])
    in_track(lap, [])
    assert drive(lap, 1.)[-1][0] > .2


def test_red_frame_between_two_ticks_interrupts_the_green(lap):
    lap.readable = lambda picture: picture
    lap.start.signal = Mock(read=lambda picture: picture)
    lap.sensors.pictures = [(NOW - 200_000_000, "red")]
    lap.tick()
    colors = ("green", "green", "red", "green", "green", "green", "green")
    for number, color in enumerate(colors):  # 30 frames and 20 ticks a second
        stamp = NOW + 33_000_000 * number
        lap.sensors.pictures.append((stamp, color))
        lap.time = stamp + 1_000_000
        if number % 3 != 2:  # the red one and the next green one come before the same tick
            lap.tick()
        assert lap.start.state == "waiting_green"
    lap.sensors.pictures += [(stamp + 33_000_000, "green")]
    drive(lap, .05)
    assert lap.start.state == "accelerating"


@pytest.mark.parametrize("state", ["braking", "stopped"])
def test_late_request_to_start_without_the_signal_is_forgotten(lap, state):
    lap.observation = Mock(return_value=None)
    lap.start.state = state
    lap.parameters["start_without_signal"] = True
    lap.tick()
    assert not lap.parameters["start_without_signal"]


def test_disabling_cancels_the_request_to_start_without_the_signal(lap):
    enable(lap, False)
    lap.parameters["start_without_signal"] = True
    lap.tick()
    assert not lap.parameters["start_without_signal"]
    lap.parameters["start_without_signal"] = True  # given before the robot is enabled
    lap.tick()
    assert lap.parameters["start_without_signal"]


@pytest.mark.parametrize("enabled, kept", [(True, True), (False, False)])
def test_request_given_after_the_finish_is_for_the_next_start(lap, enabled, kept):
    lap.observation = Mock(return_value=None)
    lap.start.state = "stopped"
    lap.enter("finished")
    lap.switch.is_over = True
    lap.parameters["start_without_signal"] = True
    drive(lap, .5)
    assert lap.parameters["start_without_signal"]
    enable(lap, enabled)
    lap.tick()
    assert lap.stage().startswith("start/")
    assert lap.parameters["start_without_signal"] is kept
    if kept:
        assert drive(lap, 1.)[-1][0] > 0


def test_missed_braking_zone_does_not_stop_the_lap(lap):
    put(lap, "start", START)
    lap.start.state = "accelerating"
    drive(lap, 40., until=lambda: lap.phase == "to_bumps")
    assert lap.phase == "to_bumps"
    x = lap.global_pose(lap.sensors.odometry[0])[0]
    assert 1.12 < x < 1.48  # the axle stood inside the zone


@pytest.mark.parametrize("step_s, fault", [(.2, False), (5., True)])
def test_only_a_large_step_of_the_clock_back_ends_the_lap(lap, step_s, fault):
    lap.last_time = NOW + round(step_s * 1e9)
    lap.start.state = "accelerating"
    lap.start_command = Mock(return_value=(.1, 0., "forwarding"))
    lap.tick()
    assert lap.time_fault is fault
    assert (published(lap)[0] == 0.) is fault


def test_lost_lane_is_driven_by_odometry_after_a_stop(lap):
    start = tuple(lap.paths["bumps"][0, :3])
    put(lap, "bumps", (start[0] + .05, start[1], start[2]))
    commands = drive(lap, 60., until=lambda: lap.phase == "to_roadworks")
    assert not any(any(command) for command in commands[:28])  # it stops first
    assert lap.phase == "to_roadworks"
    x, y, _ = lap.global_pose(lap.sensors.odometry[0])
    assert math.dist((x, y), lap.paths["to_roadworks"][0, :2]) < lap_node.LOST_LANE_MPS


@pytest.mark.parametrize("measured", [.92, .95, 1., 1.05])
def test_zigzag_ends_for_odometry_that_measures_wrongly_too(lap, measured):
    end = lap.paths["bumps"][-1]
    place = START[:2] + measured * (end[:2] - START[:2])
    put(lap, "bumps", (*place, end[2]))
    for _ in range(20):
        see_lane(lap, lap.time, .5)
        drive(lap, .05)
    assert lap.phase == "to_roadworks"


def test_camera_takes_over_when_the_lane_is_seen_again(lap):
    put(lap, "bumps", tuple(lap.paths["bumps"][0, :3]))
    drive(lap, 3.)
    assert lap.by_odometry
    for _ in range(30):
        see_lane(lap, lap.time, .5)
        drive(lap, .05)
    assert not lap.by_odometry
    assert published(lap)[0] == SPEED["bumps"]


@pytest.mark.parametrize("every", [2, 5, 10])
def test_single_frames_without_the_lane_do_not_stop_the_robot(lap, every):
    put(lap, "bumps", tuple(lap.paths["bumps"][0, :3]))
    for tick in range(100):
        see_lane(lap, lap.time, None if tick % every == 1 else .5)
        assert drive(lap, .05)[0][0] == SPEED["bumps"]
    assert not lap.by_odometry


def test_lane_seen_now_and_then_is_driven_by_odometry(lap):
    put(lap, "bumps", tuple(lap.paths["bumps"][0, :3]))
    commands = []
    for tick in range(140):
        see_lane(lap, lap.time, .5 if tick % 16 == 0 else None)  # one good frame in 0.8 s
        commands += drive(lap, .05)
    assert lap.by_odometry
    assert all(linear > 0. for linear, _ in commands[80:])


def test_two_late_frames_do_not_send_the_robot_off_the_camera(lap):
    put(lap, "bumps", tuple(lap.paths["bumps"][0, :3]))
    for _ in range(2):
        for _ in range(16):  # the lane is seen for 0.8 s, then one frame is late
            see_lane(lap, lap.time, .5)
            drive(lap, .05)
        commands = drive(lap, .5)
        assert commands[-1] == (0., 0.)
    see_lane(lap, lap.time, .5)
    assert drive(lap, .05)[0][0] == SPEED["bumps"]
    assert not lap.by_odometry


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("shift", [.16, -.16])
def test_displaced_blocks_are_judged_together(lap, side, shift):
    """The blocks stand 16 cm farther along the lane than they should, or nearer."""
    put(lap, "roadworks", ROADWORKS)
    lap.first_block, lap.correct_by_blocks = None, False
    config = lap.roadworks
    points = []
    for number in range(3):
        centre = config.first_block_m + shift + number * config.block_spacing_m
        points += [(centre - .042, side * (-1)**number * .188 + dy)
                   for dy in np.linspace(-.05, .05, 6)]
    points = from_local(np.array(points), *ROADWORKS)
    in_track(lap, points)
    drive(lap, 1.)
    assert lap.first_block == side
    assert [b.near_m for b in lap.slalom.blocks] == pytest.approx(
        [config.first_block_m + shift - .042 + number * config.block_spacing_m
         for number in range(3)], abs=.01)


# The near faces of the blocks on the real track, metres along the section, and their edges at the
# way past them: in the drive of 24 December 2026 that failed here, an hour before it and in the
# whole lap of the evening.
REAL_BLOCKS = {
    "failed": ((.764, -.122, -.32), (1.173, .152, .36), (1.589, -.125, -.30)),
    "earlier": ((.575, -.06, -.31), (1.065, .12, .37), (1.52, -.06, -.30)),
    "whole lap": ((.620, -.140, -.33), (1.069, .137, .33), (1.406, -.136, -.33)),
}


@pytest.mark.parametrize("mirrored", [1, -1])
@pytest.mark.parametrize("layout", REAL_BLOCKS)
def test_way_past_the_blocks_where_they_really_stand(lap, layout, mirrored):
    put(lap, "roadworks", ROADWORKS)
    lap.first_block, lap.correct_by_blocks, lap.max_turn_rps = None, False, .30
    blocks = [(near, mirrored * inner, mirrored * outer)
              for near, inner, outer in REAL_BLOCKS[layout]]
    outline = [(near + dx, y) for near, inner, outer in blocks for dx in np.linspace(0., .12, 8)
               for y in np.linspace(inner, outer, 12)]
    in_track(lap, from_local(np.array([
        (near, y) for near, inner, outer in blocks for y in np.linspace(inner, outer, 12)
    ]), *ROADWORKS))
    body = [(x, y) for x in np.linspace(-.205, .076, 12) for y in (-.11, .11)]
    nearest, to_tape = 1., 1.

    def past():
        nonlocal nearest, to_tape
        pose = section_pose(lap.global_pose(lap.sensors.odometry[-1]), ROADWORKS)
        corners = from_local(np.array(body), *pose)
        gaps = np.linalg.norm(corners[:, None] - np.array(outline)[None], axis=2)
        half_width = np.interp(corners[:, 0], (0., .42), (.245, .32))  # the lane widens there
        nearest = min(nearest, gaps.min())
        to_tape = min(to_tape, (half_width - abs(corners[:, 1])).min())
        return lap.phase == "to_parking"

    commands = drive(lap, 60., until=past)
    assert lap.phase == "to_parking"
    assert lap.first_block == -mirrored
    assert min(linear for linear, _ in commands) >= 0.  # it has not had to back up
    assert max(abs(angular) for _, angular in commands) <= .30 + 1e-9
    assert nearest > .020
    assert to_tape > .020


def test_lane_puts_the_robot_back_into_its_place_before_the_blocks(lap):
    """By the roadworks the odometry is centimetres off, more than there is to spare there."""
    put(lap, "roadworks", ROADWORKS)
    lap.first_block, lap.lane_map = None, Mock()
    lap.lane_map.fix.return_value = SimpleNamespace(dx=.10, dy=-.03, dyaw=.04)
    in_track(lap, np.empty((0, 2)))
    lap.tick()
    assert lap.global_pose(lap.sensors.odometry[-1]) == pytest.approx(ROADWORKS)
    lap.correct_by_blocks = False  # as on the real track
    drive(lap, .3)
    x, y, yaw = lap.global_pose(lap.sensors.odometry[-1])  # moved once, not at every tick
    assert (x, y) == pytest.approx((ROADWORKS[0] + .10, ROADWORKS[1] - .03))
    assert math.remainder(yaw - ROADWORKS[2], math.tau) == pytest.approx(.04)


def test_lane_is_watched_on_the_way_and_between_the_blocks_but_not_in_the_parking(lap):
    lap.correct_by_blocks, lap.lane_map = False, Mock()
    lap.lane_map.fix.return_value = None
    lap.new_middles = Mock(side_effect=lambda: iter([(.35, .01, "pose", True)]))
    raw = lap.sensors.odometry[0]
    lap.phase = "bumps"
    lap.watch_lane(raw, NOW)
    lap.watch_lane(raw, NOW + 500_000_000)
    assert lap.lane_map.observe.call_count == 2
    lap.lane_map.fix.assert_called_once()  # once a second is enough
    lap.phase = "roadworks"
    lap.watch_lane(raw, NOW + 2_000_000_000)
    lap.phase = "parking"
    lap.watch_lane(raw, NOW + 4_000_000_000)
    assert lap.lane_map.observe.call_count == 3
    lap.enter("to_gate")  # what was seen before the parking does not count any more
    lap.lane_map.forget.assert_called_once()
    lap.watch_lane(raw, NOW + 6_000_000_000)
    assert lap.lane_map.observe.call_count == 4


def test_blocks_stay_where_the_lidar_saw_them_when_the_lane_corrects_the_place(lap):
    blocks = tuple(SeenBlock(.60 + .4 * k, .12, side) for k, side in enumerate((-1, 1, -1)))
    lap.slalom, lap.lane_map = SeenSlalom(blocks, .10, .75), Mock()
    lap.lane_map.fix.return_value = SimpleNamespace(dx=.02, dy=-.03, dyaw=.05)
    raw = lap.sensors.odometry[-1]

    def from_the_robot():
        here = section_pose(lap.global_pose(raw), ROADWORKS)
        return to_local(np.array([(b.near_m, b.side * b.inner_m) for b in lap.slalom.blocks]), *here)

    before = from_the_robot()
    lap.correct_by_lane(raw)
    assert from_the_robot() == pytest.approx(before)
    assert lap.slalom.blocks[0].near_m != pytest.approx(blocks[0].near_m, abs=.01)


@pytest.mark.parametrize("points, stops", [
    ([(.10, 0.)], True),  # a thing as thin as a stick is seen in one point
    ([(.10, 0.), (.10, .002), (.19, .004)], True),
    ([(.10, .110)], False),  # the noise of a block that stands beside the way
    ([(.10, .110), (.05, -.110)], False),
    ([(.10, .110), (.10, .111), (.10, .112)], True),
])
def test_thin_thing_ahead_stops_the_robot_between_the_blocks(lap, points, stops):
    blocks = tuple(SeenBlock(.60 + .4 * k, .12, side) for k, side in enumerate((-1, 1, -1)))
    lap.phase, lap.slalom = "roadworks", SeenSlalom(blocks, .10, .75)
    lap.sensors.scan.points = np.array(points)
    assert lap.blocked(lap.sensors.odometry[0], .10, 0.) is stops


def test_way_leaves_more_room_to_the_blocks_at_every_new_attempt():
    blocks = tuple(SeenBlock(.76 + .4 * k, .12, side) for k, side in enumerate((-1, 1, -1)))
    way = SeenSlalom(blocks, .10, .75)
    aside = [abs(gain) for gain, *_ in (way.shifts()[0], way.farther().shifts()[0])]
    assert aside[1] > aside[0] + .008
    assert way.farther().farther().farther().share == pytest.approx(1.05)


def test_blocks_are_found_in_the_scan_of_the_drive_that_failed():
    points = np.load(FIXTURES / "real_track" / "roadworks_scan.npy")
    assert first_block_side(points, RoadworksConfig()) is None
    assert likely_block_side(points, RoadworksConfig()) == 1  # so the robot went the wrong way
    blocks = seen_blocks(points)
    assert [block.side for block in blocks] == [-1, 1, -1]
    assert [block.near_m for block in blocks] == pytest.approx([.76, 1.17, 1.59], abs=.03)


def test_robot_slows_down_where_the_runtime_cannot_turn_fast_enough(lap):
    lap.max_turn_rps = .30
    assert lap.within_turn_limit(.10, .60) == pytest.approx((.05, .30))
    assert lap.within_turn_limit(.10, -.20) == (.10, -.20)
    assert lap.within_turn_limit(0., -.60) == (0., -.30)


@pytest.mark.parametrize("side", [1, -1])
def test_scans_that_disagree_do_not_hold_the_robot(lap, side):
    put(lap, "roadworks", ROADWORKS)
    lap.first_block, lap.correct_by_blocks = None, False
    config, ahead = lap.roadworks, []
    for first, blocks in ((side, 1), (-side, 3)):  # the first block alone, or all of them
        ahead.append(from_local(np.array([
            (config.first_block_m + number * config.block_spacing_m - .042,
             first * (-1)**number * .188 + dy)
            for number in range(blocks) for dy in np.linspace(-.05, .05, 8)]), *ROADWORKS))
    for tick in range(130):
        in_track(lap, ahead[tick % 2])
        drive(lap, .05)
    assert lap.first_block is not None


def test_robot_stuck_at_a_block_backs_up_and_tries_again(lap):
    """It has taken the first block to be on the other side and drives into it."""
    put(lap, "roadworks", ROADWORKS)
    lap.first_block = 1
    faces = [(dx, dy) for dx in (-.042, .042) for dy in np.linspace(-.042, .042, 10)]
    in_track(lap, np.concatenate([
        centre + faces for centre in block_centres(-1, lap.roadworks)]))
    commands = drive(lap, 60., until=lambda: lap.phase == "to_parking")
    assert lap.phase == "to_parking"
    assert min(linear for linear, _ in commands) == -.06
    assert lap.first_block == -1


@pytest.mark.parametrize("correct", [True, False])
def test_place_by_the_blocks_is_kept_only_if_they_stand_where_they_should(lap, correct):
    put(lap, "roadworks", ROADWORKS)
    lap.correct_by_blocks, before = correct, lap.origin
    lap.try_again(.6)
    lap.origin = after = PlanarPose(0, 0, .05, 0., 0.)
    lap.first_block = 1
    x, y = from_local(np.array([[lap.slalom.finish_m + .01, 0.]]), *ROADWORKS)[0]
    lap.roadworks_command((x, y, ROADWORKS[2]), lap.time)
    assert lap.phase == "to_parking"
    assert lap.origin == (after if correct else before)


def test_roadworks_without_any_block_are_passed(lap):
    put(lap, "roadworks", ROADWORKS)
    lap.first_block = None
    drive(lap, 40., until=lambda: lap.phase == "to_parking")
    assert lap.phase == "to_parking"


def test_robot_comes_back_to_its_path(lap):
    x, y, yaw = lap.paths["to_parking"][30, :3]
    put(lap, "to_parking", (x + .24*math.sin(yaw), y - .24*math.cos(yaw), yaw))
    commands = drive(lap, 1.4)
    assert not any(any(command) for command in commands)
    drive(lap, 30., until=lambda: lap.phase == "parking")
    assert lap.phase == "parking"


def test_obstacle_beside_the_path_is_passed_closer_after_a_wait(lap):
    lap.links = {"to_gate": "gate"}
    x, y, yaw = lap.paths["to_gate"][5, :3]
    put(lap, "to_gate", (x, y, yaw))
    in_track(lap, [(x + .12, y + .124)])
    assert not any(any(command) for command in drive(lap, 2.8))
    assert any(any(command) for command in drive(lap, 1.))
    # An obstacle in the middle of the way still stops the robot.
    x, y, _ = lap.global_pose(lap.sensors.odometry[0])
    in_track(lap, [(x + .10, y)])
    assert not any(any(command) for command in drive(lap, 6.)[1:])


def test_flickering_obstacle_beside_the_path_is_passed_too(lap):
    x, y, yaw = lap.paths["to_gate"][5, :3]
    lap.links = {"to_gate": "gate"}
    put(lap, "to_gate", (x, y, yaw))
    commands = []
    for tick in range(120):  # the noise of the lidar puts it into the outline in half of the scans
        in_track(lap, [(x + .12, y + .124)] if tick % 2 else [])
        commands += drive(lap, .05)
    assert all(linear > 0. for linear, _ in commands[70:])


@pytest.mark.parametrize("arrived, passes", [(.60, False), (1.40, True)])
def test_obstacle_is_passed_closely_only_behind_the_barrier(lap, arrived, passes):
    put(lap, "gate", (GATE[0] - arrived, GATE[1], math.pi))
    lap.gate.stage = "to_finish"
    in_track(lap, [(GATE[0] - arrived - .12, GATE[1] - .124)])
    commands = drive(lap, 5.)
    assert any(any(command) for command in commands) is passes


def test_squeezing_ends_before_the_barrier(lap):
    put(lap, "gate", GATE)
    lap.squeezing, lap.obstacle_ticks = True, 100
    in_track(lap, [(GATE[0] - .12, GATE[1] - .124)])
    assert not any(any(command) for command in drive(lap, 1.))


def test_arc_that_the_runtime_makes_of_the_command_is_checked_too(lap):
    put(lap, "to_gate", lap.paths["to_gate"][5, :3])
    lap.sensors.odometry = [PlanarPose(NOW, NOW, 0., 0., 0.)]
    lap.sensors.scan.points = np.array([[-.280, .088]])
    assert lap.blocked(lap.sensors.odometry[0], -.12, .60)  # driven as -0.10 m/s, 0.30 rad/s
    lap.sensors.scan.points = np.array([[-.30, .20]])
    assert not lap.blocked(lap.sensors.odometry[0], -.12, .60)


def gate_frame(position):
    name = Path(__file__).resolve().parents[2] / "fixtures" / "gate_frames" / f"{position}.png"
    return cv2.imread(str(name))


@pytest.mark.parametrize("camera, lidar", [(True, False), (False, True), (True, True)])
def test_camera_and_lidar_hold_the_robot_at_the_barrier(lap, camera, lidar):
    put(lap, "gate", (GATE[0] - .49, GATE[1], math.pi))
    lap.camera = CameraModel()
    lap.gate.stage, lap.gate.stopped_ns = "waiting_gate", lap.time

    def look(position):
        lap.observation = lambda: (
            gate_frame(position), lap.global_pose(lap.sensors.odometry[0]), lap.time)

    look("closed" if camera else "open")
    in_track(lap, [(GATE[0] - 1.02, GATE[1] - y) for y in (.09, .11, .13)] if lidar else [])
    assert not any(any(command) for command in drive(lap, 5.))
    assert (lap.gate.closed_seen, lap.gate.arm_seen) == (camera, lidar)
    look("open")
    in_track(lap, [])
    assert drive(lap, 1.)[-1][0] > 0


@pytest.mark.parametrize("occupied", [0, 1])
def test_free_cell_is_chosen_by_the_scan(lap, occupied):
    config = lap.parking_config
    put(lap, "parking", PARKING)
    lap.parking.stage = "selecting"
    in_track(lap, from_local(np.array([
        (config.cells[occupied] + dx, config.marker_y_m) for dx in np.linspace(-.05, .05, 8)
    ]), *PARKING))
    drive(lap, 10., until=lambda: lap.parking.free_cell is not None)
    assert lap.parking.free_cell == 1 - occupied


def test_occupied_cell_is_left_again(lap):
    put(lap, "parking", (PARKING[0] + lap.parking_config.near_cell_x_m, PARKING[1], math.pi / 2))
    lap.parking.stage, lap.parking.free_cell = "entering", 0
    x, y = PARKING[0] + lap.parking_config.near_cell_x_m, PARKING[1] + .45
    in_track(lap, [(x + dx, y) for dx in np.linspace(-.05, .05, 5)])
    drive(lap, 90., until=lambda: lap.phase == "to_gate")
    assert lap.phase == "to_gate"


@pytest.mark.parametrize("placed_deg, aside", [(0., 0.), (5., -.02), (-5., .03), (3., .04)])
def test_robot_put_on_the_start_line_askew_follows_the_lane(lap, placed_deg, aside):
    lap.enter("start")
    lap.start.state = "accelerating"
    lap.observation = Mock(return_value=None)
    lap.camera = CameraModel()
    lap.sensors.camera = SimpleNamespace(width=640, height=480)
    # The odometry begins at zero, so a point of the track is seen turned the other way.
    turn = -math.radians(placed_deg)
    worst = 0.
    for _ in range(400):
        raw = lap.sensors.odometry[-1]
        x, y = from_local(np.array([[raw.x, raw.y]]), 0., aside, -turn)[0]
        yaw = raw.yaw - turn
        worst = max(worst, abs(y) if x > 1. else 0.)
        # The lane middle 0.35 m ahead, projected back into the picture.
        ahead, left = .35, (0. - y - .35*math.sin(yaw)) / math.cos(yaw)
        camera = lap.camera
        reach = ahead - camera.forward_m
        depth = reach*math.cos(camera.pitch_rad) + camera.height_m*math.sin(camera.pitch_rad)
        down = (camera.height_m*math.cos(camera.pitch_rad) - reach*math.sin(camera.pitch_rad)) / depth
        center = .5 - camera.focal_width_ratio * (left - camera.lateral_m) / depth
        see_lane(lap, lap.time, center, .5 + down * camera.focal_width_ratio / .75)
        lap.sensors.nearest_pose.return_value = raw
        drive(lap, .05)
        if lap.start.state == "stopped":
            break
    assert lap.start.state == "stopped"
    assert worst < .02
    # From here on the place on the track is known, whatever the robot's first heading was.
    place = lap.global_pose(lap.sensors.odometry[-1])
    assert place[1] == pytest.approx(START[1] + y, abs=.01)
    assert place[2] == pytest.approx(yaw, abs=.015)


def test_robot_does_not_back_up_into_a_gap_of_the_scan(lap):
    lap.sensors.shows_the_way = lambda linear, angular: linear > 0
    lap.phase = "roadworks"
    lap.command = Mock(return_value=(-.06, 0., "backing_up"))
    lap.tick()
    assert published(lap) == (0., 0.)
    assert lap.waiting_for == "blind_behind"
    lap.command = Mock(return_value=(.06, 0., "forwarding"))
    lap.tick()
    assert published(lap) == pytest.approx((.06, 0.))


def test_late_odometry_does_not_shorten_the_look_ahead(lap):
    put(lap, "to_bumps", (1.6, START[1], 0.))
    raw = lap.sensors.odometry[0]
    lap.sensors.scan.points = np.array([[raw.x + .34, raw.y]])
    lap.command = Mock(return_value=(.30, 0., "forwarding"))
    lap.tick()
    assert published(lap)[0] > 0
    lap.sensors.pose_now = lambda now: PlanarPose(now, now, raw.x + .087, raw.y, raw.yaw)
    lap.tick()
    assert published(lap) == (0., 0.)


def test_roadworks_end_where_the_path_that_is_driven_ends(lap):
    for tries in range(2):
        put(lap, "roadworks", ROADWORKS)
        if tries:
            lap.try_again(1.2)
        lap.first_block, end = 1, lap.slalom.finish_m
        for progress, phase in ((end - .02, "roadworks"), (end + .01, "to_parking")):
            x, y = from_local(np.array([[progress, 0.]]), *ROADWORKS)[0]
            lap.roadworks_command((x, y, ROADWORKS[2]), lap.time)
            assert lap.phase == phase


@pytest.mark.parametrize("side", [1, -1])
def test_second_try_stays_beside_a_last_block_that_stands_farther(lap, side):
    put(lap, "roadworks", ROADWORKS)
    last_block = lap.roadworks.first_block_m + 2 * lap.roadworks.block_spacing_m
    lap.try_again(1.2)
    offset = -side * lap.slalom.lateral_offset_m
    assert path_at(last_block + .16, side, lap.slalom)[0] == pytest.approx(offset, abs=.001)
    assert path_at(lap.slalom.finish_m, side, lap.slalom)[0] == pytest.approx(0., abs=.001)


def test_only_the_later_tries_on_the_sharper_path_are_at_a_crawl(lap):
    put(lap, "roadworks", ROADWORKS)
    usual, speeds = lap.roadworks.speed_mps, []
    for _ in range(5):
        lap.try_again(1.2)
        speeds.append(lap.slalom.speed_mps)
    assert speeds == [.07, usual, .04, usual, .04]
    lap.new_lap()
    lap.try_again(1.2)
    assert lap.slalom.speed_mps == .07


def test_robot_backs_away_straight_when_only_the_turn_is_in_the_way(lap):
    lap.phase, lap.squeezing, lap.obstacle_ticks = "roadworks", True, 10
    lap.retreat_from = lap.sensors.odometry[0]
    lap.command = Mock(return_value=(-.06, .60, "backing_up"))
    lap.sensors.scan.points = np.array([[-.17, -.119]] * 3)  # the corner of a block
    lap.tick()
    assert published(lap) == pytest.approx((-.06, 0.))
    lap.sensors.scan.points = np.array([[-.235, 0.]] * 3)
    lap.tick()
    assert published(lap) == (0., 0.)
    lap.retreat_from = None
    lap.command = Mock(return_value=(.06, .60, "forwarding"))
    lap.sensors.scan.points = np.array([[.05, .119]] * 3)
    lap.tick()
    assert published(lap) == (0., 0.)


def test_robot_leaves_the_parking_cell_straight_when_only_the_turn_is_in_the_way(lap):
    lap.phase, lap.parking.stage = "parking", "reversing"
    lap.command = Mock(return_value=(-.12, .40, "parking"))
    lap.sensors.scan.points = np.array([[-.17, -.119]] * 3)
    lap.tick()
    assert published(lap) == (0., 0.)
    for _ in range(OBSTACLE_PATIENCE_TICKS):
        lap.tick()
    assert published(lap) == pytest.approx((-.12, 0.))
