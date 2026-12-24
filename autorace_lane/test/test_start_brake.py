from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import pytest
from rclpy.time import Time
import yaml

from autorace_lane.start_brake import (
    SignalWatch, StartBrake, StartBrakeConfig, braking_entry_distance, lit_lamps,
    signal_color,
)
from autorace_lane.start_brake_node import OdomSample, StartBrakeNode
from autorace_lane.watchdog import LaneSample


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "start_brake_frames"
CONFIG = StartBrakeConfig()
REAL = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config" / "robocar_real.yaml").read_text())


@pytest.mark.parametrize("color", ["red", "yellow", "green"])
def test_detects_each_lit_disc(color):
    image = cv2.imread(str(FIXTURES / f"{color}.png"))
    assert signal_color(image) == color
    assert signal_color(cv2.flip(image, 1)) == color  # the light stands on the other side


def with_lamp(image, color, place, size=3):
    bgr = {"red": (40, 40, 255), "yellow": (30, 190, 255), "green": (90, 255, 40)}[color]
    return cv2.circle(image.copy(), place, size, bgr, -1)


RED = cv2.imread(str(FIXTURES / "red.png"))
YELLOW = cv2.imread(str(FIXTURES / "yellow.png"))
GREEN = cv2.imread(str(FIXTURES / "green.png"))
ASIDE = (480, 170)  # on the other side of the road


def test_green_spot_elsewhere_does_not_start_the_robot_on_red():
    watch = SignalWatch()
    assert watch.read(with_lamp(RED, "green", ASIDE)) == "red"
    assert watch.read(with_lamp(YELLOW, "green", ASIDE)) == "yellow"


@pytest.mark.parametrize("color", ["red", "yellow"])
def test_spot_elsewhere_does_not_hide_the_green(color):
    watch = SignalWatch()
    assert watch.read(with_lamp(RED, color, ASIDE)) == "red"
    assert watch.read(with_lamp(GREEN, color, ASIDE)) == "green"


def test_red_and_yellow_lit_together_hold_the_robot():
    lamp, = lit_lamps(RED)
    x, y = round(lamp.x), round(lamp.y)
    both = with_lamp(RED, "yellow", (x, y + 9))
    assert {lamp.color for lamp in lit_lamps(both)} == {"red", "yellow"}
    assert SignalWatch().read(both) == "red"
    changing = with_lamp(RED, "green", (x, y + 18))
    assert {lamp.color for lamp in lit_lamps(changing)} == {"red", "green"}
    watch = SignalWatch()
    assert watch.read(RED) == "red"
    assert watch.read(changing) == "red"
    assert watch.read(GREEN) == "green"


def test_distinguishes_acceleration_floor_from_braking_edge():
    start = cv2.imread(str(FIXTURES / "green.png"))
    approaching = cv2.imread(str(FIXTURES / "braking-edge.png"))
    assert braking_entry_distance(start, CONFIG) is None
    assert braking_entry_distance(approaching, CONFIG) == pytest.approx(.37, abs=.02)
    assert signal_color(approaching) != "green"


def test_green_needs_three_distinct_recent_frames_and_no_alternate_color():
    mission = StartBrake(CONFIG)
    mission.observe_signal("green", 1_000_000_000)
    mission.observe_signal("green", 1_060_000_000)
    mission.observe_signal("green", 1_060_000_000)
    assert not mission.start_if_green()

    mission.observe_signal("yellow", 1_120_000_000)
    for stamp in (1_180_000_000, 1_700_000_000, 1_760_000_000):
        mission.observe_signal("green", stamp)
    assert not mission.start_if_green()
    mission.observe_signal("green", 1_820_000_000)
    assert mission.start_if_green()


@pytest.mark.parametrize("frame_hz", [15, 20, 30, 60])
def test_green_confirmation_does_not_depend_on_camera_rate(frame_hz):
    mission = StartBrake(CONFIG)
    period_ns = 1_000_000_000 / frame_hz
    for frame in range(frame_hz):  # one second of continuous green
        elapsed_ns = round(frame * period_ns)
        mission.observe_signal("green", 1_000_000_000 + elapsed_ns)
        if mission.start_if_green():
            break
    assert mission.state == "accelerating"
    assert 110_000_000 <= elapsed_ns <= 200_000_000


def driving():
    mission = StartBrake(CONFIG)
    for stamp in (1_000_000_000, 1_100_000_000, 1_200_000_000):
        mission.observe_signal("green", stamp)
    assert mission.start_if_green()
    return mission


def test_brakes_to_latched_stop_and_requires_fresh_inputs():
    mission = driving()
    assert mission.command_speed(0, .1, True) == pytest.approx(.032)
    assert mission.command_speed(.2, .1, False) == 0
    assert mission.command_speed(.2, .1, True) == pytest.approx(.032)

    # Samples project to one road edge before the desired axle position.
    for travel, distance in ((2.10, .45), (2.15, .40), (2.20, .35)):
        mission.observe_zone(travel, distance)
    assert mission.state == "braking"
    target = 2.55 + CONFIG.stop_inside_m
    assert mission.stop_at_m == pytest.approx(target)
    for _ in range(10):
        mission.command_speed(2.4, .1, True)
    assert mission.command_speed(2.4, .1, True) == CONFIG.cruise_mps
    assert 0 < mission.command_speed(target - .02, .05, True) < CONFIG.cruise_mps
    assert mission.command_speed(target - .005, .05, True) == 0
    assert mission.state == "stopped"
    assert mission.command_speed(2.6, .1, True) == 0


@pytest.mark.parametrize("late_s", [.1, .2, .3, .4])
@pytest.mark.parametrize("cruise_mps", [.10, .20, .30])
def test_real_robot_stops_well_inside_the_zone_although_its_wheels_answer_late(
        cruise_mps, late_s):
    settings = REAL["autorace_lap"]["ros__parameters"]
    mission = StartBrake(StartBrakeConfig(
        cruise_mps=cruise_mps, stop_inside_m=settings["stop_inside_m"]))
    mission.state = "accelerating"
    edge, tick = .16 + 2.38, .05
    travel, sent = -settings["start_behind_m"], 0.
    on_the_way = deque([0.] * round(late_s / tick))
    for _ in range(1200):
        ahead = edge + .02 - travel  # as on the real track: the edge seems 2 cm farther
        mission.observe_zone(travel, ahead if .18 <= ahead <= .70 else None)
        asked = mission.command_speed(travel, tick, True)
        sent += max(-.25 * tick, min(.25 * tick, asked - sent))  # the ramp of the runtime
        on_the_way.append(sent)
        travel += on_the_way.popleft() * tick
    assert mission.state == "stopped"
    assert .10 < travel - edge < .36 - .05


@pytest.mark.parametrize("sightings", [
    (),  # the camera has not seen the zone at all
    ((2.1, .4), (2.12, .56), (2.15, .31)),  # the readings contradict each other
    ((1.0, .30), (1.05, .25), (1.10, .20)),  # something brown far before the zone
])
def test_unrecognised_zone_is_stopped_in_by_odometry(sightings):
    mission = driving()
    for travel, distance in sightings:
        mission.observe_zone(travel, distance)
    assert mission.stop_at_m is None
    for step in range(30):
        speed = mission.command_speed(2.3 + step * .004, .05, True)
    assert speed == CONFIG.cruise_mps
    assert 0 < mission.command_speed(CONFIG.nominal_stop_m - .02, .05, True) < CONFIG.cruise_mps
    assert mission.state == "braking"
    assert mission.command_speed(CONFIG.nominal_stop_m, .05, True) == 0
    assert mission.state == "stopped"  # the lap goes on from here


def test_clock_reset_disarms_running_mission():
    mission = driving()
    mission.invalidate()
    assert mission.command_speed(0, .1, True) == 0
    assert mission.state == "time_reset"


def test_obstacle_on_the_line_needs_a_new_green():
    mission = StartBrake(CONFIG)
    mission.state = "accelerating"
    mission.speed = .24
    mission.hold(0.)
    assert (mission.state, mission.speed) == ("waiting_green", 0.)
    assert not mission.start_if_green()
    mission.state = "accelerating"
    mission.hold(.50)  # already on the course: go on, but accelerate from rest
    assert mission.state == "accelerating"
    assert mission.command_speed(.50, .1, True) == pytest.approx(.032)


def test_node_stops_for_good_when_the_clock_steps_back():
    now = SimpleNamespace(ros=10**12, steady=10**9)
    node = StartBrakeNode.__new__(StartBrakeNode)
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(nanoseconds=now.ros))
    node.steady = SimpleNamespace(now=lambda: Time(nanoseconds=now.steady))
    node.mission, node.odometry = StartBrake(StartBrakeConfig()), deque(maxlen=8)
    node.mission.state, node.last_tick_ns, node.last_state = "accelerating", now.ros, None
    node.origin = OdomSample(now.ros, now.steady, 0., 0., 0.)
    node.command_pub, node.state_pub, node.get_logger = Mock(), Mock(), Mock()

    def tick():
        now.ros += 50_000_000
        now.steady += 50_000_000
        node.frame = LaneSample(now.ros, now.steady, True)
        node.lane_command = now.steady, .1, 0.
        node.odometry.append(OdomSample(now.ros, now.steady, 0., 0., 0.))
        node.tick()
        return node.command_pub.publish.call_args.args[0].linear.x

    assert tick() > 0
    now.ros -= 10**9
    assert tick() == 0
    assert tick() == 0
    assert node.mission.state == "time_reset"
