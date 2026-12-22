from pathlib import Path

import cv2
import pytest

from autorace_lane.start_brake import StartBrake, StartBrakeConfig, braking_entry_distance, signal_color


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "start_brake_frames"
CONFIG = StartBrakeConfig()


@pytest.mark.parametrize("color", ["red", "yellow", "green"])
def test_detects_each_lit_disc(color):
    assert signal_color(cv2.imread(str(FIXTURES / f"{color}.png"))) == color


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


def test_inconsistent_zone_does_not_let_robot_travel_past_search_limit():
    mission = driving()
    for travel, distance in ((2.1, .4), (2.12, .56), (2.15, .31)):
        mission.observe_zone(travel, distance)
    assert mission.stop_at_m is None
    assert mission.command_speed(CONFIG.search_limit_m, .1, True) == 0
    assert mission.state == "braking_zone_missing"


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
