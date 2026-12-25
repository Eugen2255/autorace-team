"""The recognisers on pieces of pictures that the robot took on the real track.

The numbers in the name of a file are the row and the column where the piece was cut out.
"""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from autorace_lane.check_colors import brightness_range, read_settings
from autorace_lane.detector import detect
from autorace_lane.gate_finish import gate_position, stop_line_distance, striped_flag_position
from autorace_lane.start_brake import SignalWatch, braking_entry_distance, signal_color


CONFIG = Path(__file__).resolve().parents[1] / "config"
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "real_track"
SETTINGS = read_settings(CONFIG / "lane_detector_2026.yaml", CONFIG / "robocar_real.yaml")
HALF_LANE_M = .31  # between the tapes; at the barrier the lane is narrower


def picture(name, brightness=1.):
    """The piece at its place in a dark frame of the camera."""
    path, = FIXTURES.glob(f"{name}_[0-9]*_[0-9]*.png")
    top, left = map(int, path.stem.split("_")[-2:])
    piece = cv2.convertScaleAbs(cv2.imread(str(path)), alpha=brightness)
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[top:top + piece.shape[0], left:left + piece.shape[1]] = piece
    return frame


@pytest.mark.parametrize("brightness", [.6, 1., 1.2])
# At the barrier the robot stood 6 cm to the right of the middle by the lidar: 48 pixels.
@pytest.mark.parametrize("name, middle, half_width", [
    ("lane_start", 318, HALF_LANE_M), ("lane_gate", 320 - 48, .22)])
def test_both_tapes_are_seen_on_a_straight(name, middle, half_width, brightness):
    seen = detect(picture(name, brightness), SETTINGS.detector)
    assert seen.reason == "ok"
    assert seen.center[0] == pytest.approx(middle, abs=12)
    assert seen.half_width_m == pytest.approx(half_width, abs=.02)


@pytest.mark.parametrize("brightness", [.6, 1., 1.2])
@pytest.mark.parametrize("name, middle", [("lane_dark", 314), ("lane_glare", 320)])
def test_white_tape_is_enough_where_the_yellow_one_is_lost_in_the_glare(name, middle, brightness):
    frame = picture(name, brightness)
    assert detect(frame, SETTINGS.detector).center is None
    seen = detect(frame, SETTINGS.detector, prior_half_width=HALF_LANE_M)
    assert seen.reason == "single_white"
    assert seen.center[0] == pytest.approx(middle, abs=12)


def test_limits_of_the_simulator_do_not_fit_the_real_light():
    fixed = replace(SETTINGS.detector, white_lower=(0, 0, 160), tape_brightness_share=0.)
    frame = picture("lane_dark")
    assert detect(frame, fixed, prior_half_width=HALF_LANE_M).center is None


def test_braking_zone_and_stop_line():
    assert braking_entry_distance(picture("zone"), SETTINGS.start) == pytest.approx(.27, abs=.02)
    assert stop_line_distance(picture("line"), SETTINGS.camera) == pytest.approx(.21, abs=.01)
    # The robot stood askew here: the line has a slope in the picture.
    assert stop_line_distance(picture("line_turned"), SETTINGS.camera) == pytest.approx(
        .33, abs=.01)
    for name in ("lane_start", "lane_dark", "lane_glare", "lane_gate"):
        assert braking_entry_distance(picture(name), SETTINGS.start) is None
        assert stop_line_distance(picture(name), SETTINGS.camera) is None


def test_lowered_flag_of_the_barrier():
    assert gate_position(picture("flag")) == "closed"


@pytest.mark.parametrize("brightness", [.6, 1., 1.2])
@pytest.mark.parametrize("name, position", [
    ("flag", "closed"), ("flag_down", "closed"),
    ("flag_up", "open"),  # the upper edge of the picture cuts it
    ("flag_half_up", "open"), ("bag", None), ("red", None), ("lane_start", None)])
def test_flag_is_known_by_its_stripes(name, position, brightness):
    assert striped_flag_position(picture(name, brightness)) == position


def test_red_bag_behind_the_track_is_not_the_lowered_flag():
    # In the lap of 25 December the robot stood before the raised arm because of this bag.
    frame = picture("bag") + picture("flag_up")
    assert gate_position(frame) == "closed"
    assert striped_flag_position(frame) == "open"
    assert striped_flag_position(picture("bag") + picture("flag_down")) == "closed"


def test_traffic_light():
    # The yellow lamp looks red to the camera. Both hold the robot.
    assert [signal_color(picture(name)) for name in ("red", "yellow", "green")] == [
        "red", "red", "green"]
    watch = SignalWatch()
    assert [watch.read(picture(name)) for name in ("red", "red", "yellow", "green")] == [
        "red", "red", "red", "green"]


@pytest.mark.parametrize("thing, name", [
    ("lane", "lane_start"), ("lane", "lane_gate"), ("zone", "zone"), ("line", "line"),
    ("closed", "flag"), ("red", "red"), ("green", "green"),
])
def test_things_are_recognised_with_something_to_spare(thing, name):
    low, high = brightness_range(thing, picture(name), SETTINGS)
    assert low < .75 and high > 1.15
