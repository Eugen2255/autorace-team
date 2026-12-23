from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

from autorace_lane.check_colors import (
    LIMITS, brightness_range, judge, look, main, read_settings, summary,
)


PACKAGE = Path(__file__).resolve().parents[1]
FRAMES = PACKAGE.parent / "fixtures"
# Not robocar_real.yaml: it gets the settings of the real camera, the frames are the simulator's.
SIMULATOR = PACKAGE / "config" / "lane_detector_2026.yaml"
SETTINGS = read_settings(SIMULATOR)
PICTURES = {
    "lane": "lane_frames_2026/bump-and-arrow.png",
    "red": "start_brake_frames/red.png",
    "yellow": "start_brake_frames/yellow.png",
    "green": "start_brake_frames/green.png",
    "zone": "start_brake_frames/braking-edge.png",
    "line": "gate_frames/closed.png",
    "closed": "gate_frames/closed.png",
    "open": "gate_frames/open.png",
    "marker": "parking_frames/left.png",
}
ROAD = np.full((480, 640, 3), 60, np.uint8)


def picture(thing, brightness=1.):
    return cv2.convertScaleAbs(cv2.imread(str(FRAMES / PICTURES[thing])), alpha=brightness)


@pytest.mark.parametrize("thing", LIMITS)
def test_every_thing_is_recognised_in_the_simulator_and_not_on_an_empty_road(thing):
    assert look(thing, picture(thing), SETTINGS)[0]
    assert not look(thing, ROAD, SETTINGS)[0]


@pytest.mark.parametrize("thing", ["lane", "line"])
def test_white_paint_may_look_darker_and_brighter_than_in_the_simulator(thing):
    low, high = brightness_range(thing, picture(thing), SETTINGS)
    assert low < .72 and high > 1.35


def test_tells_how_much_brighter_a_dark_picture_should_be():
    dark = picture("lane", .5)
    good, _, text = judge("lane", [dark], SETTINGS)
    assert not good and "missing_white" in text and "white_lower" in text
    factor, _ = brightness_range("lane", dark, SETTINGS)
    assert f"divide the limits of the brightness V by {factor:.2f}" in text
    assert look("lane", cv2.convertScaleAbs(dark, alpha=factor), SETTINGS)[0]
    assert not look("lane", cv2.convertScaleAbs(dark, alpha=.93 * factor), SETTINGS)[0]


def test_names_what_is_seen_instead():
    good, _, text = judge("green", [picture("red")], SETTINGS)
    assert not good and "The nodes see: red" in text and "SIGNAL_HSV" in text
    assert "Another brightness does not help" in text


def test_one_bad_picture_is_enough_to_fail_and_is_the_one_to_keep():
    good, kept, text = judge("closed", [picture("closed"), ROAD, picture("closed")], SETTINGS)
    assert not good and kept is ROAD and "only in 2 of 3 pictures" in text


def test_warns_when_there_is_little_to_spare():
    low, _ = brightness_range("lane", picture("lane"), SETTINGS)
    good, _, text = judge("lane", [picture("lane", 1.06 * low)], SETTINGS)
    assert good and "WARNING" in text
    assert "WARNING" not in judge("lane", [picture("lane")], SETTINGS)[2]


def test_only_the_allowed_colours_of_the_marker_count(tmp_path):
    robot = tmp_path / "robot.yaml"
    for allowed, seen in (("blue", (False, "nothing")), ("blue, green", (True, "green"))):
        robot.write_text(
            f"autorace_lap:\n  ros__parameters:\n    parking_marker_colors: [{allowed}]\n")
        assert look("marker", picture("marker"), read_settings(SIMULATOR, robot)) == seen


def test_settings_of_the_robot_win_for_all_nodes(tmp_path):
    robot = tmp_path / "robot.yaml"
    robot.write_text(
        "/**:\n  ros__parameters:\n    camera_height_m: 0.12\n    camera_lateral_m: 0.01\n"
        "lane_detector:\n  ros__parameters:\n    white_lower: [0, 0, 111]\n")
    settings = read_settings(SIMULATOR, robot)
    assert settings.detector.white_lower == [0, 0, 111]
    assert settings.detector.yellow_lower == SETTINGS.detector.yellow_lower
    assert settings.detector.camera == settings.camera
    assert (settings.camera.height_m, settings.camera.lateral_m) == (.12, .01)
    assert settings.start.camera_height_m == .12
    assert settings.camera.pitch_rad == SETTINGS.camera.pitch_rad


def test_the_settings_file_of_the_robot_can_be_read():
    assert read_settings(SIMULATOR, PACKAGE / "config" / "robocar_real.yaml").marker_colors


def test_checks_saved_pictures_by_their_names(tmp_path, monkeypatch, capsys):
    for number, (thing, brightness) in enumerate((("lane", 1.), ("red", 1.), ("lane", .5)), 1):
        cv2.imwrite(str(tmp_path / f"{number:02d}-{thing}.png"), picture(thing, brightness))
    cv2.imwrite(str(tmp_path / "overview.png"), ROAD)
    monkeypatch.setattr(sys, "argv", [
        "check_colors", "--pictures", str(tmp_path), "--robot-params", str(SIMULATOR)])
    main()
    printed = capsys.readouterr().out
    assert "01-lane.png: lane: recognised, both tapes" in printed
    assert "03-lane.png: lane: NOT recognised" in printed
    assert "overview.png: skipped" in printed
    assert "\nRecognised: red\nNOT recognised: lane\nNot checked: yellow, green, zone" in printed


def test_summary_without_failures():
    assert summary(dict.fromkeys(LIMITS, True)) == "Recognised: " + ", ".join(LIMITS)
