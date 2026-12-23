from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
from cv_bridge import CvBridge
import numpy as np
import pytest
import yaml

from autorace_lane.detector import DetectorConfig, detect, lane_middle, overlay
from autorace_lane.inspect_frames import detector_config
from autorace_lane.node import LaneDetector


PACKAGE = Path(__file__).resolve().parents[1]
FIXTURES = PACKAGE.parent / "fixtures" / "lane_frames_2026"


def ros_parameters(name):
    with (PACKAGE / "config" / name).open() as stream:
        return yaml.safe_load(stream)["lane_detector"]["ros__parameters"]


CONFIG = detector_config(ros_parameters("lane_detector_2026.yaml"))


def test_frame_inspector_accepts_both_ros_profiles():
    for name in ("lane_detector.yaml", "lane_detector_2026.yaml"):
        assert isinstance(detector_config(ros_parameters(name)), DetectorConfig)


def test_single_visible_tape_is_reported_by_colour():
    white_only = np.full((480, 640, 3), 60, np.uint8)
    white_only[200:, 470:490] = 255
    assert detect(white_only, CONFIG).reason == "missing_yellow"
    yellow_only = np.full((480, 640, 3), 60, np.uint8)
    yellow_only[200:, 150:170] = (0, 210, 230)
    assert detect(yellow_only, CONFIG).reason == "missing_white"


def test_transverse_bump_and_arrow_do_not_move_center():
    bgr = cv2.imread(str(FIXTURES / "bump-and-arrow.png"))
    result = detect(bgr, CONFIG)
    assert result.reason == "ok"
    assert abs(result.center[0] / bgr.shape[1] - 0.5) < .025
    assert .27 < result.half_width_m <= .31


def test_fallback_requires_one_observed_edge_and_recent_width():
    bgr = cv2.imread(str(FIXTURES / "only-outer-tape.png"))
    unpaired = detect(bgr, CONFIG)
    assert unpaired.center is None
    # The white tape and a distant yellow fragment are visible, but form no pair.
    assert unpaired.reason == "insufficient_pairs"

    result = detect(bgr, CONFIG, prior_half_width=.30)
    assert result.reason == "single_white"
    assert 0 < result.center[0] < bgr.shape[1] / 2
    assert result.half_width_m is None
    assert detect(np.zeros_like(bgr), CONFIG, prior_half_width=.30).center is None


def road(*tapes):
    """A picture of tapes on the road: colour and ends (forward, left) in metres, from the axle."""
    focal, pitch = 640 * CONFIG.camera_focal_width_ratio, max(.04, CONFIG.camera_pitch_rad)

    def column_row(forward, left):
        ahead, high = forward - CONFIG.camera_forward_m, CONFIG.camera_height_m
        depth = ahead * np.cos(pitch) + high * np.sin(pitch)
        down = high * np.cos(pitch) - ahead * np.sin(pitch)
        return 320 - left * focal / depth, 240 + down * focal / depth

    bgr = np.full((480, 640, 3), 60, np.uint8)
    for colour, (x0, y0), (x1, y1) in tapes:
        corners = [(x0, y0 - .02), (x1, y1 - .02), (x1, y1 + .02), (x0, y0 + .02)]
        polygon = np.round([column_row(*corner) for corner in corners]).astype(int)
        cv2.fillPoly(bgr, [polygon], colour)
    return bgr


WHITE, YELLOW = (255, 255, 255), (0, 210, 230)


def test_one_tape_gives_the_middle_only_where_the_robot_looks():
    near = road((WHITE, (.20, -.30), (.70, -.30)))
    assert detect(near, CONFIG, prior_half_width=.30).reason == "single_white"
    # A tape that begins far ahead, or one that crosses the way, is not the edge of this lane.
    far = road((WHITE, (.42, -.30), (1.0, -.30)))
    assert detect(far, CONFIG, prior_half_width=.30).center is None
    crossing = road((WHITE, (.20, -.02), (.60, -.42)))
    assert detect(crossing, CONFIG, prior_half_width=.30).center is None


@pytest.mark.parametrize("camera_left", [.03, 0., -.03])
def test_middle_is_measured_from_the_axis_of_the_robot(camera_left):
    # The robot stands in the middle of the lane, its camera to the left or right of the axis.
    config = replace(CONFIG, camera_lateral_m=camera_left)
    bgr = road(*((colour, (.20, side * .30 - camera_left), (.80, side * .30 - camera_left))
                 for colour, side in ((YELLOW, 1), (WHITE, -1))))
    found = detect(bgr, config)
    assert found.center[0] / 639 - .5 == pytest.approx(1.1 * camera_left, abs=.004)
    x, y, tapes = lane_middle(found, config)
    assert (x, y, tapes) == (pytest.approx(.5, abs=.004), found.center[1] / 479, 2)
    # The cross of the debug picture lies on the found middle.
    drawn = overlay(bgr, found, config)
    column, row = round(found.center[0]), found.center[1]
    assert tuple(drawn[row, column]) == (255, 160, 40)


def test_middle_tells_how_many_tapes_show_it():
    bgr = road((WHITE, (.20, -.30), (.70, -.30)))
    assert lane_middle(detect(bgr, CONFIG, prior_half_width=.30), CONFIG)[2] == 1
    x, y, tapes = lane_middle(detect(bgr, CONFIG), CONFIG)
    assert np.isnan([x, y]).all() and tapes == 0


def test_node_publishes_the_middle_with_the_number_of_tapes():
    node = LaneDetector.__new__(LaneDetector)
    node.config, node.bridge, node.last_pair, node.pitch_samples = CONFIG, CvBridge(), None, []
    node.center_pub, no_one = Mock(), Mock(**{"get_subscription_count.return_value": 0})
    node.debug_pub = node.yellow_pub = node.white_pub = no_one
    bgr = cv2.imread(str(FIXTURES / "bump-and-arrow.png"))
    node.on_image(node.bridge.cv2_to_imgmsg(bgr, "bgr8"))
    point = node.center_pub.publish.call_args.args[0].point
    assert (point.x, point.y, point.z) == lane_middle(detect(bgr, CONFIG), CONFIG)
    assert point.z == 2


def test_tapes_of_different_lanes_are_not_a_pair():
    for half, reason in ((.30, "ok"), (.60, "insufficient_pairs")):
        # The wide pair is seen from so far that it takes as little of the picture.
        ahead = half / .30 * np.array([.25, .80])
        bgr = road(*((colour, (ahead[0], side * half), (ahead[1], side * half))
                     for colour, side in ((YELLOW, 1), (WHITE, -1))))
        assert detect(bgr, CONFIG).reason == reason
