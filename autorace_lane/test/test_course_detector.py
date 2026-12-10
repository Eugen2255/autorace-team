from pathlib import Path

import cv2
import numpy as np
import yaml

from autorace_lane.detector import DetectorConfig, detect
from autorace_lane.inspect_frames import detector_config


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
