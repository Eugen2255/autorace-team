from pathlib import Path

import cv2
import numpy as np
import yaml

from autorace_lane.detector import DetectorConfig, detect


PACKAGE = Path(__file__).resolve().parents[1]
FIXTURES = PACKAGE.parent / "fixtures" / "lane_frames_2026"
with (PACKAGE / "config" / "lane_detector_2026.yaml").open() as stream:
    settings = yaml.safe_load(stream)["lane_detector"]["ros__parameters"]
    settings.pop("imu_topic")
    CONFIG = DetectorConfig(**settings)


def test_transverse_bump_and_arrow_do_not_move_center():
    bgr = cv2.imread(str(FIXTURES / "bump-and-arrow.png"))
    result = detect(bgr, CONFIG)
    assert result.reason == "ok"
    assert abs(result.center[0] / bgr.shape[1] - 0.5) < .025
    assert .27 < result.half_width_m <= .31


def test_fallback_requires_one_observed_edge_and_recent_width():
    bgr = cv2.imread(str(FIXTURES / "only-outer-tape.png"))
    assert detect(bgr, CONFIG).center is None

    result = detect(bgr, CONFIG, prior_half_width=.30)
    assert result.reason == "single_white"
    assert 0 < result.center[0] < bgr.shape[1] / 2
    assert result.half_width_m is None
    assert detect(np.zeros_like(bgr), CONFIG, prior_half_width=.30).center is None
