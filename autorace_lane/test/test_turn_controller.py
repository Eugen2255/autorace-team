from pathlib import Path

import cv2
import numpy as np
import pytest

from autorace_lane.detector import DetectorConfig, detect
from autorace_lane.turn_controller import (
    TurnConfig, estimate_steering, project_to_ground, recent_pair,
)


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "lane_frames"


def test_projection_follows_ros_ground_axes():
    forward, lateral = project_to_ground(
        np.array([330, 330, 420]), np.array([200, 650, 650]), 480, 848, TurnConfig()
    )
    assert forward[0] == pytest.approx(forward[1])
    assert forward[2] < forward[1]
    assert lateral[0] > 0 > lateral[1]


def test_stationary_centered_straight_needs_little_steering():
    image = cv2.imread(str(FIXTURES / "straight-03.png"))
    detected = detect(image, DetectorConfig(roi_top=0.50))
    estimate = estimate_steering(detected, *image.shape[:2], TurnConfig())
    assert estimate is not None
    assert abs(estimate.angular_rps) < 0.14
    assert estimate.observed_x_px > image.shape[1] / 2


def test_no_white_edge_produces_no_estimate():
    image = cv2.imread(str(FIXTURES / "missing-both-01.png"))
    detected = detect(image, DetectorConfig(roi_top=0.50))
    assert estimate_steering(detected, *image.shape[:2], TurnConfig()) is None


@pytest.mark.parametrize(
    "stamp, last_pair, valid",
    [(15, None, False), (15, 16, False), (15, 8, True), (15, 7, False)],
)
def test_white_edge_requires_recent_paired_evidence(stamp, last_pair, valid):
    assert recent_pair(stamp, last_pair, 7) is valid
