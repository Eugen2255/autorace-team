from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from autorace_lane.detector import DetectorConfig, detect, interpolate_short_gaps


PACKAGE = Path(__file__).resolve().parents[1]
FIXTURES = PACKAGE.parent / "fixtures" / "lane_frames"
with (PACKAGE / "config" / "lane_detector.yaml").open() as stream:
    CONFIG = DetectorConfig(**yaml.safe_load(stream)["lane_detector"]["ros__parameters"])


@pytest.mark.parametrize(
    "name, expected_reason",
    [
        ("straight-01", "ok"), ("straight-02", "ok"), ("straight-03", "ok"),
        ("entry-01", "ok"), ("entry-02", "ok"), ("entry-03", "ok"),
        ("turn-01", "ok"), ("turn-02", "ok"), ("turn-03", "ok"),
        ("missing-yellow-01", "missing_yellow"),
        ("missing-yellow-02", "missing_yellow"),
        ("missing-both-01", "missing_both"),
    ],
)
def test_gazebo_fixtures(name, expected_reason):
    bgr = cv2.imread(str(FIXTURES / f"{name}.png"))
    assert bgr is not None
    result = detect(bgr, CONFIG)
    assert result.reason == expected_reason
    if expected_reason == "ok":
        x, y = result.center
        row_index = np.flatnonzero(result.rows == y).item()
        assert result.left[row_index] < x < result.right[row_index]
    else:
        assert result.center is None


def test_start_grid_keeps_outer_white_line():
    bgr = cv2.imread(str(FIXTURES / "straight-02.png"))
    result = detect(bgr, CONFIG)
    # Manually checked on the fixture: the white inner edge at this height
    # is around column 615, beyond the horizontal checkerboard runs.
    x, y = result.center
    row = np.flatnonzero(result.rows == y).item()
    assert 600 <= result.right[row] <= 640
    assert 360 <= x <= 390


def test_interpolation_fills_short_internal_gaps_only():
    rows = np.arange(10, 55, 5)
    positions = np.array([np.nan, 30, np.nan, 34, np.nan, np.nan, 40, 44, np.nan])
    result = interpolate_short_gaps(rows, positions, max_gap_px=10)
    np.testing.assert_equal(result, [np.nan, 30, 32, 34, np.nan, np.nan, 40, 44, np.nan])
    assert np.isnan(positions[2])


def test_detector_uses_interpolation_at_lookahead():
    bgr = np.full((200, 300, 3), 110, dtype=np.uint8)
    bgr[:, 60:71] = (0, 255, 255)
    bgr[:, 230:241] = (255, 255, 255)
    bgr[151:158, 60:71] = 110
    result = detect(bgr, CONFIG)
    x, y = result.center
    index = np.flatnonzero(result.rows == y).item()
    assert np.isnan(result.left_observed[index])
    assert result.left[index] == 70
    assert (x, y) == (150.0, 155)


def test_detector_uses_visible_rows_when_a_boundary_leaves_frame():
    bgr = np.full((200, 300, 3), 110, dtype=np.uint8)
    bgr[171:, :71] = (0, 255, 255)
    bgr[:, 230:241] = (255, 255, 255)
    result = detect(bgr, CONFIG)
    assert result.center == (150.0, 171)
    assert np.isnan(result.left[result.rows < 171]).all()
