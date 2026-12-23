import math
import sys

import cv2
import numpy as np
import pytest

from autorace_lane.calibrate_camera import (
    ACROSS, ALONG, SQUARE_M, board_corners, calibrate, find_board, main, placed, report,
    to_picture, view_of,
)
from autorace_lane.camera_model import CAMERA_PARAMETERS, CameraModel


SIZE = 640, 480
AXLE_TO_SHEET_M = .24
# The first sheet lies straight before the robot, the others here: x, y and yaw before the camera.
SHEETS = ((.10, .02, .05), (.28, .02, -.1), (.22, .12, .25), (.24, -.12, -.3), (.34, -.05, .4))


def picture_of(place, view):
    """The printed sheet on a dark floor, seen by a camera with this view."""
    scale, finer = 2000, 3  # pixels of the drawing per metre and of the picture per pixel
    rows, columns = ALONG + 1, ACROSS + 1
    squares = 255 * (np.add.outer(np.arange(rows), np.arange(columns)) % 2).astype(np.uint8)
    side = round(SQUARE_M * scale)
    sheet = cv2.copyMakeBorder(np.kron(squares, np.ones((side, side), np.uint8)),
                               side, side, side, side, cv2.BORDER_CONSTANT, value=255)
    # Row 0 of the drawing is the near edge, column 0 the left one.
    ends = np.array([(-1, columns/2 + 1), (-1, -columns/2 - 1), (rows + 1, -columns/2 - 1),
                     (rows + 1, columns/2 + 1)]) * SQUARE_M
    high, wide = sheet.shape
    corners = np.array([(0, 0), (wide, 0), (wide, high), (0, high)], np.float32) - .5
    seen = finer * (to_picture(placed(ends, *place), view, SIZE) + .5) - .5
    large = cv2.warpPerspective(
        sheet, cv2.getPerspectiveTransform(corners, seen.astype(np.float32)),
        (finer * SIZE[0], finer * SIZE[1]), borderValue=60)
    small = cv2.resize(large, SIZE, interpolation=cv2.INTER_AREA).astype(float)
    noise = np.random.default_rng(1).normal(0, 2, small.shape)
    return np.clip(cv2.GaussianBlur(small, (0, 0), .7) + noise, 0, 255).astype(np.uint8)


def pictures_of(camera, roll=0., yaw=0.):
    view = view_of(camera)
    view[3] = roll
    before_camera = np.array([[AXLE_TO_SHEET_M - camera.forward_m, -camera.lateral_m]])
    (x, y), = placed(before_camera, 0., 0., -yaw)
    return [picture_of(place, view) for place in ((x, y, -yaw), *SHEETS)]


def measured(camera, **turned):
    places = [find_board(picture) for picture in pictures_of(camera, **turned)]
    return calibrate(places, SIZE, AXLE_TO_SHEET_M)


@pytest.mark.parametrize("camera", [
    CameraModel(),
    CameraModel(height_m=.112, forward_m=.05, lateral_m=.012, pitch_rad=.27, focal_width_ratio=.35),
    CameraModel(height_m=.095, forward_m=.08, lateral_m=-.02, pitch_rad=.13),
])
def test_finds_the_settings_of_the_camera(camera):
    result = measured(camera)
    assert result.camera.pitch_rad == pytest.approx(camera.pitch_rad, abs=math.radians(.2))
    assert result.camera.height_m == pytest.approx(camera.height_m, abs=.001)
    assert result.camera.forward_m == pytest.approx(camera.forward_m, abs=.002)
    assert result.camera.lateral_m == pytest.approx(camera.lateral_m, abs=.001)
    assert result.camera.focal_width_ratio == pytest.approx(camera.focal_width_ratio, rel=.01)
    assert result.floor_error_m.mean() < .001
    expected = np.add([sheet[:2] for sheet in SHEETS], (camera.forward_m, camera.lateral_m))
    assert result.places_m[1:] == pytest.approx(expected, abs=.002)
    assert "WARNING" not in report(result)


def test_warns_of_a_camera_that_the_nodes_cannot_describe():
    result = measured(CameraModel(), roll=math.radians(3), yaw=math.radians(-4))
    assert math.degrees(result.roll_rad) == pytest.approx(3, abs=.2)
    assert math.degrees(result.yaw_rad) == pytest.approx(-4, abs=.2)
    assert "rolled by 3.0 deg" in report(result)
    assert "4.0 deg to the right" in report(result)


def test_corners_are_in_the_order_of_the_board():
    place, view = (.2, -.03, .3), view_of(CameraModel())
    expected = to_picture(placed(board_corners(SQUARE_M), *place), view, SIZE)
    assert np.abs(find_board(picture_of(place, view)) - expected).max() < .6


@pytest.mark.parametrize("place", [(.07, .12, .3), (.07, -.16, -.5)])
def test_a_board_cut_by_the_edge_is_not_taken(place):
    assert find_board(picture_of(place, view_of(CameraModel()))) is None


def test_reads_saved_pictures_and_prints_the_settings(tmp_path, monkeypatch, capsys):
    for number, picture in enumerate(pictures_of(CameraModel())[:3]):
        cv2.imwrite(str(tmp_path / f"{number:02d}.png"), picture)
    cv2.imwrite(str(tmp_path / "99.png"), np.full(SIZE[::-1], 90, np.uint8))
    monkeypatch.setattr(sys, "argv", [
        "calibrate_camera", "--distance", str(AXLE_TO_SHEET_M), "--pictures", str(tmp_path)])
    main()
    printed = capsys.readouterr().out
    assert "99.png: skipped" in printed
    assert all(f"    {name}: " in printed for name in CAMERA_PARAMETERS)


def test_the_first_picture_must_show_the_board(tmp_path, monkeypatch):
    cv2.imwrite(str(tmp_path / "01.png"), np.full(SIZE[::-1], 90, np.uint8))
    monkeypatch.setattr(sys, "argv", [
        "calibrate_camera", "--distance", ".24", "--pictures", str(tmp_path)])
    with pytest.raises(ValueError, match="measured place"):
        main()
