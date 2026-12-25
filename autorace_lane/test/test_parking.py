from pathlib import Path

import cv2
import numpy as np
import pytest

from autorace_lane.camera_model import CameraModel
from autorace_lane.parking import (
    Parking, ParkingConfig, camera_occupied, lidar_occupied, marker_colors, marker_window,
)


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "parking_frames"
REAL_TRACK = FIXTURES.parent / "real_track"
CONFIG = ParkingConfig()


@pytest.mark.parametrize("index, side", [(0, "left"), (1, "right")])
def test_camera_recognises_one_occupied_bay(index, side):
    image = cv2.imread(str(FIXTURES / f"{side}.png"))
    assert camera_occupied(image, (0., 0., .65), CONFIG) == index
    assert camera_occupied(np.zeros_like(image), (0., 0., .65), CONFIG) is None


SURVEY = (0., 0., .65)


def marker_image(bgr, cell, height_fraction=1.):
    """Draw an upright marker of the given colour where the camera expects one."""
    image = np.zeros((480, 640, 3), np.uint8)
    left, top, right, bottom, marker_px = marker_window(
        SURVEY, CONFIG.cells[cell], CONFIG, CameraModel(), 640, 480)
    centre_u, centre_v = (left + right) // 2, (top + bottom) // 2
    bottom_v = centre_v + round(marker_px / 2)
    half_width = (right - left) // 6
    image[bottom_v - round(marker_px * height_fraction):bottom_v,
          centre_u - half_width:centre_u + half_width] = bgr
    return image


@pytest.mark.parametrize("colour, bgr", [("blue", (200, 60, 20)), ("white", (240, 240, 240))])
@pytest.mark.parametrize("cell", [0, 1])
def test_camera_accepts_the_configured_marker_colour(colour, bgr, cell):
    image = marker_image(bgr, cell)
    assert camera_occupied(image, SURVEY, CONFIG, colors=(colour,)) == cell
    assert camera_occupied(image, SURVEY, CONFIG, colors=("green",)) is None


def test_flat_marking_of_the_marker_colour_is_not_a_marker():
    flat = marker_image((200, 60, 20), 0, height_fraction=.2)  # like a cell line on the floor
    assert camera_occupied(flat, SURVEY, CONFIG, colors=("blue",)) is None


@pytest.mark.parametrize("names", [[], ["red"], ["green", "orange"]])
def test_marker_colour_names_are_validated(names):
    with pytest.raises(ValueError):
        marker_colors(names)
    assert marker_colors(["blue", "white"]) == ("blue", "white")


def test_lidar_requires_exclusive_occupancy():
    marker0 = np.column_stack((np.linspace(.45, .55, 6), np.full(6, .76)))
    marker1 = marker0 + [.54, 0.]
    assert lidar_occupied(marker0, CONFIG) == 0
    assert lidar_occupied(marker1, CONFIG) == 1
    assert lidar_occupied(np.vstack((marker0, marker1)), CONFIG) is None
    assert lidar_occupied(np.empty((0, 2)), CONFIG) is None


@pytest.mark.parametrize("ahead", [-.10, 0., .10])
@pytest.mark.parametrize("left", [-.10, 0., .10])
def test_box_of_the_real_track_is_found_although_the_place_is_inexact(ahead, left):
    # A scan of 25 December in the frame of the station. The box stands in the right cell, nearer to
    # the lane than the marker of the simulator. The blocks of the roadworks are behind the cells.
    points = np.load(REAL_TRACK / "parking_scan.npy") + [ahead, left]
    assert lidar_occupied(points, CONFIG) == 1


def test_sensor_disagreement_keeps_parking_stationary():
    parking = Parking(CONFIG)
    assert parking.command((0., 0., .65), 1) == (0., 0.)
    for evidence in ((0, 0), (0, 0), (0, 1), (0, 0), (0, 0)):
        parking.observe(*evidence)
    assert parking.free_cell is None
    assert parking.command((0., 0., .65), 2) == (0., 0.)
    parking.observe(0, 0)
    assert parking.free_cell == 1


@pytest.mark.parametrize("camera, lidar, points, waits_s, free, by", [
    (0, 1, (0, 9), 2.5, 0, "lidar alone"),
    (None, 0, (9, 0), 2.5, 1, "lidar alone"),
    (1, None, (0, 0), 4., 0, "camera alone"),
    (0, None, (0, 4), 6., 0, "guess"),  # white things behind the left cell, a box in the right one
    (None, None, (4, 1), 6., 1, "guess"),
    (None, None, (0, 0), 6., 0, "guess"),
])
def test_one_failing_sensor_does_not_hold_the_robot(camera, lidar, points, waits_s, free, by):
    parking = Parking(CONFIG)
    pose, start = (0., 0., .65), 10**9
    parking.command(pose, start)
    for step in range(1, 100):
        parking.observe_camera(camera)
        parking.observe_lidar(lidar, points)
        if any(parking.command(pose, start + step * 100_000_000)):
            break
    assert step / 10 == pytest.approx(waits_s, abs=.11)
    assert (parking.free_cell, parking.chosen_by) == (free, by)


def test_turns_never_become_slower_than_the_motors_can():
    parking = Parking(CONFIG)
    assert parking.command((0., 0., CONFIG.look_yaw_rad - .025), 1) == (0., .15)
    assert parking.command((0., 0., CONFIG.look_yaw_rad + .025), 1) == (0., -.15)


def test_enters_forwards_holds_then_reverses():
    parking = Parking(CONFIG)
    parking.command((0., 0., .65), 1)
    for _ in range(3):
        parking.observe(1, 1)
    cx = CONFIG.cells[0]
    parking.command((0., 0., 0.), 2)
    parking.command((cx, 0., 0.), 3)
    parking.command((cx, 0., np.pi / 2), 4)
    assert parking.command((cx, .40, np.pi / 2), 5)[0] > 0
    held = (cx, CONFIG.parked_y_m, np.pi / 2)
    start = 1_000_000_000
    assert parking.command(held, start) == (0., 0.)
    assert parking.stage == "parked"
    # The regulations ask for 2 s without motion, and the wheels may roll on for half a second.
    assert parking.command(held, start + 2_500_000_000) == (0., 0.)
    parking.command(held, start + 2_800_000_000)
    assert parking.command(held, start + 2_900_000_000)[0] < 0
    parking.command((cx, 0., np.pi / 2), start + 3_000_000_000)
    parking.command((cx, 0., 0.), start + 4_000_000_000)
    assert parking.command((cx, 0., 0.), start + 5_000_000_000)[0] > 0


def test_only_real_stops_command_zero():
    parking = Parking(CONFIG)
    cx = CONFIG.cells[0]
    assert parking.command((0., 0., .65), 1) == (0., 0.)  # looks at both cells
    for _ in range(3):
        parking.observe(1, 1)
    for pose, stage in (
        ((0., 0., 0.), "approach_cell"),
        ((cx, 0., 0.), "turn_into_cell"),
        ((cx, 0., np.pi / 2), "entering"),
    ):
        assert any(parking.command(pose, 2))
        assert parking.stage == stage
    held = (cx, CONFIG.parked_y_m, np.pi / 2)
    assert parking.command(held, 3) == (0., 0.)
    assert parking.stage == "parked"
    parking.stage = "reversing"
    for pose, stage in (((cx, 0., np.pi / 2), "align_exit"), ((cx, 0., 0.), "returning")):
        assert any(parking.command(pose, 4))
        assert parking.stage == stage
    assert parking.command((CONFIG.finish_x_m, 0., 0.), 5) == (0., 0.)
    assert parking.stage == "finished"


def test_wheel_travel_follows_measured_imu_heading():
    from autorace_lane.section_sensors import HeadingOdometry, PlanarPose

    fused = HeadingOdometry()
    wheel_yaw = 1.40
    fused.update(PlanarPose(1_000_000_000, 1, 0., 0., wheel_yaw), np.pi / 2)
    pose = fused.update(
        PlanarPose(1_200_000_000, 2, .10 * np.cos(wheel_yaw), .10 * np.sin(wheel_yaw), wheel_yaw),
        np.pi / 2,
    )
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((0., .10, np.pi / 2))


def test_wheel_odometry_restart_is_not_counted_as_travel():
    from autorace_lane.section_sensors import HeadingOdometry, PlanarPose

    fused = HeadingOdometry()
    fused.update(PlanarPose(1_000_000_000, 0, 0., .50, np.pi / 2), np.pi / 2)
    # The odometry source restarts at its origin while the robot stands still.
    pose = fused.update(PlanarPose(1_033_000_000, 0, 0., 0., 0.), np.pi / 2)
    assert (pose.x, pose.y) == pytest.approx((0., .50))
    assert fused.jumps == 1
    # Later travel is integrated from the restarted wheel origin.
    pose = fused.update(PlanarPose(1_233_000_000, 0, .05, 0., 0.), np.pi / 2)
    assert (pose.x, pose.y) == pytest.approx((0., .55))
