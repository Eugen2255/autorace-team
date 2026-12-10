from pathlib import Path

import cv2
import numpy as np
import pytest

from autorace_lane.parking import Parking, ParkingConfig, camera_occupied, lidar_occupied


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "parking_frames"
CONFIG = ParkingConfig()


@pytest.mark.parametrize("index, side", [(0, "left"), (1, "right")])
def test_camera_recognises_one_occupied_bay(index, side):
    image = cv2.imread(str(FIXTURES / f"{side}.png"))
    assert camera_occupied(image, (0., 0., .65), CONFIG) == index
    assert camera_occupied(np.zeros_like(image), (0., 0., .65), CONFIG) is None


def test_lidar_requires_exclusive_occupancy():
    marker0 = np.column_stack((np.linspace(.45, .55, 6), np.full(6, .76)))
    marker1 = marker0 + [.54, 0.]
    assert lidar_occupied(marker0, CONFIG) == 0
    assert lidar_occupied(marker1, CONFIG) == 1
    assert lidar_occupied(np.vstack((marker0, marker1)), CONFIG) is None
    assert lidar_occupied(np.empty((0, 2)), CONFIG) is None


def test_sensor_disagreement_keeps_parking_stationary():
    parking = Parking(CONFIG)
    assert parking.command((0., 0., .65), 1) == (0., 0.)
    for evidence in ((0, 0), (0, 0), (0, 1), (0, 0), (0, 0)):
        parking.observe(*evidence)
    assert parking.free_cell is None
    assert parking.command((0., 0., .65), 2) == (0., 0.)
    parking.observe(0, 0)
    assert parking.free_cell == 1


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
    assert parking.command(held, start + 2_000_000_000) == (0., 0.)
    parking.command(held, start + 2_300_000_000)
    assert parking.command(held, start + 2_400_000_000)[0] < 0
    parking.command((cx, 0., np.pi / 2), start + 3_000_000_000)
    parking.command((cx, 0., 0.), start + 4_000_000_000)
    assert parking.command((cx, 0., 0.), start + 5_000_000_000)[0] > 0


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
