import math

import pytest
from sensor_msgs.msg import LaserScan

from autorace_lane.scan_guard import (
    ScanSample, blind_ahead_and_behind, forward_range, scan_stop_reason,
)
from gap_scan import scan_with_gap


def test_reversed_mount_uses_front_rays_across_both_scan_edges():
    scan = LaserScan(
        angle_min=-math.pi, angle_increment=math.pi / 2,
        range_min=0.05, range_max=12.0,
        ranges=[0.40, 0.12, 0.09, 0.11, 0.30],
    )
    assert forward_range(scan, math.pi, math.radians(25)) == pytest.approx(0.30)
    assert forward_range(scan, 0.0, math.radians(25)) == pytest.approx(0.09)


@pytest.mark.parametrize("distance, expected", [
    (math.inf, math.inf), (math.nan, math.inf), (13.0, math.inf),  # nothing near came back
    (-math.inf, 0.0), (0.0, 0.0), (0.02, 0.0),  # closer than the lidar can measure
    (0.30, pytest.approx(0.30)),
])
def test_front_range_tells_far_from_too_near(distance, expected):
    scan, _ = front_scan(distance, half_angle_deg=20)
    assert forward_range(scan, 0.0, math.radians(20)) == expected


def front_scan(front_range, rays=720, half_angle_deg=25):
    increment = 2 * math.pi / rays
    front = [
        abs(math.remainder(-math.pi + i * increment, math.tau)) <= math.radians(half_angle_deg)
        for i in range(rays)
    ]
    scan = LaserScan(
        angle_min=-math.pi, angle_increment=increment, range_min=0.05, range_max=12.0,
        ranges=[front_range if in_front else math.inf for in_front in front],
    )
    return scan, [i for i, in_front in enumerate(front) if in_front]


@pytest.mark.parametrize("laser_yaw", [0., math.pi])  # the seam of the ray array: behind, ahead
@pytest.mark.parametrize("width, expected", [
    (20, 2.), (49, 2.), (57, None), (100, None),
    (53, math.inf),  # wider than the sector: nothing near has answered there
])
def test_far_walls_do_not_close_the_way_but_a_covered_lidar_does(width, expected, laser_yaw):
    scan = scan_with_gap(0, width, laser_yaw)
    assert forward_range(scan, laser_yaw, math.radians(25)) == expected


def test_isolated_invalid_rays_still_measure_the_front():
    scan, front = front_scan(0.30)
    for i in front[::4]:
        scan.ranges[i] = math.nan
    assert forward_range(scan, 0.0, math.radians(25)) == pytest.approx(0.30)


def test_sector_that_the_scan_does_not_cover_is_not_clear():
    step = math.radians(1.)
    scan = LaserScan(angle_min=50 * step, angle_increment=step, range_min=0.05, range_max=12.0,
                     ranges=[math.inf] * 261)
    assert forward_range(scan, 0.0, math.radians(25)) is None
    assert forward_range(scan, math.pi, math.radians(25)) == math.inf


@pytest.mark.parametrize("towards, width, ahead, behind", [
    (0, 12, 12, 0), (180, 12, 0, 12), (90, 50, 0, 0),
    (-115, 10.7, 0, .3), (-115, 23, 0, 6.5),  # measured on the robot
    (60, 30, 15, 0), (-120, 30, 0, 15),  # only the part of a gap that lies in the way counts
])
@pytest.mark.parametrize("laser_yaw", [0., math.pi])
def test_gap_is_judged_in_the_direction_where_it_lies(towards, width, ahead, behind, laser_yaw):
    arcs = blind_ahead_and_behind(scan_with_gap(towards, width, laser_yaw), laser_yaw)
    assert [math.degrees(arc) for arc in arcs] == pytest.approx([ahead, behind], abs=.6)


def test_gaps_on_both_sides_of_the_way_are_not_added_up():
    scan, other = scan_with_gap(-55, 8), scan_with_gap(55, 8)
    scan.ranges = [min(pair) if all(map(math.isfinite, pair)) else math.nan
                   for pair in zip(scan.ranges, other.ranges)]
    ahead, _ = blind_ahead_and_behind(scan, math.pi)
    assert math.degrees(ahead) == pytest.approx(8, abs=.6)


def test_nothing_is_seen_ahead_or_behind_without_usable_rays():
    arcs = blind_ahead_and_behind(scan_with_gap(0, 361), math.pi)
    assert [math.degrees(arc) for arc in arcs] == pytest.approx([120, 120])


@pytest.mark.parametrize(
    "sample, ros_now, steady_now, expected",
    [
        (None, 1000, 1000, "waiting_for_scan"),
        (ScanSample(1001, 900, 0.4), 1000, 1000, "invalid_scan_stamp"),
        (ScanSample(499, 900, 0.4), 1000, 1000, "stale_scan"),
        (ScanSample(999, 0, math.inf), 1000, 1001, "stale_scan"),
        (ScanSample(999, 950, None), 1000, 1000, "invalid_front_scan"),
        (ScanSample(999, 950, 0.349), 1000, 1000, "obstacle"),
        (ScanSample(999, 950, 0.35), 1000, 1000, None),
        (ScanSample(999, 950, math.inf), 1000, 1000, None),
    ],
)
def test_scan_stop_policy(sample, ros_now, steady_now, expected):
    assert scan_stop_reason(sample, ros_now, steady_now, 500, 1000, 0.35) == expected
