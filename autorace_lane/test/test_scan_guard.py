import math

import pytest
from sensor_msgs.msg import LaserScan

from autorace_lane.scan_guard import ScanSample, forward_range, scan_stop_reason
from autorace_lane.watchdog import is_late_stamp


T = 10 * 10**9


def replay(arrivals):
    """Replay lane_guard's scan cache for (ROS time, sample) arrivals in order."""
    kept = None
    for now, sample in arrivals:
        latest = None if kept is None else kept.stamp_ns
        if not is_late_stamp(sample.stamp_ns, latest, now, allow_repeat=True):
            kept = sample
    return kept


def guard_reason(sample, now):
    return scan_stop_reason(sample, now, now, 500_000_000, 1_000_000_000, 0.35)


def test_scan_stamped_ahead_of_the_clock_stops_at_once():
    kept = replay([(T, ScanSample(T - 50_000_000, T, 5.0)), (T, ScanSample(T + 10**9, T, 0.20))])
    assert guard_reason(kept, T) == "invalid_scan_stamp"


def test_scan_ahead_of_the_clock_does_not_hide_later_obstacles():
    arrivals = [(T, ScanSample(T + 400_000_000, T, 5.0))]
    arrivals += [(T + k * 100_000_000, ScanSample(T + k * 100_000_000, T, 0.20)) for k in (1, 2, 3)]
    assert guard_reason(replay(arrivals), T + 450_000_000) == "obstacle"


def test_late_older_clear_scan_does_not_cancel_an_obstacle():
    kept = replay([(T, ScanSample(T, T, 0.20)), (T + 10_000_000, ScanSample(T - 50_000_000, T, 5.0))])
    assert guard_reason(kept, T + 10_000_000) == "obstacle"


def test_reversed_mount_uses_front_rays_across_both_scan_edges():
    scan = LaserScan(
        angle_min=-math.pi, angle_increment=math.pi / 2,
        range_min=0.05, range_max=12.0,
        ranges=[0.40, 0.12, 0.09, 0.11, 0.30],
    )
    assert forward_range(scan, math.pi, math.radians(25)) == pytest.approx(0.30)
    assert forward_range(scan, 0.0, math.radians(25)) == pytest.approx(0.09)


@pytest.mark.parametrize(
    "distance, expected",
    [(math.inf, math.inf), (-math.inf, 0.0), (math.nan, None), (0.02, None), (13.0, None)],
)
def test_front_range_uses_usable_measurements(distance, expected):
    scan = LaserScan(
        angle_min=0.0, angle_increment=math.pi / 2,
        range_min=0.05, range_max=12.0, ranges=[distance, 0.10],
    )
    assert forward_range(scan, 0.0, math.radians(25)) == expected


def front_scan(front_range, laser_yaw=0.0, rays=720):
    increment = 2 * math.pi / rays
    front = [
        abs(math.remainder(-math.pi + i * increment + laser_yaw, math.tau)) <= math.radians(25)
        for i in range(rays)
    ]
    scan = LaserScan(
        angle_min=-math.pi, angle_increment=increment, range_min=0.05, range_max=12.0,
        ranges=[front_range if in_front else math.inf for in_front in front],
    )
    return scan, [i for i, in_front in enumerate(front) if in_front]


def test_blind_front_sector_cannot_clear_the_path():
    scan, front = front_scan(math.nan)
    scan.ranges[front[0]] = math.inf  # one usable ray among unmeasured ones
    assert forward_range(scan, 0.0, math.radians(25)) is None


def test_isolated_invalid_rays_still_measure_the_front():
    scan, front = front_scan(0.30)
    for i in front[::4]:
        scan.ranges[i] = math.nan
    assert forward_range(scan, 0.0, math.radians(25)) == pytest.approx(0.30)


def test_sector_that_the_scan_does_not_cover_is_not_clear():
    step = math.radians(1.)
    scan = LaserScan(angle_min=15 * step, angle_increment=step, range_min=0.05, range_max=12.0,
                     ranges=[math.inf] * 331)
    assert forward_range(scan, 0.0, math.radians(25)) is None
    assert forward_range(scan, math.pi, math.radians(25)) == math.inf


def test_blind_run_across_the_scan_seam_is_measured_whole():
    # The reversed mount puts the robot's front at both ends of the ray array.
    scan, front = front_scan(0.30, laser_yaw=math.pi)
    for i in front:
        if abs(math.remainder(-math.pi + i * scan.angle_increment, math.tau)) > math.radians(172):
            scan.ranges[i] = math.nan  # 16 deg blind run split by the array seam
    assert forward_range(scan, math.pi, math.radians(25)) is None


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
