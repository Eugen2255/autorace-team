import math

import pytest
from sensor_msgs.msg import LaserScan

from autorace_lane.scan_guard import ScanSample, forward_range, scan_stop_reason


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
