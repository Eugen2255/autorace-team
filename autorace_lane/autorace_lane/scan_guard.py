"""Check the forward laser sector in the robot's heading."""

from dataclasses import dataclass
import math

import numpy as np


# A wider run of rays without a usable range (NaN or outside the sensor limits)
# could hide an obstacle, so such a scan cannot clear the robot's path.
MAX_BLIND_ARC_RAD = math.radians(10.0)


@dataclass(frozen=True)
class ScanSample:
    stamp_ns: int
    received_ns: int
    nearest_m: float | None


def longest_blind_arc(unusable, increment_rad):
    """Return the widest run of consecutive unusable rays, wrapping around a full scan."""
    unusable = np.asarray(unusable, dtype=bool)
    if not unusable.any():
        return 0.0
    if unusable.all():
        return len(unusable) * abs(increment_rad)
    if (len(unusable) + 1) * abs(increment_rad) >= math.tau:  # the ends of the scan meet
        unusable = np.roll(unusable, -int(np.argmin(unusable)))  # start on a usable ray
    edges = np.flatnonzero(np.diff(np.r_[0, unusable.astype(np.int8), 0]))
    return float((edges[1::2] - edges[::2]).max()) * abs(increment_rad)


def forward_range(scan, laser_yaw_rad, half_angle_rad):
    """Measure the shortest range from the laser in the robot's forward sector.

    Return None when no ray in the sector is usable or a blind run is wider than
    MAX_BLIND_ARC_RAD, because the sector cannot then be shown to be clear.
    """
    if not (
        math.isfinite(scan.angle_min) and math.isfinite(scan.angle_increment)
        and math.isfinite(laser_yaw_rad)
        and scan.angle_increment != 0.0 and 0.0 <= scan.range_min <= scan.range_max
    ):
        return None

    nearest = None
    sector = []  # bearing and whether the ray is unusable
    for index, distance in enumerate(scan.ranges):
        bearing = scan.angle_min + index * scan.angle_increment + laser_yaw_rad
        bearing = math.remainder(bearing, math.tau)
        if abs(bearing) > half_angle_rad:
            continue
        if distance == -math.inf:
            return 0.0
        usable = distance == math.inf or scan.range_min <= distance <= scan.range_max
        sector.append((bearing, not usable))
        if usable:
            nearest = distance if nearest is None else min(nearest, distance)
    if nearest is None:
        return None
    # The sector may lie across the seam of the scan: put its rays in order first.
    unusable = [blind for _, blind in sorted(sector)]
    if longest_blind_arc(unusable, scan.angle_increment) > MAX_BLIND_ARC_RAD:
        return None
    return nearest


def scan_stop_reason(sample, ros_now_ns, steady_now_ns, max_age_ns, max_silence_ns, stop_m):
    if sample is None:
        return "waiting_for_scan"
    if sample.stamp_ns <= 0 or sample.stamp_ns > ros_now_ns:
        return "invalid_scan_stamp"
    if (ros_now_ns - sample.stamp_ns > max_age_ns
            or steady_now_ns - sample.received_ns > max_silence_ns):
        return "stale_scan"
    if sample.nearest_m is None:
        return "invalid_front_scan"
    if sample.nearest_m < stop_m:
        return "obstacle"
    return None
