"""Check the forward laser sector in the robot's heading."""

from dataclasses import dataclass
import math

import numpy as np


# A wider run of rays without a usable range (NaN or outside the sensor limits)
# could hide an obstacle, so such a scan cannot clear the robot's path.
MAX_BLIND_ARC_RAD = math.radians(10.01)  # 10 degrees and the rounding
# The lap controller judges the gaps this far to each side of the direction of travel, seen from
# the lidar. The nose sweeps nothing beyond 50 degrees, and the blocks, the parking cells and the
# arm of the barrier are looked for within it too. A gap at the side does not stop the robot. In
# a turn the tail swings out there, up to 20 cm from the lidar. Even a gap of 23 degrees, the
# widest one measured on the robot, hides 8 cm there, and the narrowest block is 8.5 cm wide.
TRAVEL_HALF_ANGLE_RAD = math.radians(60)


@dataclass(frozen=True)
class ScanSample:
    stamp_ns: int
    received_ns: int
    nearest_m: float | None


def widest_blind_arc(bearings, increment_rad, half_angle_rad=None):
    """Return the widest arc without a usable ray, given the bearings of the usable ones.

    The directions that the scan does not cover at all count too. With half_angle_rad only
    the sector around zero is judged.
    """
    if not len(bearings):
        return math.tau if half_angle_rad is None else 2 * half_angle_rad
    bearings = np.sort(np.remainder(np.add(bearings, math.pi), math.tau) - math.pi)
    edges = np.r_[bearings[-1] - math.tau, bearings, bearings[0] + math.tau]
    if half_angle_rad is not None:
        edges = np.clip(edges, -half_angle_rad, half_angle_rad)
    return max(0., float(np.diff(edges).max()) - abs(increment_rad))


def blind_ahead_and_behind(scan, laser_yaw_rad):
    """Return the widest blind arc of a scan in each of the robot's two directions of travel."""
    ranges = np.asarray(scan.ranges)
    usable = np.isposinf(ranges) | (ranges >= scan.range_min) & (ranges <= scan.range_max)
    bearings = scan.angle_min + scan.angle_increment * np.flatnonzero(usable) + laser_yaw_rad
    return tuple(
        widest_blind_arc(bearings - direction, scan.angle_increment, TRAVEL_HALF_ANGLE_RAD)
        for direction in (0., math.pi))


def forward_range(scan, laser_yaw_rad, half_angle_rad):
    """Measure the shortest range from the laser in the robot's forward sector.

    Return None when no ray in the sector is usable or a blind arc is wider than
    MAX_BLIND_ARC_RAD, because the sector cannot then be shown to be clear.
    """
    if not (
        math.isfinite(scan.angle_min) and math.isfinite(scan.angle_increment)
        and math.isfinite(laser_yaw_rad)
        and scan.angle_increment != 0.0 and 0.0 <= scan.range_min <= scan.range_max
    ):
        return None

    nearest = None
    usable = []  # bearings
    for index, distance in enumerate(scan.ranges):
        bearing = scan.angle_min + index * scan.angle_increment + laser_yaw_rad
        bearing = math.remainder(bearing, math.tau)
        ahead = abs(bearing) <= half_angle_rad
        if ahead and distance == -math.inf:
            return 0.0
        if distance == math.inf or scan.range_min <= distance <= scan.range_max:
            usable.append(bearing)
            if ahead:
                nearest = distance if nearest is None else min(nearest, distance)
    if nearest is None or widest_blind_arc(
            usable, scan.angle_increment, half_angle_rad) > MAX_BLIND_ARC_RAD:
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
