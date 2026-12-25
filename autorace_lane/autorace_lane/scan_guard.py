"""Check the forward laser sector in the robot's heading."""

from dataclasses import dataclass
import math

import numpy as np


# Where no echo comes back, the lidar of the robot gives no range (NaN). Far walls, windows and open
# doors do that, and it is no danger by itself: near things do answer. Measured on the robot on
# 24 December 2026: no near thing had a hole wider than 6 degrees, not even a hand 4 cm from the
# lidar. The gaps towards the far walls of the hall were up to 51 degrees wide in the lap of
# 25 December, and a third of all rays was missing. A wider gap in the direction of travel tells
# that the lidar is covered or broken there. The limit must stay below TRAVEL_HALF_ANGLE_RAD: a
# lidar covered on one side leaves a gap just as wide as that.
MAX_BLIND_ARC_RAD = math.radians(55)
MIN_USABLE_SHARE = .25
# The gaps are judged this far to each side of the direction of travel, seen from the lidar. The
# nose sweeps nothing beyond 50 degrees, and the blocks, the parking cells and the arm of the
# barrier are looked for within it too. A gap at the side does not stop the robot.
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

    It is infinite if no ray of the sector met anything and zero if something is closer than the
    lidar can measure. Return None for a scan that is faulty or blind in the direction of travel.
    """
    if not (
        math.isfinite(scan.angle_min) and math.isfinite(scan.angle_increment)
        and math.isfinite(laser_yaw_rad)
        and scan.angle_increment != 0.0 and 0.0 <= scan.range_min <= scan.range_max
    ):
        return None

    nearest = math.inf
    usable = []  # bearings
    for index, distance in enumerate(scan.ranges):
        bearing = scan.angle_min + index * scan.angle_increment + laser_yaw_rad
        bearing = math.remainder(bearing, math.tau)
        ahead = abs(bearing) <= half_angle_rad
        if ahead and distance < scan.range_min:
            return 0.0
        if distance == math.inf or scan.range_min <= distance <= scan.range_max:
            usable.append(bearing)
            if ahead:
                nearest = min(nearest, distance)
    judged_rad = max(half_angle_rad, TRAVEL_HALF_ANGLE_RAD)
    if widest_blind_arc(usable, scan.angle_increment, judged_rad) > MAX_BLIND_ARC_RAD:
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
