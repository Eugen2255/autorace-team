"""Check the forward laser sector in the robot's heading."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ScanSample:
    stamp_ns: int
    received_ns: int
    nearest_m: float | None


def forward_range(scan, laser_yaw_rad, half_angle_rad):
    """Measure the shortest range from the laser in the robot's forward sector."""
    if not (
        math.isfinite(scan.angle_min) and math.isfinite(scan.angle_increment)
        and math.isfinite(laser_yaw_rad)
        and scan.angle_increment != 0.0 and 0.0 <= scan.range_min <= scan.range_max
    ):
        return None

    nearest = None
    for index, distance in enumerate(scan.ranges):
        bearing = scan.angle_min + index * scan.angle_increment + laser_yaw_rad
        if abs(math.remainder(bearing, math.tau)) > half_angle_rad:
            continue
        if distance == -math.inf:
            return 0.0
        if distance == math.inf or scan.range_min <= distance <= scan.range_max:
            nearest = distance if nearest is None else min(nearest, distance)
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
