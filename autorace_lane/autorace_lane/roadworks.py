"""Calibrated slalom and lidar clearance checks for the AutoRace 2026 roadworks."""

from dataclasses import dataclass
import math

import numpy as np

from .scan_guard import MAX_BLIND_ARC_RAD, widest_blind_arc


@dataclass(frozen=True)
class RoadworksConfig:
    speed_mps: float = .075
    max_angular_rps: float = .80
    lateral_offset_m: float = .085
    first_block_m: float = .420
    block_spacing_m: float = .490
    first_shift_end_m: float = .385
    shift_after_block_m: float = .084
    shift_length_m: float = .368
    exit_shift_start_m: float = 1.504
    finish_m: float = 1.840

    def __post_init__(self):
        if not all(math.isfinite(value) and value > 0 for value in vars(self).values()):
            raise ValueError("Roadworks parameters must be positive and finite")
        last_shift_end = (
            self.first_block_m + self.block_spacing_m + self.shift_after_block_m
            + self.shift_length_m
        )
        if not (self.first_shift_end_m < self.first_block_m
                and self.shift_after_block_m + self.shift_length_m < self.block_spacing_m
                and last_shift_end < self.exit_shift_start_m < self.finish_m):
            raise ValueError("Roadworks shifts must be ordered along the section")


def quintic_shift(progress, start, end):
    """Return normalized shift, first derivative and second derivative."""
    if progress <= start:
        return (0.0, 0.0, 0.0)
    if progress >= end:
        return (1.0, 0.0, 0.0)
    length = end - start
    u = (progress - start) / length
    return (
        u**3 * (10 - 15 * u + 6 * u*u),
        30 * u*u * (1 - u)**2 / length,
        60 * u * (1 - u) * (1 - 2*u) / length**2,
    )


def path_at(progress, obstacle_side, config):
    """Return lateral offset, tangent and curvature in the section frame."""
    first_switch = config.first_block_m + config.shift_after_block_m
    next_switch = first_switch + config.block_spacing_m
    end = config.shift_length_m
    shifts = (
        (1, 0.0, config.first_shift_end_m),
        (-2, first_switch, first_switch + end),
        (2, next_switch, next_switch + end),
        (-1, config.exit_shift_start_m, config.finish_m),
    )
    lateral = slope = second = 0.0
    for weight, start, finish in shifts:
        gain = -obstacle_side * config.lateral_offset_m * weight
        value, derivative, acceleration = quintic_shift(progress, start, finish)
        lateral += gain * value
        slope += gain * derivative
        second += gain * acceleration
    return lateral, math.atan(slope), second / (1 + slope*slope)**1.5


def steering(progress, lateral, yaw, obstacle_side, config, speed=None):
    """Turn rate that keeps the robot on the path, forwards or backwards (a negative speed)."""
    speed = config.speed_mps if speed is None else speed
    target, heading, curvature = path_at(progress, obstacle_side, config)
    heading_error = math.remainder(heading - yaw, math.tau)
    angular = (speed * curvature + 2.4 * heading_error
               + math.copysign(5.0, speed) * (target - lateral))
    return float(np.clip(angular, -config.max_angular_rps, config.max_angular_rps))


def to_local(points, x, y, yaw):
    """Express XY points in a frame with the stated pose."""
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return (points - (x, y)) @ np.array([[cosine, -sine], [sine, cosine]])


def laser_points(scan, x, y, yaw):
    """Transform valid laser returns into base coordinates.

    Return None when the scan cannot clear the surroundings: too few usable rays
    overall, or a blind sector wider than MAX_BLIND_ARC_RAD in any direction.
    """
    if not (
        math.isfinite(scan.angle_min) and math.isfinite(scan.angle_increment)
        and scan.angle_increment != 0 and 0 < scan.range_min < scan.range_max
    ):
        return None
    ranges = np.asarray(scan.ranges)
    hits = (ranges >= scan.range_min) & (ranges <= scan.range_max)
    usable = hits | np.isposinf(ranges)
    angles = scan.angle_min + scan.angle_increment * np.arange(len(ranges)) + yaw
    if (not len(ranges) or np.isneginf(ranges).any() or usable.mean() < .75
            or widest_blind_arc(angles[usable], scan.angle_increment) > MAX_BLIND_ARC_RAD):
        return None
    return np.column_stack((x + ranges[hits] * np.cos(angles[hits]),
                            y + ranges[hits] * np.sin(angles[hits])))


def first_block_side(points, config):
    """Read the obstacle side from lidar returns at the first block position."""
    progress, lateral = points.T
    near_first = abs(progress - config.first_block_m) <= .10
    if np.count_nonzero(near_first & (abs(lateral) < .055)) >= 3:
        return None
    window = near_first & (abs(lateral) >= .07) & (abs(lateral) <= .32)
    left = np.count_nonzero(window & (lateral > 0))
    right = np.count_nonzero(window & (lateral < 0))
    if left >= 6 and right <= left / 4:
        return 1
    if right >= 6 and left <= right / 4:
        return -1
    return None


def likely_block_side(points, config):
    """The better of the two layouts by all three blocks, or None if neither stands out.

    For a robot that cannot read the first block alone: the blocks alternate, so each of
    them votes, and they may stand up to 17 cm away from their places. The lidar sees the
    near face of a block, 4 cm before its centre.
    """
    progress, lateral = points.T
    score = 0
    for number in range(3):
        offset = progress - config.first_block_m - number * config.block_spacing_m
        near = ((offset >= -.22) & (offset <= .17)
                & (abs(lateral) >= .05) & (abs(lateral) <= .36))
        balance = np.count_nonzero(near & (lateral > 0)) - np.count_nonzero(near & (lateral < 0))
        score += balance * (-1)**number
    return None if abs(score) < 4 else int(np.sign(score))


# The robot measured from the wheel axle: rear, front and half of the width. The rear overhang
# is longer than the nose. The tight outline leaves only millimetres to a 279 x 221 mm robot.
PADDED_OUTLINE_M = (-.235, .095, .130)
TIGHT_OUTLINE_M = (-.222, .082, .117)
# The noise of one point is as large as the clearance of the tight outline, so it takes three
# to be sure. A single point stands in the way only a centimetre inside the robot's own body.
TIGHT_HITS = 3
CORE_OUTLINE_M = (-.203, .056, .100)


def in_the_way(points, linear, angular):
    """Whether the robot cannot pass even with the bare minimum of clearance.

    A robot that backs away may leave what stands closer than that to it already.
    """
    entering = points
    if linear < 0:
        entering = points[~is_inside(points, TIGHT_OUTLINE_M)]
    return (obstacle_in_sweep(entering, linear, angular, TIGHT_OUTLINE_M, TIGHT_HITS)
            or obstacle_in_sweep(points, linear, angular, CORE_OUTLINE_M))


def is_inside(points, outline):
    rear, front, half_width = outline
    x, y = points.T
    return (x >= rear) & (x <= front) & (abs(y) <= half_width)


def obstacle_in_sweep(points, linear, angular, outline=PADDED_OUTLINE_M, hits=1):
    """Test the footprint along the next 0.65 s of the requested arc."""
    for dt in (0.0, .16, .32, .48, .65):
        yaw = angular * dt
        if abs(angular) < 1e-6:
            x, y = linear * dt, 0.0
        else:
            radius = linear / angular
            x, y = radius * math.sin(yaw), radius * (1 - math.cos(yaw))
        if np.count_nonzero(is_inside(to_local(points, x, y, yaw), outline)) >= hits:
            return True
    return False
