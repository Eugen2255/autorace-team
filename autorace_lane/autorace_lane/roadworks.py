"""Calibrated slalom and lidar clearance checks for the AutoRace 2026 roadworks."""

from dataclasses import dataclass, replace
import math

import numpy as np

from .scan_guard import MIN_USABLE_SHARE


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

    def shifts(self, obstacle_side):
        """Sideways moves of the path: (metres to the left, progress at the start and at the end)."""
        first_switch = self.first_block_m + self.shift_after_block_m
        next_switch = first_switch + self.block_spacing_m
        side = -obstacle_side * self.lateral_offset_m
        return (
            (side, 0.0, self.first_shift_end_m),
            (-2 * side, first_switch, first_switch + self.shift_length_m),
            (2 * side, next_switch, next_switch + self.shift_length_m),
            (-side, self.exit_shift_start_m, self.finish_m),
        )


@dataclass(frozen=True)
class SeenBlock:
    """A block in the frame of the section: its near face, its edge at the way past it, its side."""

    near_m: float
    inner_m: float  # from the middle of the lane towards the side of the block
    side: int  # 1 on the left


BLOCK_DEPTH_M = .125  # the lidar sees the near face only; the blocks of the real track are 11-13 cm
TAPE_M = .32  # from the middle of the lane to its tapes, on the real track too
# The path leaves the middle of the lane by this share of the way to the middle of the gap between
# a block and the tape. It moves aside from LATE_M before the far side of a block to EARLY_M past
# the near face of the next one: there the robot is nearly on the other side already. Chosen in a
# model of the robot with the limits and the delay of the real one, for nine layouts of the blocks
# and a place on the track that is 1.5 cm and 1.5 degrees off.
MIDDLE_SHARE, FARTHEST_SHARE = .90, 1.05
EARLY_M, LATE_M = .14, .10
REAR_M = .22  # behind the axle: so far past the last block the robot is clear of it


@dataclass(frozen=True)
class SeenSlalom:
    """The way past the blocks where they really stand."""

    blocks: tuple
    speed_mps: float
    max_angular_rps: float
    share: float = MIDDLE_SHARE

    @property
    def finish_m(self):
        return self.blocks[-1].near_m + BLOCK_DEPTH_M + REAR_M

    def shifts(self, _=None):
        aside = [-block.side * self.share * (TAPE_M - block.inner_m) / 2 for block in self.blocks]
        moves, last, begin = [], 0., 0.
        for block, target in zip(self.blocks, aside):
            moves.append((target - last, min(begin, block.near_m - .20), block.near_m + EARLY_M))
            last, begin = target, block.near_m + BLOCK_DEPTH_M - LATE_M
        return tuple(moves)  # the next section steers back to the middle of the lane

    def farther(self):
        """The same way with more clearance to the blocks and less to the tapes."""
        return replace(self, share=min(FARTHEST_SHARE, self.share + .15))

    def seen_again(self, blocks, progress):
        """The same way with the blocks that are still ahead as the new scan shows them."""
        def update(block):
            for new in blocks:
                if (new.side == block.side and abs(new.near_m - block.near_m) < SAME_BLOCK_M
                        and block.near_m > progress + AHEAD_M):
                    return SeenBlock(block.near_m + NEW_SCAN_GAIN * (new.near_m - block.near_m),
                                     block.inner_m + NEW_SCAN_GAIN * (new.inner_m - block.inner_m),
                                     block.side)
            return block
        return replace(self, blocks=tuple(map(update, self.blocks)))

    def seen_from(self, supposed, found):
        """The same way when the robot is found to stand elsewhere than it was supposed to.

        The lidar has measured the blocks from the robot, so they move together with it.
        """
        turn = found[2] - supposed[2]
        cosine, sine = math.cos(turn), math.sin(turn)

        def move(block):
            ahead, left = block.near_m - supposed[0], block.side*block.inner_m - supposed[1]
            return SeenBlock(found[0] + cosine*ahead - sine*left,
                             block.side * (found[1] + sine*ahead + cosine*left), block.side)
        return replace(self, blocks=tuple(map(move, self.blocks)))


SAME_BLOCK_M, NEW_SCAN_GAIN = .15, .2
AHEAD_M = .20  # nearer than this the lidar begins to see the block from the side


def all_blocks(blocks):
    """Three blocks by those that are seen: a hidden one stands where it does on most tracks."""
    blocks = list(blocks)
    while len(blocks) < 3:
        last = blocks[-1]
        blocks.append(SeenBlock(last.near_m + .45, .10, -last.side))
    return tuple(blocks)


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
    lateral = slope = second = 0.0
    for gain, start, finish in config.shifts(obstacle_side):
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

    Return None for a faulty scan: a wrong geometry, something closer than the lidar can
    measure, or too few usable rays overall. Gaps between the rays are judged apart.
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
    if (not len(ranges) or (ranges < scan.range_min).any()
            or usable.mean() < MIN_USABLE_SHARE):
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


def seen_blocks(points):
    """The blocks in the scan, in their order along the section.

    They are put on the track by hand, up to 35 cm from where the simulator has them, but always
    in the lane and by turns on its two sides. The lidar sees the near face of a block, and beside
    it another face too.
    """
    progress, lateral = points.T
    left = points[(progress > .10) & (progress < 2.3) & (abs(lateral) < .34)]
    left = left[np.argsort(left[:, 0])]
    found = []
    while len(left):
        group = np.zeros(len(left), dtype=bool)
        group[0], size = True, 0
        while group.sum() > size:
            size = group.sum()
            gaps = np.linalg.norm(left[:, None] - left[group][None], axis=2)
            group = (gaps < .07).any(axis=1)
        block, left = left[group], left[~group]
        side = 1 if np.median(block[:, 1]) > 0 else -1
        inner = float(np.percentile(side * block[:, 1], 5))
        if len(block) >= 4 and np.ptp(block[:, 1]) >= .05 and inner > -.05:
            found.append(SeenBlock(float(np.percentile(block[:, 0], 20)), inner, side))
    blocks = []
    for block in found:
        if not blocks or block.side != blocks[-1].side and block.near_m - blocks[-1].near_m > .25:
            blocks.append(block)
    return tuple(blocks[:3])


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
# Beside the blocks the robot follows a path made for them, and a stop there only makes it miss the
# path. So it stops early for what is ahead, but not for a block beside it.
SLALOM_OUTLINE_M = (-.222, .095, .117)
# The noise of one point is as large as the clearance of the tight outline, so it takes three
# to be sure. A single point stands in the way only a centimetre inside the robot's own body.
TIGHT_HITS = 3
CORE_OUTLINE_M = (-.203, .056, .100)
# The robot itself. Where the drawing and the measured robot differ, the longer overhang counts.
BODY_OUTLINE_M = (-.213, .076, .1105)
PRESS_M = .001


def in_the_way(points, linear, angular):
    """Whether the robot cannot pass even with the bare minimum of clearance.

    A robot that backs away may leave what stands closer than that to it already, but its side
    must not press on it: with a turn the tail and the nose swing.
    """
    entering = points
    if linear < 0:
        close = is_inside(points, TIGHT_OUTLINE_M)
        entering = points[~close]
        if presses_on(points[close], linear, angular):
            return True
    return (obstacle_in_sweep(entering, linear, angular, TIGHT_OUTLINE_M, TIGHT_HITS)
            or obstacle_in_sweep(points, linear, angular, CORE_OUTLINE_M))


def obstacle_on_the_slalom(points, linear, angular):
    """Whether something stands ahead of a robot that drives between the blocks.

    A thin thing gives the lidar only one or two points. It counts where the body itself will be.
    """
    return (obstacle_in_sweep(points, linear, angular, SLALOM_OUTLINE_M, TIGHT_HITS)
            or obstacle_in_sweep(points, linear, angular, CORE_OUTLINE_M))


def presses_on(points, linear, angular):
    """Whether the body would come over these points, or farther over those that touch it."""
    now = clearance(points, BODY_OUTLINE_M)
    return any(np.count_nonzero((after < 0) & (after < now - PRESS_M)) >= TIGHT_HITS
               for after in (clearance(moved, BODY_OUTLINE_M)
                             for moved in points_in_sweep(points, linear, angular)))


def clearance(points, outline):
    """Distance from the outline to each point beside it or behind it, negative inside."""
    rear, front, half_width = outline
    x, y = points.T
    return np.maximum(np.maximum(rear - x, x - front), abs(y) - half_width)


def is_inside(points, outline):
    return clearance(points, outline) <= 0


def points_in_sweep(points, linear, angular):
    """The points as the robot will see them along the next 0.65 s of the requested arc."""
    for dt in (0.0, .16, .32, .48, .65):
        yaw = angular * dt
        if abs(angular) < 1e-6:
            x, y = linear * dt, 0.0
        else:
            radius = linear / angular
            x, y = radius * math.sin(yaw), radius * (1 - math.cos(yaw))
        yield to_local(points, x, y, yaw)


def obstacle_in_sweep(points, linear, angular, outline=PADDED_OUTLINE_M, hits=1):
    """Test the footprint along the next 0.65 s of the requested arc."""
    return any(np.count_nonzero(is_inside(moved, outline)) >= hits
               for moved in points_in_sweep(points, linear, angular))
