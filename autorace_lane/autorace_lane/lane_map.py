"""Find the robot's place on the track from the middles of the lane that the camera has seen.

Wheel odometry drifts, and on the real track the roadworks blocks do not tell the place: people put
them where they like. But the lane itself bends in a known way. The middles seen over the last
metres, laid on the drawing of the lane, show how far the estimated place is off.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .lap_paths import path_from


# The middle between the tapes from behind the start line all the way round: where it begins, then
# straights and arcs with (length, signed curvature). It is within 5 mm of the middle on the track
# model. The paths of the robot are other lines: they cut some of the bends.
LANE_START = (-1.65, -1.74, 0.)
LANE = (
    (3.14, 0.), (.958, 1/.61),  # to the braking zone and round
    (2.234, 0.),  # over the bumps
    (1.034, 1/.616), (.331, 1/.345), (.665, -1/.351), (.176, 0.), (.306, 1/.37),  # the zigzag
    (1.776, 0.),  # the roadworks
    (.848, 1/.54), (.615, 0.), (.833, 1/.53),  # round to the parking
    (2.255, 0.), (1.437, -1/.4575),  # past the cells and round to the barrier
    (2.35, 0.), (1.359, 1/.4325), (.3, 0.),  # under the arm and round to the finish
)
POINT_EVERY_M = .03
# From the middle to either tape: metres along the lane from its beginning, then metres across. The
# lane is narrow in the zigzag and at the beginning of the roadworks, on the real track too.
HALF_WIDTH = (0., .324), (6.80, .324), (7.05, .249), (8.93, .249), (9.24, .324)
# The camera looks for the tapes on a line across its view. It meets each of them no farther from
# the seen middle than so many points of the drawing and so many metres.
VIEW_POINTS, VIEW_M = 20, .60

MEMORY_M = 3.5  # of the way: farther back the odometry has drifted too
SPACING_M = .02  # the camera is faster than this, and frames from one place repeat its error
# How far off the estimate may be: along the track, across it and its heading. One middle by both
# tapes is accurate to SIGMA_M; from OUTLIER_M on it counts less and less.
PRIOR_SIGMA = np.array([.10, .10, .05])
SIGMA_M, OUTLIER_M = .015, .03
ONE_TAPE_WEIGHT = .2
MIN_MIDDLES, MAX_RMS_M = 20, .03
MAX_SHIFT_M, MAX_TURN_RAD = .30, .20


@dataclass(frozen=True)
class LaneFix:
    """Move from the estimated place to the seen one; the robot turns about its own axle."""

    dx: float
    dy: float
    dyaw: float
    rms_m: float


def lane_drawing():
    """The middle of the lane: points, unit normals to the left and distances to the tapes."""
    x, y, yaw, _, way = path_from(LANE_START, LANE, POINT_EVERY_M).T
    return (np.column_stack((x, y)), np.column_stack((-np.sin(yaw), np.cos(yaw))),
            np.interp(way, *np.transpose(HALF_WIDTH)))


def crossings(tape, near, at, forward, aside):
    """Where the lines through the points at, across the view, meet a tape on the stated side.

    Return how far aside, infinite if nowhere, and the normal of the tape there. Of the tape only
    the points about those numbered near are looked at.
    """
    numbers = np.clip(near[:, None] + np.arange(-VIEW_POINTS, VIEW_POINTS + 1), 0, len(tape) - 1)
    points = tape[numbers] - at[:, None]
    ahead = (points * forward[:, None]).sum(axis=2)
    distance = (points * aside[:, None]).sum(axis=2)
    step = ahead[:, :-1] - ahead[:, 1:]
    meets = (ahead[:, :-1] * ahead[:, 1:] <= 0) & (step != 0)
    share = ahead[:, :-1] / np.where(meets, step, np.inf)
    found = distance[:, :-1] + share * np.diff(distance, axis=1)
    found = np.where(meets & (found > 0) & (found < VIEW_M), found, np.inf)
    line, first = np.arange(len(at)), found.argmin(axis=1)
    along = points[line, first + 1] - points[line, first]
    length = np.maximum(np.linalg.norm(along, axis=1), 1e-9)
    return found[line, first], np.column_stack((-along[:, 1], along[:, 0])) / length[:, None]


def slopes(normal, arm):
    """How a distance along the normal grows as the robot moves and turns; arm: from the robot."""
    return np.column_stack((normal, normal[:, 1]*arm[:, 0] - normal[:, 0]*arm[:, 1]))


class LaneMap:
    def __init__(self):
        self.middle, self.normal, half = lane_drawing()
        self.tapes = [self.middle + side * half[:, None] * self.normal for side in (1, -1)]
        self.seen = deque()  # x, y and heading of the robot by the odometry, both tapes?, way
        self.way_m, self.last = 0., None

    def drive(self, raw):
        """Follow the odometry: old middles are forgotten by the way driven, not by the time."""
        if self.last is not None:
            self.way_m += math.dist(self.last, (raw.x, raw.y))
        self.last = raw.x, raw.y
        while self.seen and self.way_m - self.seen[0][-1] > MEMORY_M:
            self.seen.popleft()

    def observe(self, ahead, left, raw, by_both_tapes):
        """Take in the middle of the lane, seen ahead and to the left of the odometry pose raw."""
        if self.seen and self.way_m - self.seen[-1][-1] < SPACING_M:
            return
        cosine, sine = math.cos(raw.yaw), math.sin(raw.yaw)
        self.seen.append((raw.x + cosine*ahead - sine*left, raw.y + sine*ahead + cosine*left,
                          raw.yaw, by_both_tapes, self.way_m))

    def error(self, at, arm, heading, by_both):
        """How far to the left of what the drawing tells the camera sees the middles.

        By both tapes it sees the point halfway between them across its view. In a bend that point
        is up to 5 cm off the middle of the lane. A middle by one tape, with the width measured
        before, is rougher than that anyway. Return the errors and their slopes.
        """
        near = np.linalg.norm(at[:, None] - self.middle[None], axis=2).argmin(axis=1)
        normal = self.normal[near]
        across = ((at - self.middle[near]) * normal).sum(axis=1)
        slope = slopes(normal, arm)
        forward = np.column_stack((np.cos(heading), np.sin(heading)))
        leftward = np.column_stack((-forward[:, 1], forward[:, 0]))
        known, halfway, turned = by_both.copy(), 0., 0.
        for tape, side in zip(self.tapes, (1, -1)):
            aside, normal = crossings(tape, near, at, forward, side * leftward)
            facing = (normal * leftward).sum(axis=1)
            known &= np.isfinite(aside) & (abs(facing) > .25)  # not almost along the tape
            aside, facing = np.where(known, aside, 0.), np.where(known, facing, 1.)
            halfway = halfway - side * aside / 2
            turned = turned + slopes(
                normal / facing[:, None], arm + (side * aside)[:, None] * leftward) / 2
        return np.where(known, halfway, across), np.where(known[:, None], turned, slope)

    def forget(self):
        self.seen.clear()

    def fix(self, raw, place):
        """How to move the robot from its estimated place on the track, or None if it is unclear.

        raw is its place in the frame of the odometry.
        """
        if len(self.seen) < MIN_MIDDLES:
            return None
        x, y, yaw, by_both, _ = np.array(self.seen).T
        by_both = by_both > 0
        turn = place[2] - raw.yaw
        cosine, sine = math.cos(turn), math.sin(turn)
        about = np.column_stack((cosine*(x - raw.x) - sine*(y - raw.y),
                                 sine*(x - raw.x) + cosine*(y - raw.y)))
        shift = np.zeros(3)
        for _ in range(12):
            cosine, sine = math.cos(shift[2]), math.sin(shift[2])
            arm = about @ np.array([[cosine, sine], [-sine, cosine]])
            across, slope = self.error(
                arm + place[:2] + shift[:2], arm, yaw + turn + shift[2], by_both)
            trust = np.where(by_both, 1., ONE_TAPE_WEIGHT) / SIGMA_M**2 / (
                1 + (across / OUTLIER_M)**2)
            step = np.linalg.solve(slope.T @ (slope * trust[:, None]) + np.diag(PRIOR_SIGMA**-2),
                                   slope.T @ (trust * across) + shift / PRIOR_SIGMA**2)
            shift -= step
            if abs(step).max() < 1e-4:
                break
        rms = math.sqrt(np.average(across**2, weights=trust))
        if (rms > MAX_RMS_M or math.hypot(*shift[:2]) > MAX_SHIFT_M
                or abs(shift[2]) > MAX_TURN_RAD):
            return None
        return LaneFix(*map(float, shift), rms)
