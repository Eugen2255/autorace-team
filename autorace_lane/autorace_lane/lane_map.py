"""Find the robot's place on the track from the middles of the lane that the camera has seen.

Wheel odometry drifts, and on the real track the roadworks blocks do not tell the place: people put
them where they like. But the lane itself bends in a known way. The middles seen over the last
metres, laid on the drawing of the lane, show how far the estimated place is off.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .lap_paths import ROADWORKS, connections, path_from


MEMORY_M = 3.5  # of the way: farther back the odometry has drifted too
SPACING_M = .02  # the camera is faster than this, and frames from one place repeat its error
# How far off the estimate may be: along the track, across it and its heading. One middle by both
# tapes is accurate to SIGMA_M; from OUTLIER_M on it counts less and less.
PRIOR_SIGMA = np.array([.10, .10, .05])
SIGMA_M, OUTLIER_M = .015, .03
ONE_TAPE_WEIGHT = .2
MIN_MIDDLES, MAX_RMS_M = 40, .03
MAX_SHIFT_M, MAX_TURN_RAD = .30, .20


@dataclass(frozen=True)
class LaneFix:
    """Move from the estimated place to the seen one; the robot turns about its own axle."""

    dx: float
    dy: float
    dyaw: float
    rms_m: float


def lane_drawing():
    """The middle of the lane from the braking zone to the parking: points and unit normals."""
    paths = connections()
    straight = path_from(ROADWORKS, ((ROADWORKS[0] - paths["to_parking"][0, 0], 0.),))
    pieces = [paths["to_bumps"], paths["bumps"], paths["to_roadworks"], straight,
              paths["to_parking"]]
    x, y, yaw = np.vstack(pieces)[::3, :3].T  # a point every 2 cm: the normals do the rest
    return np.column_stack((x, y)), np.column_stack((-np.sin(yaw), np.cos(yaw)))


class LaneMap:
    def __init__(self):
        self.middle, self.normal = lane_drawing()
        self.seen = deque()  # x, y in the frame of the odometry, weight, way driven
        self.way_m, self.last = 0., None

    def drive(self, raw):
        """Follow the odometry: old middles are forgotten by the way driven, not by the time."""
        if self.last is not None:
            self.way_m += math.dist(self.last, (raw.x, raw.y))
        self.last = raw.x, raw.y
        while self.seen and self.way_m - self.seen[0][3] > MEMORY_M:
            self.seen.popleft()

    def observe(self, ahead, left, raw, by_both_tapes):
        """Take in the middle of the lane, seen ahead and to the left of the odometry pose raw."""
        if self.seen and self.way_m - self.seen[-1][3] < SPACING_M:
            return
        cosine, sine = math.cos(raw.yaw), math.sin(raw.yaw)
        self.seen.append((raw.x + cosine*ahead - sine*left, raw.y + sine*ahead + cosine*left,
                          1. if by_both_tapes else ONE_TAPE_WEIGHT, self.way_m))

    def fix(self, raw, place):
        """How to move the robot from its estimated place on the track, or None if it is unclear.

        raw is its place in the frame of the odometry.
        """
        if len(self.seen) < MIN_MIDDLES:
            return None
        x, y, weight, _ = np.array(self.seen).T
        turn = place[2] - raw.yaw
        cosine, sine = math.cos(turn), math.sin(turn)
        about = np.column_stack((cosine*(x - raw.x) - sine*(y - raw.y),
                                 sine*(x - raw.x) + cosine*(y - raw.y)))
        shift = np.zeros(3)
        for _ in range(12):
            cosine, sine = math.cos(shift[2]), math.sin(shift[2])
            arm = about @ np.array([[cosine, sine], [-sine, cosine]])
            at = arm + place[:2] + shift[:2]
            nearest = np.linalg.norm(at[:, None] - self.middle[None], axis=2).argmin(axis=1)
            normal = self.normal[nearest]
            across = ((at - self.middle[nearest]) * normal).sum(axis=1)
            trust = weight / SIGMA_M**2 / (1 + (across / OUTLIER_M)**2)
            slope = np.column_stack((normal, normal[:, 1]*arm[:, 0] - normal[:, 0]*arm[:, 1]))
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
