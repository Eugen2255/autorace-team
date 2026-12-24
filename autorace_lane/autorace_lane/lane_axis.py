"""Middle of a straight piece of lane, estimated while the robot drives along it."""

from collections import deque
import math
from statistics import median

import numpy as np


# One lane middle between two tapes is this accurate, and before the first one the lane is
# expected to be this close to its place: metres across and radians.
LANE_SIGMA_M = .01
PRIOR_SIGMA = .10, .05


class StraightMeasure:
    """Estimate wheel travel from the distance to the straight across the start.

    Only the middle of the straight between the first turn and the zigzag
    counts. Both tapes must agree over a stretch, not just in one picture.
    """

    def __init__(self, start_x, straight_x):
        self.start_x, self.straight_x = start_x, straight_x
        self.samples = deque(maxlen=180)

    def observe(self, ahead, left, pose):
        x, y, yaw = pose
        along = y + math.sin(yaw)*ahead + math.cos(yaw)*left
        across = x + math.cos(yaw)*ahead - math.sin(yaw)*left
        if -.1 <= along <= .85 and abs(yaw - math.pi/2) < .25:
            self.samples.append((along, across))

    def factor(self, zone_error):
        """Multiply odometer travel by this factor, leaving lidar ranges unchanged."""
        if len(self.samples) < 6:
            return 1.
        along, across = zip(*self.samples)
        centre = median(across)
        error = centre - self.straight_x
        if (max(along) - min(along) < .18 or not .018 <= abs(error) <= .115
                or median(abs(x - centre) for x in across) > .012):
            return 1.
        # The braking patch gives an independent check ~2.15 m into the run.
        # A misplaced start, a poor camera estimate or a sideways slip can
        # otherwise look like a wheel-scale error on the straight alone.
        distance = self.straight_x - self.start_x
        if zone_error is None or abs(zone_error - error * 2.15 / distance) > .025:
            return 1.
        return distance / (centre - self.start_x)


class LaneAxis:
    """The line y = offset + slope * x in the frame of a section, as the odometry has it.

    The robot is put on the track by hand and its odometry drifts, so the lane does not lie
    exactly along the x axis of that frame. Lane middles farther than search_m from the line
    are taken for something else.
    """

    def __init__(self, search_m):
        self.search_m = search_m
        self.information = np.diag([1 / sigma**2 for sigma in PRIOR_SIGMA])
        self.sum = np.zeros(2)
        self.offset = self.slope = 0.

    def observe(self, ahead, left, pose):
        """Take in the middle of the lane, seen ahead and to the left of the stated pose."""
        x, y, yaw = pose
        cosine, sine = math.cos(yaw), math.sin(yaw)
        along, across = x + cosine*ahead - sine*left, y + sine*ahead + cosine*left
        if abs(across - self.offset - self.slope*along) > self.search_m:
            return
        row = np.array([1., along])
        self.information += np.outer(row, row) / LANE_SIGMA_M**2
        self.sum += row * across / LANE_SIGMA_M**2
        self.offset, self.slope = map(float, np.linalg.solve(self.information, self.sum))

    def points(self, points):
        """The same points in the frame of the lane, where y = 0 is its middle."""
        turn = math.atan(self.slope)
        cosine, sine = math.cos(turn), math.sin(turn)
        x, y = points[:, 0], points[:, 1] - self.offset
        return np.column_stack((cosine*x + sine*y, cosine*y - sine*x))

    def pose(self, pose):
        (x, y), = self.points(np.array([pose[:2]], dtype=float))
        return float(x), float(y), math.remainder(pose[2] - math.atan(self.slope), math.tau)
