"""Middle of a straight piece of lane, estimated while the robot drives along it."""

import math

import numpy as np


# One lane middle seen by the camera is this accurate, and before the first one the lane is
# expected to be this close to its place: metres across and radians.
LANE_SIGMA_M = .01
PRIOR_SIGMA = .10, .05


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
