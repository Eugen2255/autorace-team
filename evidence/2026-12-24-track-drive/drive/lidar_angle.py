"""How far the lidar is turned on the robot, by the recording of a drive: lidar_angle.py FOLDER

The driven axle cannot move sideways, so the robot moves exactly where it points. Two scans a second apart show
that move as the lidar sees it. The angle between the move and the lidar's own "ahead" is the turn of the lidar.
The robot must drive itself, two metres or more: people who push it move it sideways too.
FOLDER is what drive.sh has recorded, only its drive.npz is needed. Moves nothing, needs no ROS.
"""
import math
import sys
from pathlib import Path

import numpy as np

APART, PAIRS = 10, 700  # scans between the two of a pair; pairs in all, enough for any drive
NEAR_M, FAR_M = .15, 8.
SCAN_S = .1  # one turn of the lidar
LEAST_MOVE_M, LEAST_WAY_M = .05, 2.


def compose(p, q):
    """The pose q, given in the frame of p, in the frame where p is given."""
    c, s = np.cos(p[..., 2]), np.sin(p[..., 2])
    return np.stack([p[..., 0] + c * q[..., 0] - s * q[..., 1],
                     p[..., 1] + s * q[..., 0] + c * q[..., 1], p[..., 2] + q[..., 2]], -1)


def between(p, q):
    """The pose q in the frame of p."""
    dx, dy, c, s = q[..., 0] - p[..., 0], q[..., 1] - p[..., 1], np.cos(p[..., 2]), np.sin(p[..., 2])
    return np.stack([c * dx + s * dy, c * dy - s * dx, q[..., 2] - p[..., 2]], -1)


class Drive:
    def __init__(self, folder):
        data = np.load(Path(folder).expanduser() / "drive.npz", allow_pickle=True)
        self.t, self.ranges, self.angles = data["scan_t"], data["ranges_mm"] / 1000, data["angles"]
        self.mount = data["mount"]  # x, y and turn of the lidar in the settings of the drive
        poses = data["poses"][np.argsort(data["poses"][:, 0])]
        self.pose_t, self.poses = poses[:, 0], np.column_stack((poses[:, 1:3], np.unwrap(poses[:, 3])))

    def odometry(self, t):
        return np.stack([np.interp(t, self.pose_t, self.poses[:, k]) for k in range(3)], -1)

    def scan(self, k):
        """The points in base_link as it stood at the stamp: the robot moves while the lidar turns."""
        i = np.flatnonzero((self.ranges[k] > NEAR_M) & (self.ranges[k] < FAR_M))
        beam = self.angles[k, 0] + self.angles[k, 1] * i
        # The lidar turns to the right and the stamp is the end of the scan: a beam farther left is older.
        then = between(self.odometry(self.t[k]), self.odometry(self.t[k] - SCAN_S * beam / math.tau))
        bearing, r = beam + self.mount[2], self.ranges[k, i]
        points = np.column_stack((self.mount[0] + r * np.cos(bearing), self.mount[1] + r * np.sin(bearing), 0 * r))
        return compose(then, points)[:, :2]


def match(new, old, guess):
    """The pose of the scan new in the frame of the scan old and the share of its points that fit."""
    along = np.roll(old, -1, 0) - np.roll(old, 1, 0)
    length = np.hypot(*along.T)
    normals = np.column_stack((-along[:, 1], along[:, 0])) / np.maximum(length, 1e-6)[:, None]
    pose = np.array(guess, float)
    for _ in range(12):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        points = new @ np.array([[c, s], [-s, c]]) + pose[:2]
        far = ((points[:, None] - old[None]) ** 2).sum(2)
        near = far.argmin(1)
        n = normals[near]
        miss = ((points - old[near]) * n).sum(1)
        weight = ((length[near] < .25) & (far.min(1) < .1 ** 2)) / (1 + (miss / .02) ** 2)
        x, y = (points - pose[:2]).T
        moves = np.column_stack((n, n[:, 1] * x - n[:, 0] * y))
        step = np.linalg.solve((moves * weight[:, None]).T @ moves + 1e-6 * np.eye(3), (moves * weight[:, None]).T @ miss)
        pose -= step
        if abs(step).max() < 1e-5:
            break
    return pose, float((weight > .5).mean())


def moves_of(drive):
    """Rows of way ahead, way to the left and turn, one for each pair of scans that fit each other."""
    places, rows = drive.odometry(drive.t), []
    for k in range(0, len(drive.t) - APART, max(1, len(drive.t) // PAIRS)):
        guess = between(places[k], places[k + APART])
        if math.hypot(*guess[:2]) < LEAST_MOVE_M:
            continue
        pose, share = match(drive.scan(k + APART), drive.scan(k), guess)
        if share > .6 and math.hypot(*(pose - guess)[:2]) < .03:
            c, s = math.cos(pose[2] / 2), math.sin(pose[2] / 2)  # along the mean heading of the move
            rows.append((c * pose[0] + s * pose[1], c * pose[1] - s * pose[0], pose[2]))
    return np.array(rows).reshape(-1, 3)


def lidar_turn(drive):
    """The turn of the lidar to the left and its error, rad, and the number of moves used."""
    ahead, left, turn = moves_of(drive).T
    if abs(ahead).sum() < LEAST_WAY_M:
        raise SystemExit("too little to tell: the robot has to drive two metres or more by itself")
    # left = angle * ahead - offset * turn. The second part is there because base_link may stand off the axle.
    known, weight = np.column_stack((ahead, -turn)), np.ones(len(left))
    for _ in range(20):
        fit = np.linalg.lstsq(known * weight[:, None], left * weight, rcond=None)[0]
        weight = 1 / np.sqrt(1 + ((left - known @ fit) / .003) ** 2)
    quarters = [np.linalg.lstsq((known * weight[:, None])[i], (left * weight)[i], rcond=None)[0][0]
                for i in np.array_split(np.arange(len(left)), 4)]
    return drive.mount[2] - fit[0], np.std(quarters), len(left)


if __name__ == "__main__":
    recorded = Drive(sys.argv[1])
    angle, error, count = lidar_turn(recorded)
    print(f"the lidar is turned by {math.degrees(angle):.1f} +- {math.degrees(error):.1f} deg to the left, "
          f"in the settings of this drive by {math.degrees(recorded.mount[2]):.1f} ({count} moves)")
    print(f"laser_rpy:='0 0 {angle:.3f}'")
