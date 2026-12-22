"""Calibrated connections between the AutoRace 2026 station controllers."""

import math

import numpy as np


START = (-1.42, -1.74, 0.)
ROADWORKS = (.23, 1.72, math.pi)
PARKING = (-1.72, .035, 0.)
GATE = (0., -.88, math.pi)  # the middle of the lane to the gate


def path_from(start, pieces, spacing=.008):
    """Sample straight or circular pieces with (length, signed curvature)."""
    x, y, yaw = start
    travelled = 0.
    path = [(x, y, yaw, 0., 0.)]
    for length, curvature in pieces:
        distance = np.linspace(0., length, math.ceil(length / spacing) + 1)[1:]
        heading = yaw + distance * curvature
        if curvature:
            xs = x + (np.sin(heading) - math.sin(yaw)) / curvature
            ys = y + (math.cos(yaw) - np.cos(heading)) / curvature
        else:
            xs = x + distance * math.cos(yaw)
            ys = y + distance * math.sin(yaw)
        path.extend(zip(xs, ys, heading, np.full_like(xs, curvature), travelled + distance))
        x, y, yaw = path[-1][:3]
        travelled += length
    return np.asarray(path)


# The middle of the lane over the bumps and through the zigzag, measured on the track model:
# within 8 mm of it everywhere.
ZIGZAG = (
    (1.935, 0.), (1.033, 1/.626), (.336, 1/.333), (.658, -1/.347), (.256, 1/3.), (.120, 1/.25),
)


def roadworks_entry():
    """Join the lane-followed zigzag to the calibrated roadworks start."""
    from_xy, to_xy = np.array([.43, 1.60]), np.array(ROADWORKS[:2])
    start_derivative = .23 * np.array([math.cos(2.75), math.sin(2.75)])
    end_derivative = np.array([-.19, 0.])
    u = np.linspace(0., 1., 40)[:, None]
    a = 2 * from_xy - 2 * to_xy + start_derivative + end_derivative
    b = -3 * from_xy + 3 * to_xy - 2 * start_derivative - end_derivative
    xy = ((a * u + b) * u + start_derivative) * u + from_xy
    tangent = (3 * a * u + 2 * b) * u + start_derivative
    second = 6 * a * u + 2 * b
    curvature = (tangent[:, 0] * second[:, 1] - tangent[:, 1] * second[:, 0])
    curvature /= np.linalg.norm(tangent, axis=1)**3
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return np.column_stack((xy, np.arctan2(tangent[:, 1], tangent[:, 0]), curvature, distance))


def parking_to_gate():
    cx, rx, skew = .62, .52, -.06
    ry = (PARKING[1] - GATE[1]) / 2
    upper = path_from((-.26, .035, 0.), ((cx+.26, 0.),))
    angle = np.linspace(0., math.pi, 192)
    xy = np.column_stack((
        cx + rx*np.sin(angle) + skew*(1-np.cos(angle))/2,
        PARKING[1] - ry*(1-np.cos(angle)),
    ))
    dx = rx*np.cos(angle) + skew*np.sin(angle)/2
    dy = -ry*np.sin(angle)
    ddx = -rx*np.sin(angle) + skew*np.cos(angle)/2
    ddy = -ry*np.cos(angle)
    curvature = (dx*ddy - dy*ddx) / (dx*dx + dy*dy)**1.5
    progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    turn = np.column_stack((xy, np.arctan2(dy, dx), curvature, progress+upper[-1, 4]))
    lower = path_from((cx+skew, GATE[1], -math.pi), ((cx+skew, 0.),))[1:]
    lower[:, 4] += turn[-1, 4]
    return np.vstack((upper, turn[1:], lower))


def connections():
    return {
        "to_bumps": path_from(
            (1.31, -1.74, 0.), ((.16, 0.), (.63 * math.pi / 2, 1/.63), (.272, 0.))
        ),
        # Followed only when the camera has lost the lane.
        "bumps": path_from((2.10, -.838, math.pi / 2), ZIGZAG),
        "to_roadworks": roadworks_entry(),
        "to_parking": path_from(
            (-1.58, 1.72, math.pi),
            ((.20, 0.), (.34 * math.pi / 2, 1/.34), (.945, 0.), (.40 * math.pi / 2, 1/.40))
        ),
        "to_gate": parking_to_gate(),
    }


REACH_M = .16  # farther from the path the robot stops: something is wrong
WIDE_REACH_M = .35  # the limit after such a stop, and as far as the robot may come back from
BACK_ON_PATH_M = .08
MIN_SPEED_MPS = .05  # slower than this the motors may not turn at all


class PathFollower:
    def __init__(self, path, speed):
        self.path = path
        self.speed = speed
        self.index = 0
        self.reach = REACH_M

    def search_wider(self):
        """Look for the nearest place of the whole path that is still ahead."""
        self.reach = WIDE_REACH_M

    def command(self, pose):
        x, y, yaw = pose
        begin = max(0, self.index - 5)
        window = self.path[begin:self.index + 40] if self.reach == REACH_M else self.path[begin:]
        distances = np.linalg.norm(window[:, :2] - (x, y), axis=1)
        nearest = int(distances.argmin())
        if distances[nearest] > self.reach:
            return 0., 0., "off_route"
        if distances[nearest] <= BACK_ON_PATH_M:
            self.reach = REACH_M
        self.index = max(self.index, begin + nearest)
        end_x, end_y, end_heading = self.path[-1, :3]
        along = (x-end_x)*math.cos(end_heading) + (y-end_y)*math.sin(end_heading)
        lateral = -(x-end_x)*math.sin(end_heading) + (y-end_y)*math.cos(end_heading)
        if self.index >= len(self.path)-5 and along >= -.007 and abs(lateral) <= .055:
            return 0., 0., "arrived"
        px, py, heading, curvature, distance = self.path[self.index]
        cross = -(x-px)*math.sin(heading) + (y-py)*math.cos(heading)
        remaining = self.path[-1, 4] - distance
        speed = min(self.speed, max(MIN_SPEED_MPS, 2.0 * remaining))
        angular = speed*curvature + 2.8*math.remainder(heading-yaw, math.tau) - 5.6*cross
        return speed, float(np.clip(angular, -.75, .75)), "forwarding"
