"""Stop-line detection, observed gate release and final U-turn for AutoRace 2026."""

from collections import deque
from dataclasses import dataclass
import math
from statistics import median

import cv2
import numpy as np

from .camera_model import CameraModel


@dataclass(frozen=True)
class GateFinishConfig:
    approach_limit_m: float = .495
    # Near edge of the stop line in the section frame, from the track model. No other line
    # crosses this lane, so a line seen up to stop_line_search_m away from there is this one.
    stop_line_m: float = .621
    stop_line_search_m: float = .25
    # The middle of the lane seen farther than this from the expected one is a wrong reading.
    lane_search_m: float = .15
    stop_standoff_m: float = .135
    approach_speed_mps: float = .092
    finish_speed_mps: float = .105
    arc_start_m: float = 1.72
    arc_radius_m: float = .4175
    finish_x_m: float = 1.05
    max_angular_rps: float = .75
    arm_x_m: float = 1.02  # the arm of the barrier, 38 cm behind the stop line

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Gate parameters must be positive and finite")
        if max(self.approach_limit_m, self.finish_x_m) >= self.arc_start_m:
            raise ValueError("The stop and finish must lie ahead of the U-turn interconnection")


# The stop line is 38 mm thick. The strokes of the word painted 13 cm before it are 10 mm
# thick, and close to the camera they merge into a white band too.
MIN_LINE_THICKNESS_M = .02


def stop_line_distance(bgr, camera=CameraModel()):
    """Project the nearest edge of a wide white transverse marking."""
    h, w = bgr.shape[:2]
    top = int(.55 * h)
    roi = bgr[top:int(.98 * h), int(.27 * w):int(.73 * w)]
    white = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (0, 0, 220), (179, 45, 255))
    rows = np.flatnonzero((white != 0).mean(axis=1) >= .75)
    for band in reversed(np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)):
        if len(band) < 6 or band[-1] >= len(white) - 2:
            continue
        near, far = (camera.road_point(.5, (row + top + .5) / h, h / w)
                     for row in (band[-1], band[0]))
        if near and far and far[0] - near[0] >= MIN_LINE_THICKNESS_M:
            return near[0] if .11 <= near[0] <= .67 else None
    return None


def gate_position(bgr):
    """Recognize the red flag either lowered across the lane or raised at its post.

    A red flag in the lane means a closed gate whatever else is red in the frame.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    flag = cv2.inRange(hsv, (0, 135, 65), (14, 255, 255))
    flag |= cv2.inRange(hsv, (170, 135, 65), (179, 255, 255))
    low = flag[int(.26*h):int(.47*h), int(.30*w):int(.56*w)]
    high = flag[int(.01*h):int(.24*h), int(.56*w):int(.87*w)]

    def largest(roi):
        _, _, components, _ = cv2.connectedComponentsWithStats(roi)
        return max(components[1:, cv2.CC_STAT_AREA], default=0)

    floor = max(14, 180 * w * h / (640 * 480))
    lowered, raised = largest(low) >= floor, largest(high) >= floor
    if lowered:
        return "closed"
    return "open" if raised else None


def arm_in_scan(points, config):
    """Whether the lidar sees the flag of the lowered arm; points are in the lane's frame.

    The arm itself is below the scan plane. Its flag reaches the plane and stands in the
    lane; the post beside the lane does not count.
    """
    x, y = points.T
    return np.count_nonzero((abs(x - config.arm_x_m) <= .10) & (abs(y) <= .16)) >= 2


def final_route(config):
    """Sample the two straights and the local left U-turn."""
    spacing = .008
    straight = np.linspace(0., config.arc_start_m, math.ceil(config.arc_start_m / spacing)+1)
    arc_length = math.pi * config.arc_radius_m
    arc = np.linspace(0., math.pi, math.ceil(arc_length / spacing)+1)[1:]
    back_length = config.arc_start_m - config.finish_x_m
    back = np.linspace(0., back_length, math.ceil(back_length / spacing)+1)[1:]
    return np.vstack((
        np.column_stack((straight, np.zeros_like(straight), np.zeros_like(straight),
                         np.zeros_like(straight), straight)),
        np.column_stack((
            config.arc_start_m + config.arc_radius_m * np.sin(arc),
            config.arc_radius_m * (1-np.cos(arc)), arc, np.full_like(arc, 1/config.arc_radius_m),
            config.arc_start_m + config.arc_radius_m*arc,
        )),
        np.column_stack((
            config.arc_start_m-back, np.full_like(back, 2*config.arc_radius_m),
            np.full_like(back, math.pi), np.zeros_like(back),
            config.arc_start_m+arc_length+back,
        )),
    ))


# Spread of the lane middle seen by the camera, and what is expected before it is seen:
# the lane axis within 10 cm and 3 degrees of the estimated one.
LANE_SIGMA_M = .01
LANE_PRIOR = np.diag((1 / .10**2, 1 / .05**2))

# How long the way must look free before the robot drives on, seconds.
MIN_STOP_S = .75
OPEN_S = .4  # the closed arm was seen, now the flag is up
LIDAR_FREE_S = 3.  # the lidar saw the flag and it has gone; the camera may be mistaken
FLAG_GONE_S = 3.  # the closed arm was seen, now no flag is seen at all
# The judge lifts the arm 3-4 s after the stop. A robot that has never seen it lowered waits
# until the arm is up for certain: standing here to the end costs the finish as well.
NEVER_CLOSED_S, NEVER_CLOSED_OPEN_S = 6., 1.
NOTHING_SEEN_S = 12.
BLIND_S = 3.  # so long without a picture the camera is considered lost
LIDAR_DOUBTED_S = 20.
# The reasons to go against one of the sensors: afterwards it does not stop the robot again.
LIDAR_FREE = "the lidar no longer sees the arm"
LIDAR_DOUBTED = "the flag is up, the lidar sees something else"
# On the first centimetres after the start the arm is still far enough to stop again.
RECHECK_M = .12

MIN_SPEED_MPS = .04  # slower than this the motors may not turn at all
REACH_M, WIDE_REACH_M, BACK_ON_ROUTE_M = .18, .35, .08


class Run:
    """An unbroken run of the same observation, measured by the stamps of its samples."""

    MAX_GAP_NS = 420_000_000

    def __init__(self):
        self.clear()

    def clear(self):
        self.first = self.last = None
        self.count = 0

    def add(self, stamp):
        if self.last is not None and stamp <= self.last:
            return
        if self.last is None or stamp - self.last > self.MAX_GAP_NS:
            self.first, self.count = stamp, 0
        self.last = stamp
        self.count += 1

    def lasts(self, seconds, now):
        return (self.count >= 3 and self.last - self.first >= seconds * 1e9
                and now - self.last <= self.MAX_GAP_NS)


class GateFinish:
    """Drive the last section in the frame of the lane that the camera sees.

    The estimated place has drifted by now. The middle of the straight lane before the gate
    gives the axis of the section, and the stop line gives the progress along it.
    """

    def __init__(self, config):
        self.config = config
        self.stage = "approach"
        self.line_estimates = deque(maxlen=3)
        self.line_seen = False
        self.closed_seen = self.arm_seen = False  # by the camera and by the lidar
        self.stop_progress = config.approach_limit_m
        self.shift = 0.  # correction of the progress by the stop line
        self.lane_information, self.lane_sum = LANE_PRIOR.copy(), np.zeros(2)
        self.axis = (0., 0.)  # offset and slope of the lane axis in the estimated frame
        self.stopped_ns = self.looked_ns = None  # the stop at the line, the last picture
        self.closed, self.opened, self.not_closed = Run(), Run(), Run()  # the camera's frames
        self.arm, self.free = Run(), Run()  # the lidar's scans
        self.left_at_m = None  # progress at which the robot drove on
        self.released_by = None
        self.route = final_route(config)
        self.index = 0
        self.reach = REACH_M

    def forget(self):
        """Drop the current observations: the sensors were interrupted."""
        self.line_estimates.clear()
        for run in (self.closed, self.opened, self.not_closed, self.arm, self.free):
            run.clear()

    def watches_the_arm(self, progress):
        """Whether the arm still decides: at the line and on the first centimetres after it."""
        return self.stage == "waiting_gate" or (
            self.stage == "to_finish" and progress + self.shift - self.left_at_m <= RECHECK_M)

    def observe(self, distance, position, progress, stamp):
        self.observe_line(distance, progress)
        if not self.watches_the_arm(progress):
            return
        self.looked_ns = stamp
        if position == "closed":
            self.closed.add(stamp)
            self.closed_seen |= self.closed.lasts(.1, stamp)
            self.opened.clear()
            self.not_closed.clear()
            return
        self.closed.clear()
        self.not_closed.add(stamp)
        if position == "open":
            self.opened.add(stamp)
        else:
            self.opened.clear()

    def observe_arm(self, points, progress, stamp):
        """Look for the lowered arm in a scan given in the estimated frame of the section."""
        if not self.watches_the_arm(progress):
            return
        if arm_in_scan(self.to_lane(points), self.config):
            self.arm.add(stamp)
            self.arm_seen |= self.arm.lasts(.1, stamp)
            self.free.clear()
        else:
            self.arm.clear()
            self.free.add(stamp)

    def observe_line(self, distance, progress):
        if self.stage not in ("approach", "waiting_gate"):
            return
        c = self.config
        if distance is not None and abs(progress + distance - c.stop_line_m) <= c.stop_line_search_m:
            self.line_estimates.append(progress + distance)
            if len(self.line_estimates) == self.line_estimates.maxlen and (
                max(self.line_estimates) - min(self.line_estimates) <= .027
            ):
                self.line_seen = True
                if self.stage == "approach":
                    self.shift = c.stop_line_m - median(self.line_estimates)
                    self.stop_progress = min(c.approach_limit_m, c.stop_line_m - c.stop_standoff_m)
        else:
            self.line_estimates.clear()

    def way_is_free(self, now):
        """Decide by the camera and the lidar whether the arm is up; return the reason.

        Only one wait has no limit: the camera sees the lowered flag, and the lidar has never
        seen it. Whatever stands in the way of the robot stops it later all the same.
        """
        waited = (now - self.stopped_ns) / 1e9
        if waited < MIN_STOP_S:
            return None
        if waited >= LIDAR_DOUBTED_S and self.opened.lasts(NEVER_CLOSED_OPEN_S, now):
            return LIDAR_DOUBTED
        if self.arm.count:
            return None
        if self.arm_seen and self.free.lasts(LIDAR_FREE_S, now):
            return LIDAR_FREE
        if (waited >= NOTHING_SEEN_S and self.free.lasts(LIDAR_FREE_S, now)
                and now - max(self.stopped_ns, self.looked_ns or 0) >= BLIND_S * 1e9):
            return "there is no picture, and the lidar sees no arm"
        if self.closed.count:
            return None
        if self.closed_seen or self.arm_seen:
            if self.opened.lasts(OPEN_S, now):
                return "the flag is up"
            if self.not_closed.lasts(FLAG_GONE_S, now):
                return "the flag has left the lane"
        elif waited >= NEVER_CLOSED_S and self.opened.lasts(NEVER_CLOSED_OPEN_S, now):
            return "the flag is up, the closed arm was not seen"
        elif waited >= NOTHING_SEEN_S and self.not_closed.lasts(FLAG_GONE_S, now):
            return "no arm was seen at all"
        return None

    def arm_came_back(self):
        camera = self.closed.count >= 2 and self.released_by != LIDAR_FREE
        return camera or (self.arm.count >= 2 and self.released_by != LIDAR_DOUBTED)

    def observe_lane(self, ahead, left, pose):
        """Take in the middle of the lane, seen ahead and to the left of the stated pose."""
        if self.stage not in ("approach", "waiting_gate"):
            return
        x, y, yaw = pose
        cosine, sine = math.cos(yaw), math.sin(yaw)
        along, across = x + cosine*ahead - sine*left, y + sine*ahead + cosine*left
        if abs(across) > self.config.lane_search_m:
            return
        row = np.array([1., along])
        self.lane_information += np.outer(row, row) / LANE_SIGMA_M**2
        self.lane_sum += row * across / LANE_SIGMA_M**2
        self.axis = tuple(np.linalg.solve(self.lane_information, self.lane_sum))

    def aligned(self, pose):
        """Pose in the frame of the lane: y = 0 is its middle, the stop line is at stop_line_m."""
        offset, slope = self.axis
        turn = math.atan(slope)
        cosine, sine = math.cos(turn), math.sin(turn)
        x, y = pose[0], pose[1] - offset
        return cosine*x + sine*y + self.shift, cosine*y - sine*x, math.remainder(pose[2] - turn, math.tau)

    def to_lane(self, points):
        """Points of the estimated section frame in the frame of the lane, as in aligned()."""
        offset, slope = self.axis
        turn = math.atan(slope)
        cosine, sine = math.cos(turn), math.sin(turn)
        x, y = points[:, 0], points[:, 1] - offset
        return np.column_stack((cosine*x + sine*y + self.shift, cosine*y - sine*x))

    def search_wider(self):
        """Look for the nearest place of the whole route that is still ahead."""
        self.reach = WIDE_REACH_M

    def angular(self, yaw, heading, curvature, speed, cross_error):
        correction = 2.6 * math.remainder(heading - yaw, math.tau) - 5.5 * cross_error
        return float(np.clip(speed * curvature + correction,
                             -self.config.max_angular_rps, self.config.max_angular_rps))

    def route_command(self, pose):
        c = self.config
        x, y, yaw = pose
        start = max(0, self.index - 3)
        window = self.route[start:self.index + 30] if self.reach == REACH_M else self.route[start:]
        errors = np.linalg.norm(window[:, :2] - (x, y), axis=1)
        nearest = int(errors.argmin())
        if errors[nearest] > self.reach:
            return 0., 0., "off_route"
        if errors[nearest] <= BACK_ON_ROUTE_M:
            self.reach = REACH_M
        self.index = max(self.index, start + nearest)
        rx, ry, target_yaw, curvature, distance = self.route[self.index]
        if target_yaw > 3.05 and x <= c.finish_x_m + .007:
            self.stage = "finished"
            return 0., 0., "finished"
        speed = min(c.finish_speed_mps, max(MIN_SPEED_MPS, 2 * (self.route[-1, 4] - distance)))
        cross_error = -math.sin(target_yaw)*(x-rx) + math.cos(target_yaw)*(y-ry)
        return speed, self.angular(yaw, target_yaw, curvature, speed, cross_error), "forwarding"

    def command(self, pose, now):
        x, y, yaw = self.aligned(pose)
        c = self.config
        if self.stage == "approach":
            remaining = self.stop_progress - x
            if remaining <= .006:
                self.stage = "waiting_gate"
                self.stopped_ns = now
                return 0., 0., "waiting_gate"
            speed = min(c.approach_speed_mps, max(MIN_SPEED_MPS, 1.8 * remaining))
            return speed, self.angular(yaw, 0., 0., speed, y), "forwarding"
        if self.stage == "waiting_gate":
            self.released_by = self.way_is_free(now)
            if self.released_by:
                self.stage = "to_finish"
                self.left_at_m = x
                self.index = int(np.argmin((self.route[:, 0]-x)**2 + (self.route[:, 1]-y)**2))
            return 0., 0., "waiting_gate"
        if self.stage == "finished":
            return 0., 0., "finished"
        if self.arm_came_back() and x - self.left_at_m <= RECHECK_M:
            self.stage = "waiting_gate"
            self.stopped_ns = now
            return 0., 0., "waiting_gate"
        return self.route_command((x, y, yaw))
