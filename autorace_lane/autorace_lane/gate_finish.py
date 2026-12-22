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
    """Recognize the red flag either lowered across the lane or raised at its post."""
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
    if lowered == raised:
        return None
    return "closed" if lowered else "open"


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


class GateFinish:
    """Drive the last section in the frame of the lane that the camera sees.

    The estimated place has drifted by now. The middle of the straight lane before the gate
    gives the axis of the section, and the stop line gives the progress along it.
    """

    def __init__(self, config):
        self.config = config
        self.stage = "approach"
        self.line_estimates = deque(maxlen=3)
        self.line_seen = self.closed_seen = False
        self.stop_progress = config.approach_limit_m
        self.shift = 0.  # correction of the progress by the stop line
        self.lane_information, self.lane_sum = LANE_PRIOR.copy(), np.zeros(2)
        self.axis = (0., 0.)  # offset and slope of the lane axis in the estimated frame
        self.stopped_ns = None
        self.open_stamps = deque(maxlen=3)
        self.route = final_route(config)
        self.index = 0

    def observe(self, distance, position, progress, stamp):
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
        if self.stage != "waiting_gate":
            return
        if position == "closed":
            self.closed_seen = True
        if position != "open" or not self.closed_seen:
            self.open_stamps.clear()
        elif not self.open_stamps or stamp > self.open_stamps[-1]:
            if self.open_stamps and stamp - self.open_stamps[-1] > 420_000_000:
                self.open_stamps.clear()
            self.open_stamps.append(stamp)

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

    def angular(self, yaw, heading, curvature, speed, cross_error):
        correction = 2.6 * math.remainder(heading - yaw, math.tau) - 5.5 * cross_error
        return float(np.clip(speed * curvature + correction,
                             -self.config.max_angular_rps, self.config.max_angular_rps))

    def route_command(self, pose):
        c = self.config
        x, y, yaw = pose
        start = max(0, self.index - 3)
        window = self.route[start:self.index + 30]
        errors = np.linalg.norm(window[:, :2] - (x, y), axis=1)
        nearest = int(errors.argmin())
        if errors[nearest] > .18:
            return 0., 0., "off_route"
        self.index = max(self.index, start + nearest)
        rx, ry, target_yaw, curvature, distance = self.route[self.index]
        if target_yaw > 3.05 and x <= c.finish_x_m + .007:
            self.stage = "finished"
            return 0., 0., "finished"
        speed = min(c.finish_speed_mps, max(.027, 2 * (self.route[-1, 4] - distance)))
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
            speed = min(c.approach_speed_mps, max(.026, 1.8 * remaining))
            return speed, self.angular(yaw, 0., 0., speed, y), "forwarding"
        if self.stage == "waiting_gate":
            opened = (
                len(self.open_stamps) == self.open_stamps.maxlen
                and self.open_stamps[-1] - self.open_stamps[0] >= 100_000_000
                and now - self.open_stamps[-1] <= 400_000_000
            )
            if self.line_seen and opened and now - self.stopped_ns >= 750_000_000:
                self.stage = "to_finish"
                self.index = int(np.argmin((self.route[:,0]-x)**2 + (self.route[:,1]-y)**2))
            return 0., 0., "waiting_gate"
        if self.stage == "finished":
            return 0., 0., "finished"
        return self.route_command((x, y, yaw))
