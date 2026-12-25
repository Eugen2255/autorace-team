"""Perception and odometry-tracked manoeuvre for the AutoRace parking station."""

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .camera_model import CameraModel


# The regulations allow a blue, green or white occupied-cell marker, at least 200 mm tall.
MARKER_HSV = {
    "green": ((48, 95, 80), (94, 255, 255)),
    "blue": ((100, 95, 60), (130, 255, 255)),
    "white": ((0, 0, 200), (179, 40, 255)),
}
MARKER_CENTRE_M = .10
MARKER_MIN_HEIGHT_M = .20


def marker_colors(names):
    """Validate a list of marker colour names from a ROS parameter."""
    colors = tuple(names)
    if not colors or any(color not in MARKER_HSV for color in colors):
        raise ValueError(f"Marker colours must be a non-empty subset of {sorted(MARKER_HSV)}")
    return colors


@dataclass(frozen=True)
class ParkingConfig:
    near_cell_x_m: float = .50
    far_cell_x_m: float = 1.04
    marker_y_m: float = .815
    parked_y_m: float = .855
    finish_x_m: float = 1.48
    look_yaw_rad: float = .65
    travel_mps: float = .115
    parking_mps: float = .09
    max_angular_rps: float = .60
    hold_s: float = 2.8  # from the command to stop, the regulations ask for 2 s without motion

    def __post_init__(self):
        if not all(math.isfinite(value) and value > 0 for value in vars(self).values()):
            raise ValueError("Parking parameters must be positive and finite")
        if not (self.near_cell_x_m < self.far_cell_x_m < self.finish_x_m):
            raise ValueError("Parking cells and exit must be ordered from the start")
        if self.look_yaw_rad >= math.pi / 2:
            raise ValueError("Survey yaw must be between zero and 90 degrees")

    @property
    def cells(self):
        return (self.near_cell_x_m, self.far_cell_x_m)


def exclusive_cell(strengths, minimum, noise_floor):
    first, second = strengths
    if first >= minimum and second <= noise_floor:
        return 0
    if second >= minimum and first <= noise_floor:
        return 1
    return None


# A cell is 54 cm wide and 70 cm deep, and what occupies it may stand anywhere in it. Its edges are
# left out: the robot knows its place to about 10 cm.
CELL_HALF_WIDTH_M = .20
CELL_HALF_DEPTH_M = .30


def lidar_votes(points, config):
    """Number of lidar points in each cell."""
    x, y = points.T
    at_depth = abs(y - config.marker_y_m) <= CELL_HALF_DEPTH_M
    return [np.count_nonzero(at_depth & (abs(x - center) <= CELL_HALF_WIDTH_M))
            for center in config.cells]


def lidar_occupied(points, config):
    return exclusive_cell(lidar_votes(points, config), minimum=5, noise_floor=2)


def marker_window(pose, cell_x, config, camera, width, height):
    """Image box around one cell's marker and the marker's height in pixels, or None."""
    x, y, yaw = pose
    cosine, sine = math.cos(yaw), math.sin(yaw)
    focal = camera.focal_width_ratio * width
    dx, dy = cell_x - x, config.marker_y_m - y
    forward = cosine * dx + sine * dy - camera.forward_m
    lateral = -sine * dx + cosine * dy - camera.lateral_m
    down = camera.height_m - MARKER_CENTRE_M
    pitch_cos, pitch_sin = math.cos(camera.pitch_rad), math.sin(camera.pitch_rad)
    depth = forward * pitch_cos + down * pitch_sin
    if depth <= 0:
        return None
    u = width / 2 - focal * lateral / depth
    v = height / 2 + focal * (down * pitch_cos - forward * pitch_sin) / depth
    half_w = max(8, round(.15 * focal / depth))
    half_h = max(8, round(.11 * focal / depth))
    return (round(u) - half_w, round(v) - half_h, round(u) + half_w, round(v) + half_h,
            MARKER_MIN_HEIGHT_M * focal / depth)


def marker_mask(bgr, colors):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    for color in colors:
        mask |= cv2.inRange(hsv, *MARKER_HSV[color])
    return mask


def camera_occupied(bgr, pose, config, camera=CameraModel(), colors=("green",)):
    """Confirm visually that one surveyed cell contains the occupied-cell marker."""
    height, width = bgr.shape[:2]
    mask = marker_mask(bgr, colors)
    votes = []
    for center in config.cells:
        window = marker_window(pose, center, config, camera, width, height)
        if window is None:
            return None
        left, top, right, bottom, marker_px = window
        if left < 0 or top < 0 or right > width or bottom > height:
            return None
        _, _, components, _ = cv2.connectedComponentsWithStats(mask[top:bottom, left:right])
        # Only an upright blob can be the marker: flat cell lines and tape are rejected.
        upright = components[1:][components[1:, cv2.CC_STAT_HEIGHT] >= .5 * marker_px]
        votes.append(max(upright[:, cv2.CC_STAT_AREA], default=0))
    scale = width * height / (640 * 480)
    return exclusive_cell(votes, minimum=max(8, 30 * scale), noise_floor=max(2, 10 * scale))


# The robot waits so long for the camera and the lidar to name the same cell. Then the lidar
# alone decides, then the camera alone, unless the lidar has more points in the cell that would be
# the free one, and at last the cell with fewer points in it: a wrong guess costs this station
# only, standing here costs all that follow.
LIDAR_ALONE_NS = 2_500_000_000
CAMERA_ALONE_NS = 4_000_000_000
GUESS_NS = 6_000_000_000
# Slower than this the motors may not turn at all.
MIN_TURN_RPS = .15
MIN_DRIVE_MPS = .04


def settled(votes):
    """The cell named by three observations in a row, or None."""
    return votes[0] if len(votes) == votes.maxlen and len(set(votes)) == 1 else None


class Parking:
    def __init__(self, config):
        self.config = config
        self.stage = "survey_turn"
        self.camera_votes, self.lidar_votes = deque(maxlen=3), deque(maxlen=3)
        self.points = (0, 0)
        self.selecting_since_ns = None
        self.free_cell = None
        self.chosen_by = None
        self.parked_at_ns = None

    def observe(self, camera, lidar):
        self.observe_camera(camera)
        self.observe_lidar(lidar)

    def observe_camera(self, occupied):
        self.take(self.camera_votes, occupied)

    def observe_lidar(self, occupied, points=(0, 0)):
        self.take(self.lidar_votes, occupied)
        self.points = points

    def take(self, votes, occupied):
        if occupied is None:
            votes.clear()
        else:
            votes.append(occupied)
        if self.stage == "selecting":
            camera, lidar = settled(self.camera_votes), settled(self.lidar_votes)
            if camera is not None and camera == lidar:
                self.choose(1 - camera, "camera and lidar")

    def choose(self, cell, by):
        self.free_cell, self.chosen_by = cell, by
        self.stage = "align_approach"

    def choose_in_time(self, now_ns):
        if self.selecting_since_ns is None:
            self.selecting_since_ns = now_ns
        waited = now_ns - self.selecting_since_ns
        camera, lidar = settled(self.camera_votes), settled(self.lidar_votes)
        if waited >= LIDAR_ALONE_NS and lidar is not None:
            self.choose(1 - lidar, "lidar alone")
        elif (waited >= CAMERA_ALONE_NS and camera is not None
              and self.points[camera] >= self.points[1 - camera]):
            self.choose(1 - camera, "camera alone")
        elif waited >= GUESS_NS:
            self.choose(int(self.points[0] > self.points[1]), "guess")

    def leave_cell(self):
        """Back out: something stands in the way into the cell."""
        if self.stage == "entering":
            self.stage = "reversing"

    def turn(self, yaw, target, next_stage):
        error = math.remainder(target - yaw, math.tau)
        if abs(error) <= .020:
            self.stage = next_stage
            return 0., 0.
        rate = min(self.config.max_angular_rps, max(MIN_TURN_RPS, 2.0 * abs(error)))
        return 0., math.copysign(rate, error)

    def along(self, remaining, cross_error, yaw, heading, speed, direction, next_stage, now_ns):
        if remaining <= .006:
            self.stage = next_stage
            if next_stage == "parked":
                self.parked_at_ns = now_ns
            return 0., 0.
        lateral = float(np.clip(3.8 * cross_error, -.30, .30))
        desired = heading + direction * lateral
        error = math.remainder(desired - yaw, math.tau)
        angular = float(np.clip(2.5 * error, -self.config.max_angular_rps, self.config.max_angular_rps))
        linear = direction * min(speed, max(MIN_DRIVE_MPS, 1.8 * remaining))
        return linear, angular

    def command(self, pose, now_ns):
        stage = self.stage
        command = self.stage_command(pose, now_ns)
        if self.stage != stage and self.stage not in ("selecting", "parked", "finished"):
            # The next stage moves at once: a zero between them would end the robot's
            # control session for nothing.
            return self.stage_command(pose, now_ns)
        return command

    def stage_command(self, pose, now_ns):
        x, y, yaw = pose
        c = self.config
        if self.stage == "survey_turn":
            return self.turn(yaw, c.look_yaw_rad, "selecting")
        if self.stage == "align_approach":
            return self.turn(yaw, 0., "approach_cell")
        if self.stage == "selecting":
            self.choose_in_time(now_ns)
            return 0., 0.
        if self.stage == "finished":
            return 0., 0.

        cell_x = c.cells[self.free_cell]
        if self.stage == "approach_cell":
            return self.along(cell_x - x, -y, yaw, 0., c.travel_mps, 1, "turn_into_cell", now_ns)
        if self.stage == "turn_into_cell":
            return self.turn(yaw, math.pi / 2, "entering")
        if self.stage == "entering":
            return self.along(c.parked_y_m - y, x - cell_x, yaw, math.pi / 2, c.parking_mps,
                              1, "parked", now_ns)
        if self.stage == "parked":
            if now_ns - self.parked_at_ns >= round(c.hold_s * 1e9):
                self.stage = "reversing"
            return 0., 0.
        if self.stage == "reversing":
            return self.along(y, x - cell_x, yaw, math.pi / 2, c.parking_mps, -1,
                              "align_exit", now_ns)
        if self.stage == "align_exit":
            return self.turn(yaw, 0., "returning")
        return self.along(c.finish_x_m - x, -y, yaw, 0., c.travel_mps, 1, "finished", now_ns)
