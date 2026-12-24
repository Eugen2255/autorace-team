"""Camera observations and speed control for the AutoRace start and brake section."""

from collections import deque
from dataclasses import dataclass
import math
from statistics import median

import cv2
import numpy as np


GREEN_MIN_FRAMES = 3
GREEN_MIN_RUN_NS = 110_000_000
GREEN_MAX_GAP_NS = 400_000_000
LEFT_THE_LINE_M = .02


@dataclass(frozen=True)
class StartBrakeConfig:
    cruise_mps: float = .24
    acceleration_mps2: float = .32
    braking_mps2: float = .24
    stop_inside_m: float = .24
    stop_tolerance_m: float = .006
    # From the start line to the middle of the braking zone: 0.16 m to the first gate, 2.38 m
    # to the zone and half of its 0.36 m. The robot stops there if the camera misses the zone.
    nominal_stop_m: float = 2.72
    zone_search_m: float = .35  # an edge seen farther from the nominal one is something else
    camera_height_m: float = .103
    camera_forward_m: float = .065
    camera_pitch_rad: float = .20
    camera_focal_width_ratio: float = .318535

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.camera_pitch_rad >= math.pi / 2 or self.stop_tolerance_m >= self.stop_inside_m:
            raise ValueError("Invalid camera pitch or stopping tolerance")


# Where the traffic light may stand in the startup view, as shares of the frame: the race
# rules put it to the right of the start, the simulator to the left. The road is in between.
SIGNAL_ROWS = (.24, .52)
SIGNAL_COLUMNS = ((.05, .45), (.55, .95))
# A lamp of the simulator is a coloured disc. One of the real light is an LED of 5 mm: three or four
# pixels, white in the middle, coloured only around it. The yellow one looks red to the camera, so
# red and yellow are not told apart for certain. Both of them hold the robot.
LAMP_HUES = {
    "red": ((0, 12), (165, 179)),
    "yellow": ((13, 40),),
    "green": ((50, 95),),
}
LIT_V = 200  # the least brightness of a lit lamp, 240 in its middle
HOUSING_V = 150  # above, below, left and right of a lamp it is darker: its housing
HOUSING_DISCS = 6  # lamps of one traffic light are at most so many disc sizes apart


@dataclass(frozen=True)
class Lamp:
    color: str
    x: float
    y: float
    size: float

    def in_one_housing(self, other):
        reach = HOUSING_DISCS * max(self.size, other.size)
        return math.hypot(self.x - other.x, self.y - other.y) <= reach


def lamp_color(hsv, x, y, w, h):
    """Colour of the light around a bright spot, None if it is not a lamp in a dark housing."""
    def part(top, bottom, left, right):
        return hsv[max(0, y + top):max(0, y + bottom), max(0, x + left):max(0, x + right)]

    sides = (part(-4, -2, -2, w + 2), part(h + 2, h + 4, -2, w + 2),
             part(-2, h + 2, -4, -2), part(-2, h + 2, w + 2, w + 4))
    if (part(0, h, 0, w)[..., 2].max() < 240
            or any(not side.size or np.median(side[..., 2]) > HOUSING_V for side in sides)):
        return None
    hue, saturation, value = np.moveaxis(part(-2, h + 2, -2, w + 2), 2, 0)
    hues = hue[(saturation >= 85) & (value >= 100)]
    for color, ranges in LAMP_HUES.items():
        inside = sum(((low <= hues) & (hues <= high)).sum() for low, high in ranges)
        if inside >= max(4, .6 * len(hues)):
            return color
    return None


def lit_lamps(bgr):
    """Find compact, lit signal lamps on both sides of the road ahead."""
    height, width = bgr.shape[:2]
    scale = max(.25, width * height / (640 * 480))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    top, bottom = (int(share * height) for share in SIGNAL_ROWS)
    lamps = []
    for columns in SIGNAL_COLUMNS:
        left, right = (int(share * width) for share in columns)
        lit = (hsv[top:bottom, left:right, 2] >= LIT_V).astype(np.uint8)
        _, _, spots, centroids = cv2.connectedComponentsWithStats(lit)
        for (x, y, w, h, area), (cx, cy) in zip(spots[1:], centroids[1:]):
            if not (2 <= area <= 110 * scale and .3 <= w / h <= 3.2):
                continue
            color = lamp_color(hsv, left + x, top + y, w, h)
            if color:
                lamps.append(Lamp(color, left + cx, top + cy, max(w, h)))
    return lamps


class SignalWatch:
    """Tell the traffic light from other bright spots while the robot stands at the start.

    A green lamp counts if red or yellow was lit in the same housing before. Without such a
    lamp, any red or yellow spot in sight holds the robot, and a lone green one lets it go.
    """

    def __init__(self):
        self.stop_lamps = []

    def read(self, bgr):
        lamps = lit_lamps(bgr)
        stops = [lamp for lamp in lamps if lamp.color != "green"]
        greens = [lamp for lamp in lamps if lamp.color == "green"
                  and not any(map(lamp.in_one_housing, stops))]
        if any(green.in_one_housing(stop) for green in greens for stop in self.stop_lamps):
            return "green"
        for lamp in stops:
            if not any(math.hypot(lamp.x - known.x, lamp.y - known.y) <= lamp.size
                       for known in self.stop_lamps):
                self.stop_lamps.append(lamp)
        if stops:
            return "red" if any(lamp.color == "red" for lamp in stops) else "yellow"
        return "green" if greens else "unknown"


def signal_color(bgr):
    """Colour of the traffic light in a single frame, without the memory of a SignalWatch."""
    return SignalWatch().read(bgr)


# The brown paint of the braking zone and the yellow stripes on it. On the real track they are
# half as bright in the shadow, and pale in the glare of the windows.
ZONE_HSV = (8, 50, 55), (30, 255, 255)


def braking_entry_distance(bgr, config):
    """Project the near edge of the brown braking patch onto the road, in metres."""
    height, width = bgr.shape[:2]
    top, bottom = int(.45 * height), int(.83 * height)
    roi = bgr[top:bottom, int(.30 * width):int(.70 * width)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    zone = cv2.inRange(hsv, *ZONE_HSV)
    covered = (zone != 0).mean(axis=1) >= .64
    rows = np.flatnonzero(covered)
    if len(rows) < 5 or rows[-1] >= len(covered) - 2:
        return None
    edge = rows[-1]
    if covered[max(0, edge - 10):edge + 1].sum() < 5:
        return None

    focal = config.camera_focal_width_ratio * width
    vertical = (top + edge + .5 - height / 2) / focal
    sine, cosine = math.sin(config.camera_pitch_rad), math.cos(config.camera_pitch_rad)
    down = sine + vertical * cosine
    if down <= 0:
        return None
    depth = config.camera_height_m / down
    distance = config.camera_forward_m + depth * (cosine - vertical * sine)
    return distance if .18 <= distance <= .70 else None


class StartBrake:
    """Start on confirmed green, then stop at a camera-relative odometry target."""

    def __init__(self, config):
        self.config = config
        self.state = "waiting_green"
        self.signal = SignalWatch()
        self.clear_green()
        self.zone_estimates = deque(maxlen=3)
        self.stop_at_m = None
        self.zone_edge_m = None  # progress at the near edge of the zone, if the camera saw it
        self.speed = 0.0

    def clear_green(self):
        self.green_first_ns = self.green_last_ns = None
        self.green_frames = 0

    def observe_signal(self, color, stamp_ns):
        # Confirm green by the duration of an uninterrupted run of distinct frames,
        # so the check does not depend on the camera frame rate.
        if color != "green":
            self.clear_green()
        elif self.green_last_ns is None or stamp_ns > self.green_last_ns:
            if self.green_last_ns is not None and stamp_ns - self.green_last_ns > GREEN_MAX_GAP_NS:
                self.clear_green()
            if self.green_first_ns is None:
                self.green_first_ns = stamp_ns
            self.green_last_ns = stamp_ns
            self.green_frames += 1

    def start_if_green(self):
        if (
            self.state == "waiting_green"
            and self.green_frames >= GREEN_MIN_FRAMES
            and self.green_last_ns - self.green_first_ns >= GREEN_MIN_RUN_NS
        ):
            self.state = "accelerating"
            return True
        return False

    def observe_zone(self, travel_m, distance_m):
        if self.state != "accelerating":
            return
        c = self.config
        estimate = None if distance_m is None else travel_m + distance_m + c.stop_inside_m
        if estimate is None or abs(estimate - c.nominal_stop_m) > c.zone_search_m:
            self.zone_estimates.clear()
            return
        self.zone_estimates.append(estimate)
        if (
            len(self.zone_estimates) == self.zone_estimates.maxlen
            and max(self.zone_estimates) - min(self.zone_estimates) <= .045
            and distance_m <= .38
        ):
            self.stop_at_m = median(self.zone_estimates)
            self.zone_edge_m = self.stop_at_m - c.stop_inside_m
            self.state = "braking"

    def command_speed(self, travel_m, dt_s, ready):
        if not ready or self.state not in ("accelerating", "braking"):
            self.speed = 0.0
            return self.speed

        # Until the camera has found the zone, its place is known from the race rules.
        stop_at_m = self.config.nominal_stop_m if self.stop_at_m is None else self.stop_at_m
        remaining = stop_at_m - travel_m
        if remaining <= self.config.stop_tolerance_m:
            self.state = "stopped"
            self.speed = 0.0
            return self.speed
        limit = math.sqrt(2 * self.config.braking_mps2 * remaining)
        if limit < self.config.cruise_mps:
            self.state = "braking"
            self.stop_at_m = stop_at_m
        limit = min(limit, self.config.cruise_mps)

        self.speed = min(limit, self.speed + self.config.acceleration_mps2 * dt_s)
        return self.speed

    def hold(self, travel_m):
        """Stop for an obstacle: accelerate from rest, and from the line only on a new green."""
        self.speed = 0.0
        if self.state == "accelerating" and travel_m < LEFT_THE_LINE_M:
            self.state = "waiting_green"
            self.clear_green()

    def invalidate(self):
        self.clear_green()
        self.zone_estimates.clear()
        self.speed = 0.0
        if self.state in ("accelerating", "braking"):
            self.state = "time_reset"
