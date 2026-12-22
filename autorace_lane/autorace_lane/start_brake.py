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
    search_limit_m: float = 2.75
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


def signal_color(bgr):
    """Read only compact, lit signal discs in the startup view."""
    height, width = bgr.shape[:2]
    roi = bgr[int(.29 * height):int(.47 * height), int(.18 * width):int(.44 * width)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 85, 230), (9, 255, 255))
    red |= cv2.inRange(hsv, (170, 85, 230), (179, 255, 255))
    masks = {
        "red": red,
        "yellow": cv2.inRange(hsv, (18, 85, 230), (34, 255, 255)),
        "green": cv2.inRange(hsv, (55, 85, 230), (95, 255, 255)),
    }
    lit = []
    scale = max(0.25, width * height / (640 * 480))
    for color, mask in masks.items():
        _, _, components, _ = cv2.connectedComponentsWithStats(mask)
        if any(
            6 * scale <= area <= 110 * scale and .45 <= w / h <= 2.2
            for _, _, w, h, area in components[1:]
        ):
            lit.append(color)
    return lit[0] if len(lit) == 1 else "unknown"


def braking_entry_distance(bgr, config):
    """Project the near edge of the brown braking patch onto the road, in metres."""
    height, width = bgr.shape[:2]
    top, bottom = int(.45 * height), int(.83 * height)
    roi = bgr[top:bottom, int(.30 * width):int(.70 * width)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    brown = cv2.inRange(hsv, (12, 65, 90), (29, 145, 170))
    covered = (brown != 0).mean(axis=1) >= .64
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
        self.clear_green()
        self.zone_estimates = deque(maxlen=3)
        self.stop_at_m = None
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
        if distance_m is None:
            self.zone_estimates.clear()
            return
        self.zone_estimates.append(travel_m + distance_m + self.config.stop_inside_m)
        if (
            len(self.zone_estimates) == self.zone_estimates.maxlen
            and max(self.zone_estimates) - min(self.zone_estimates) <= .045
            and distance_m <= .38
        ):
            self.stop_at_m = median(self.zone_estimates)
            self.state = "braking"

    def command_speed(self, travel_m, dt_s, ready):
        if not ready or self.state not in ("accelerating", "braking"):
            self.speed = 0.0
            return self.speed

        limit = self.config.cruise_mps
        if self.stop_at_m is not None:
            remaining = self.stop_at_m - travel_m
            if remaining <= self.config.stop_tolerance_m:
                self.state = "stopped"
                self.speed = 0.0
                return self.speed
            limit = min(limit, math.sqrt(2 * self.config.braking_mps2 * remaining))
        elif travel_m >= self.config.search_limit_m:
            self.state = "braking_zone_missing"
            self.speed = 0.0
            return self.speed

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
