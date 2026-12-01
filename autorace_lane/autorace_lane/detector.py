"""Estimate the lane center from paired yellow and white boundaries."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectorConfig:
    roi_top: float = 0.60
    roi_bottom: float = 0.97
    lookahead_y: float = 0.78
    target_x: float = 0.50
    row_step: float = 0.012
    max_gap: float = 0.055
    min_run_width: float = 0.009
    min_lane_width: float = 0.16
    max_lane_width: float = 0.92
    min_observed_pairs: int = 4
    yellow_lower: tuple[int, int, int] = (18, 115, 120)
    yellow_upper: tuple[int, int, int] = (42, 255, 255)
    white_lower: tuple[int, int, int] = (0, 0, 232)
    white_upper: tuple[int, int, int] = (179, 35, 255)

    def __post_init__(self):
        if not 0 <= self.roi_top < self.lookahead_y < self.roi_bottom <= 1:
            raise ValueError("Expected roi_top < lookahead_y < roi_bottom within [0, 1]")
        if not 0 <= self.target_x <= 1:
            raise ValueError("target_x must be within [0, 1]")
        if not (0 < self.row_step < self.roi_bottom - self.roi_top and 0 <= self.max_gap <= 1):
            raise ValueError("Invalid row_step or max_gap")
        if not 0 < self.min_run_width <= self.min_lane_width < self.max_lane_width <= 1:
            raise ValueError("Invalid run or lane width fractions")
        if self.min_observed_pairs < 2:
            raise ValueError("min_observed_pairs must be at least 2")
        for lower, upper in (
            (self.yellow_lower, self.yellow_upper),
            (self.white_lower, self.white_upper),
        ):
            if len(lower) != 3 or len(upper) != 3 or not all(
                0 <= lo <= hi <= limit
                for lo, hi, limit in zip(lower, upper, (179, 255, 255))
            ):
                raise ValueError("Invalid OpenCV HSV bounds")


@dataclass(frozen=True)
class Detection:
    yellow_mask: np.ndarray
    white_mask: np.ndarray
    rows: np.ndarray
    left: np.ndarray
    right: np.ndarray
    left_observed: np.ndarray
    right_observed: np.ndarray
    center: tuple[float, int] | None
    reason: str


def runs(mask_row, min_width):
    """Return inclusive bounds of matching horizontal runs."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask_row != 0, False]))
    return [(a, b - 1) for a, b in edges.reshape(-1, 2) if b - a >= min_width]


def interpolate_short_gaps(rows, positions, max_gap_px):
    """Fill only gaps bracketed by observations close enough in image rows."""
    result = positions.copy()
    observed = np.flatnonzero(np.isfinite(positions))
    for start, end in zip(observed, observed[1:]):
        if end - start > 1 and rows[end] - rows[start] <= max_gap_px:
            gap = slice(start + 1, end)
            result[gap] = np.interp(
                rows[gap], rows[[start, end]], positions[[start, end]]
            )
    return result


def detect(bgr, config):
    if bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 2 or bgr.dtype != np.uint8:
        raise ValueError("Expected a BGR8 image of at least 2 by 2 pixels")
    height, width = bgr.shape[:2]
    top = int(config.roi_top * (height - 1))
    bottom = int(config.roi_bottom * (height - 1))
    hsv = cv2.cvtColor(bgr[top:bottom + 1], cv2.COLOR_BGR2HSV)
    yellow = np.zeros((height, width), dtype=np.uint8)
    white = np.zeros_like(yellow)
    yellow[top:bottom + 1] = cv2.inRange(hsv, tuple(config.yellow_lower), tuple(config.yellow_upper))
    white[top:bottom + 1] = cv2.inRange(hsv, tuple(config.white_lower), tuple(config.white_upper))

    rows = np.arange(top, bottom + 1, max(1, round(config.row_step * height)))
    left_observed = np.full(rows.shape, np.nan)
    right_observed = np.full(rows.shape, np.nan)
    min_run_px = max(1, round(config.min_run_width * width))
    for index, row in enumerate(rows):
        yellow_spans = runs(yellow[row], min_run_px)
        white_spans = runs(white[row], min_run_px)
        if yellow_spans:
            # The long yellow run is the inner tape. A second, thinner stripe
            # appears beside it on portions of the simulator track.
            _, inner_edge = max(yellow_spans, key=lambda span: span[1] - span[0])
            left_observed[index] = inner_edge
        if white_spans:
            # The white tape is outside the lane. Start-grid squares and
            # other bright marks inside the lane lie to its left.
            right_observed[index] = white_spans[-1][0]

    max_gap_px = round(config.max_gap * height)
    left = interpolate_short_gaps(rows, left_observed, max_gap_px)
    right = interpolate_short_gaps(rows, right_observed, max_gap_px)
    min_width = config.min_lane_width * width
    max_width = config.max_lane_width * width
    observed_widths = right_observed - left_observed
    observed_pairs = (observed_widths >= min_width) & (observed_widths <= max_width)
    pair_widths = right - left
    usable = np.flatnonzero((pair_widths >= min_width) & (pair_widths <= max_width))

    center = None
    has_yellow = np.isfinite(left_observed).any()
    has_white = np.isfinite(right_observed).any()
    if not has_yellow and not has_white:
        reason = "missing_both"
    elif not has_yellow:
        reason = "missing_yellow"
    elif not has_white:
        reason = "missing_white"
    elif observed_pairs.sum() < config.min_observed_pairs:
        reason = "insufficient_pairs"
    else:
        index = usable[np.argmin(abs(rows[usable] - config.lookahead_y * (height - 1)))]
        center = (float((left[index] + right[index]) / 2), int(rows[index]))
        reason = "ok"
    return Detection(yellow, white, rows, left, right, left_observed, right_observed, center, reason)


def overlay(bgr, detection, config):
    """Draw measurements, interpolated points, and the controller reference."""
    image = bgr.copy()
    height, width = image.shape[:2]
    top = int(config.roi_top * (height - 1))
    bottom = int(config.roi_bottom * (height - 1))
    cv2.rectangle(image, (0, top), (width - 1, bottom), (255, 160, 40), 1)
    for estimates, observations, color in (
        (detection.left, detection.left_observed, (0, 220, 255)),
        (detection.right, detection.right_observed, (255, 255, 255)),
    ):
        for row, x, observed in zip(detection.rows, estimates, observations):
            if np.isfinite(x):
                cv2.circle(image, (round(x), int(row)), 4, color, -1 if np.isfinite(observed) else 1)

    if detection.center is not None:
        x, y = detection.center
        target_x = round(config.target_x * (width - 1))
        cv2.line(image, (round(x), y), (target_x, y), (255, 210, 40), 2)
        cv2.circle(image, (round(x), y), 8, (0, 200, 0), -1)
    else:
        y = round(config.lookahead_y * (height - 1))
    target = (round(config.target_x * (width - 1)), y)
    cv2.drawMarker(image, target, (255, 160, 40), cv2.MARKER_CROSS, 22, 2)
    color = (90, 235, 90) if detection.center is not None else (100, 130, 255)
    cv2.putText(image, detection.reason, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
    cv2.putText(image, detection.reason, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    return image
