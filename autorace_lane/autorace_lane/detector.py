"""Estimate the lane center from paired yellow and white boundaries."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .camera_model import CAMERA_PARAMETERS, CameraModel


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
    projected_tape_tracking: bool = False
    max_tape_run_width: float = 0.12
    camera_height_m: float = 0.103
    camera_forward_m: float = 0.065
    camera_lateral_m: float = 0.0
    camera_pitch_rad: float = 0.20
    camera_focal_width_ratio: float = 0.318535
    single_tape_timeout_s: float = 0.0
    yellow_lower: tuple[int, int, int] = (18, 115, 120)
    yellow_upper: tuple[int, int, int] = (42, 255, 255)
    white_lower: tuple[int, int, int] = (0, 0, 232)
    white_upper: tuple[int, int, int] = (179, 35, 255)
    # On a real track the light changes from place to place. A tape must be at least this share as
    # bright as the brightest twentieth of the strip, and not less bright than the limits above.
    tape_brightness_share: float = 0.0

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
        if self.projected_tape_tracking and not self.min_run_width < self.max_tape_run_width <= 1:
            raise ValueError("Invalid maximum tape run width")
        if not all(math.isfinite(value) and value > 0 for value in (
            self.camera_height_m, self.camera_forward_m,
            self.camera_pitch_rad, self.camera_focal_width_ratio,
        )) or self.camera_pitch_rad >= math.pi / 2 or not math.isfinite(self.camera_lateral_m):
            raise ValueError("Invalid ground-projection parameters")
        if not math.isfinite(self.single_tape_timeout_s) or self.single_tape_timeout_s < 0:
            raise ValueError("Invalid single-tape timeout")
        if not 0 <= self.tape_brightness_share < 1:
            raise ValueError("tape_brightness_share must be within [0, 1)")
        for lower, upper in (
            (self.yellow_lower, self.yellow_upper),
            (self.white_lower, self.white_upper),
        ):
            if len(lower) != 3 or len(upper) != 3 or not all(
                0 <= lo <= hi <= limit
                for lo, hi, limit in zip(lower, upper, (179, 255, 255))
            ):
                raise ValueError("Invalid OpenCV HSV bounds")

    @property
    def camera(self):
        return CameraModel(**{field: getattr(self, name)
                              for name, field in CAMERA_PARAMETERS.items()})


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
    half_width_m: float | None = None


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


def track_paired_tapes(rows, yellow, white, config, min_run_px, camera_pitch):
    """Choose a row sequence that follows both longitudinal tape edges."""
    width = yellow.shape[1]
    height = yellow.shape[0]
    min_width = config.min_lane_width * width
    max_width = config.max_lane_width * width
    max_span = config.max_tape_run_width * width
    gap = max(round(config.max_gap * height), rows[1] - rows[0])
    tracks = []
    best = None
    focal = width * config.camera_focal_width_ratio
    sine, cosine = np.sin(camera_pitch), np.cos(camera_pitch)
    for index, row in enumerate(rows):
        current = []
        vertical = (row - height / 2) / focal
        down = sine + vertical * cosine
        if down <= 0:
            tracks.append(current)
            continue
        metres_per_pixel = config.camera_height_m / (focal * down)
        left_edges = [
            end for start, end in runs(yellow[row], min_run_px) if end - start + 1 <= max_span
        ]
        right_edges = [
            start for start, end in runs(white[row], min_run_px) if end - start + 1 <= max_span
        ]
        for left in left_edges:
            for right in right_edges:
                if not (min_width <= right - left <= max_width
                        and .38 <= (right - left) * metres_per_pixel <= 1.04):
                    continue
                # Prefer long tracks, with a small cost for sudden edge movement.
                score, previous = 1.0, None
                for earlier in range(index - 1, -1, -1):
                    dy = row - rows[earlier]
                    if dy > gap:
                        break
                    for point in tracks[earlier]:
                        dl = abs(left - point[1])
                        dr = abs(right - point[2])
                        if max(dl, dr) > 3.65 * dy + 4:
                            continue
                        candidate = point[0] + 1.0 - 0.15 * (dl + dr) / (dy + 2)
                        if candidate > score:
                            score, previous = candidate, point
                point = (score, left, right, index, previous)
                current.append(point)
                if best is None or score > best[0]:
                    best = point
        tracks.append(current)

    left = np.full(rows.shape, np.nan)
    right = np.full(rows.shape, np.nan)
    while best is not None:
        _, x_left, x_right, index, best = best
        left[index] = x_left
        right[index] = x_right
    return left, right


def follow_visible_tape(rows, yellow, white, config, camera_pitch, half_width):
    """Estimate the centre from a visible, geometrically coherent edge."""
    height, width = yellow.shape
    focal = width * config.camera_focal_width_ratio
    sine, cosine = np.sin(camera_pitch), np.cos(camera_pitch)
    vertical = (rows - height / 2) / focal
    down = sine + vertical * cosine
    depth = config.camera_height_m / np.maximum(down, .01)
    forward = config.camera_forward_m + depth * (cosine - vertical * sine)
    candidates = []
    for mask, side in ((white, -1), (yellow, 1)):
        samples = []
        for i in np.flatnonzero((forward >= .19) & (forward <= .66) & (down > 0)):
            row = rows[i]
            for start, end in runs(mask[row], max(2, round(config.min_run_width * width))):
                if end - start >= min(.09 * focal / depth[i], config.max_tape_run_width * width):
                    continue
                column = start if side < 0 else end
                lateral = -(column - width / 2) * depth[i] / focal
                if .10 < side * lateral < .50:
                    samples.append((i, column, forward[i], lateral))
        if len(samples) < 6:
            continue
        samples = np.array(samples)
        best = None
        # Fit hypotheses from separated points so occasional bright marks
        # do not pull the projection away from the longitudinal tape.
        for a, p in enumerate(samples[:-1]):
            for q in samples[a+1:]:
                if not .09 <= abs(p[2] - q[2]) <= .33:
                    continue
                slope = (p[3] - q[3]) / (p[2] - q[2])
                if abs(slope) > 1.35:
                    continue
                residual = abs(samples[:, 3] - (p[3] + slope * (samples[:, 2] - p[2])))
                support = np.flatnonzero(residual < .025)
                if len(support) < 6:
                    continue
                _, first = np.unique(samples[support, 0], return_index=True)
                inliers = samples[support[first]]
                span = np.ptp(inliers[:, 2])
                if len(inliers) < 6 or span < .115:
                    continue
                score = len(inliers) + 4 * span - 20 * np.mean(residual[support[first]])
                if best is None or score > best[0]:
                    best = (score, inliers)
        if best is None:
            continue
        score, inliers = best
        target = config.camera_forward_m + .275
        x, y = inliers[:, 2:].T
        if not x.min() - .04 <= target <= x.max() + .04:
            continue
        slope, intercept = np.polyfit(x, y, 1)
        centre = slope * target + intercept - side * half_width * np.hypot(1., slope)
        if abs(centre) > .21:
            continue
        forward_from_camera = target - config.camera_forward_m
        target_depth = forward_from_camera * cosine + config.camera_height_m * sine
        target_vertical = (
            config.camera_height_m * cosine - forward_from_camera * sine
        ) / target_depth
        point = (width / 2 - centre * focal / target_depth,
                 int(round(height / 2 + target_vertical * focal)))
        candidates.append((score, side, point, inliers))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])


def tape_masks(hsv, config):
    """Masks of the yellow and of the white tape in the strip of the road."""
    brightest = np.percentile(hsv[::2, ::4, 2], 95)
    least = int(config.tape_brightness_share * brightest)
    return [cv2.inRange(hsv, (hue, saturation, max(value, least)), tuple(upper))
            for (hue, saturation, value), upper in ((config.yellow_lower, config.yellow_upper),
                                                    (config.white_lower, config.white_upper))]


def detect(bgr, config, pitch=0.0, prior_half_width=None):
    if bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 2 or bgr.dtype != np.uint8:
        raise ValueError("Expected a BGR8 image of at least 2 by 2 pixels")
    height, width = bgr.shape[:2]
    top = int(config.roi_top * (height - 1))
    bottom = int(config.roi_bottom * (height - 1))
    hsv = cv2.cvtColor(bgr[top:bottom + 1], cv2.COLOR_BGR2HSV)
    yellow = np.zeros((height, width), dtype=np.uint8)
    white = np.zeros_like(yellow)
    yellow[top:bottom + 1], white[top:bottom + 1] = tape_masks(hsv, config)

    rows = np.arange(top, bottom + 1, max(1, round(config.row_step * height)))
    left_observed = np.full(rows.shape, np.nan)
    right_observed = np.full(rows.shape, np.nan)
    min_run_px = max(1, round(config.min_run_width * width))
    camera_pitch = max(.04, config.camera_pitch_rad + pitch)
    if config.projected_tape_tracking and len(rows) > 1:
        left_observed, right_observed = track_paired_tapes(
            rows, yellow, white, config, min_run_px, camera_pitch
        )
    else:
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

    center = half_width = None
    if config.projected_tape_tracking:
        # Paired tracking records no edge without a pair, so check each tape alone.
        has_yellow = any(runs(yellow[row], min_run_px) for row in rows)
        has_white = any(runs(white[row], min_run_px) for row in rows)
    else:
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
        target_y = config.lookahead_y * (height - 1)
        if config.projected_tape_tracking:
            target_y -= pitch * width * config.camera_focal_width_ratio
        index = usable[np.argmin(abs(rows[usable] - target_y))]
        center = (float((left[index] + right[index]) / 2), int(rows[index]))
        reason = "ok"
        if config.projected_tape_tracking:
            focal = width * config.camera_focal_width_ratio
            vertical = (rows[index] - height / 2) / focal
            projected = (right[index] - left[index]) * config.camera_height_m
            projected /= focal * (np.sin(camera_pitch) + vertical * np.cos(camera_pitch))
            half_width = float(np.clip(projected / 2, .22, .31))
    if center is None and config.projected_tape_tracking and prior_half_width is not None:
        single = follow_visible_tape(rows, yellow, white, config, camera_pitch, prior_half_width)
        if single is not None:
            _, side, center, inliers = single
            indices = inliers[:, 0].astype(int)
            if side < 0:
                right[indices] = right_observed[indices] = inliers[:, 1]
            else:
                left[indices] = left_observed[indices] = inliers[:, 1]
            reason = "single_white" if side < 0 else "single_yellow"
    return Detection(
        yellow, white, rows, left, right, left_observed, right_observed, center, reason, half_width
    )


def lane_middle(detection, config):
    """The middle of the lane for the controllers: x, y and the number of tapes that show it.

    x and y are fractions of the picture. The place of the camera beside the axis of the robot is
    taken out of x: at 0.5 the middle lies straight ahead of the robot.
    """
    if detection.center is None:
        return math.nan, math.nan, 0.
    height, width = detection.yellow_mask.shape
    x, y = detection.center[0] / (width - 1), detection.center[1] / (height - 1)
    x += .5 - config.camera.axis_at(y, height / width)
    return min(1., max(0., x)), y, 2. if detection.reason == "ok" else 1.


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

    x, y = detection.center or (None, round(config.lookahead_y * (height - 1)))
    beside = config.camera.axis_at(y / (height - 1), height / width) - .5
    target = (round((config.target_x + beside) * (width - 1)), y)
    if x is not None:
        cv2.line(image, (round(x), y), target, (255, 210, 40), 2)
        cv2.circle(image, (round(x), y), 8, (0, 200, 0), -1)
    cv2.drawMarker(image, target, (255, 160, 40), cv2.MARKER_CROSS, 22, 2)
    color = (90, 235, 90) if detection.center is not None else (100, 130, 255)
    cv2.putText(image, detection.reason, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
    cv2.putText(image, detection.reason, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    return image
