"""Freshness and validity checks for stamped sensor samples."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LaneSample:
    stamp_ns: int
    received_ns: int
    valid: bool


def lane_stop_reason(sample, ros_now_ns, steady_now_ns, max_age_ns, max_silence_ns):
    if sample is None:
        return "waiting_for_frame"
    if not sample.valid:
        return "lane_lost"
    if sample.stamp_ns <= 0 or sample.stamp_ns > ros_now_ns:
        return "invalid_frame_stamp"
    if ros_now_ns - sample.stamp_ns > max_age_ns:
        return "stale_frame"
    if steady_now_ns - sample.received_ns > max_silence_ns:
        return "camera_silent"
    return None


def is_late_stamp(stamp_ns, latest_ns, now_ns, allow_repeat=False):
    """Whether a sample is older than the cached one and must not replace it.

    A cached stamp ahead of the ROS clock is a clock fault, not a newer sample.
    It stays cached so the stamp checks stop the robot at once, and any later
    sample replaces it, so one bad stamp cannot block the stream.
    """
    if latest_ns is None or latest_ns > now_ns:
        return False
    return stamp_ns < latest_ns if allow_repeat else stamp_ns <= latest_ns


def usable_orientation(q):
    """Reject non-finite and non-unit quaternions, such as an all-zero orientation."""
    values = (q.x, q.y, q.z, q.w)
    return all(math.isfinite(v) for v in values) and .8 <= sum(v * v for v in values) <= 1.2
