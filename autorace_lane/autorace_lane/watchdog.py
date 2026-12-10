"""Freshness and validity checks for stamped sensor samples."""

from dataclasses import dataclass
import math


# A stamp may lead the node's ROS clock only by normal /clock delivery skew.
# A larger lead is a wrong clock; caching it would block every later sample.
MAX_FUTURE_STAMP_NS = 500_000_000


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


def is_newer_stamp(stamp_ns, latest_ns, now_ns, allow_repeat=False):
    """Accept a sample that is not older than the cached one and not far in the future."""
    if stamp_ns > now_ns + MAX_FUTURE_STAMP_NS:
        return False
    if latest_ns is None:
        return True
    return stamp_ns >= latest_ns if allow_repeat else stamp_ns > latest_ns


def usable_orientation(q):
    """Reject non-finite and non-unit quaternions, such as an all-zero orientation."""
    values = (q.x, q.y, q.z, q.w)
    return all(math.isfinite(v) for v in values) and .8 <= sum(v * v for v in values) <= 1.2
