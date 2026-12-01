"""Freshness checks for a stamped lane measurement."""

from dataclasses import dataclass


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
