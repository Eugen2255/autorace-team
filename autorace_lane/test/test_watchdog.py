import math
from types import SimpleNamespace

import pytest

from autorace_lane.watchdog import (
    MAX_FUTURE_STAMP_NS, LaneSample, is_newer_stamp, lane_stop_reason, usable_orientation,
)


@pytest.mark.parametrize(
    "stamp, latest, allow_repeat, expected",
    [
        (1_000, None, False, True),
        (1_001, 1_000, False, True),
        (1_000, 1_000, False, False),
        (1_000, 1_000, True, True),
        (999, 1_000, True, False),  # a late, older sample keeps the newer one
        (2_000 + MAX_FUTURE_STAMP_NS, None, False, True),  # normal /clock skew
        (2_001 + MAX_FUTURE_STAMP_NS, None, False, False),  # far ahead of the clock
    ],
)
def test_sample_order_and_future_stamps(stamp, latest, allow_repeat, expected):
    assert is_newer_stamp(stamp, latest, 2_000, allow_repeat) == expected


def test_far_future_stamp_cannot_block_later_samples():
    now = 100 * 10**9
    latest = now - 50_000_000
    assert not is_newer_stamp(10_000 * 10**9, latest, now)  # never cached
    assert is_newer_stamp(now + 16_000_000, latest, now + 16_000_000)


@pytest.mark.parametrize(
    "quaternion, expected",
    [
        ((0., 0., 0., 1.), True),
        ((0., 0., math.sqrt(.5), math.sqrt(.5)), True),
        ((0., 0., 0., 0.), False),
        ((0., 0., 0., math.nan), False),
        ((0., 0., 0., 2.), False),
    ],
)
def test_orientation_must_be_a_unit_quaternion(quaternion, expected):
    x, y, z, w = quaternion
    assert usable_orientation(SimpleNamespace(x=x, y=y, z=z, w=w)) == expected


@pytest.mark.parametrize(
    "sample, ros_now, steady_now, expected",
    [
        (None, 2000, 1000, "waiting_for_frame"),
        (LaneSample(1999, 999, False), 2000, 1000, "lane_lost"),
        (LaneSample(0, 999, True), 2000, 1000, "invalid_frame_stamp"),
        (LaneSample(2001, 999, True), 2000, 1000, "invalid_frame_stamp"),
        (LaneSample(1600, 1000, True), 2000, 2000, None),
        (LaneSample(1599, 1000, True), 2000, 2000, "stale_frame"),
        (LaneSample(1999, 1000, True), 2000, 2001, "camera_silent"),
    ],
)
def test_lost_lane_and_clock_timeouts(sample, ros_now, steady_now, expected):
    assert lane_stop_reason(sample, ros_now, steady_now, 400, 1000) == expected
