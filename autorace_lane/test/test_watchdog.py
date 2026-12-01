import pytest

from autorace_lane.watchdog import LaneSample, lane_stop_reason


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
