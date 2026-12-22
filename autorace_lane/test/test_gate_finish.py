from pathlib import Path
import math

import cv2
import numpy as np
import pytest

from autorace_lane.camera_model import CameraModel
from autorace_lane.gate_finish import (
    GateFinish, GateFinishConfig, final_route, gate_position, stop_line_distance,
)


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "gate_frames"


@pytest.mark.parametrize("position", ["closed", "open"])
def test_positive_barrier_position_and_transverse_stop_line(position):
    im = cv2.imread(str(FIXTURES / f"{position}.png"))
    assert gate_position(im) == position
    assert stop_line_distance(im) == pytest.approx(.14, abs=.02)
    assert gate_position(np.zeros_like(im)) is None
    assert stop_line_distance(np.zeros_like(im)) is None


def test_word_painted_before_the_line_is_not_the_line():
    # The top strokes of the word are 13 cm away, the line is 26.5 cm away.
    im = cv2.imread(str(FIXTURES / "word.png"))
    assert stop_line_distance(im) == pytest.approx(.265, abs=.015)


def test_stop_line_distance_follows_the_camera_model():
    im = cv2.imread(str(FIXTURES / "closed.png"))
    default = stop_line_distance(im)
    assert stop_line_distance(im, CameraModel()) == default
    # A camera mounted higher sees the same image row farther away.
    assert stop_line_distance(im, CameraModel(height_m=.123)) > default + .01


def test_waits_for_three_confirmed_open_frames_after_closed():
    mission = GateFinish(GateFinishConfig())
    for i in range(3):
        mission.observe(.135, "closed", .49, i * 90_000_000)
    assert mission.command((.49, 0., 0.), 1_000_000_000) == (0., 0., "waiting_gate")
    for stamp in (1_600_000_000, 1_700_000_000, 1_800_000_000):
        mission.observe(.135, "open", .49, stamp)
    mission.command((.49, 0., 0.), 1_810_000_000)
    assert mission.stage == "waiting_gate"
    mission.observe(.135, "closed", .49, 1_850_000_000)
    mission.observe(.135, "open", .49, 1_900_000_000)
    mission.observe(.135, None, .49, 2_000_000_000)
    mission.observe(.135, "open", .49, 2_100_000_000)
    mission.observe(.135, "open", .49, 2_200_000_000)
    mission.command((.49, 0., 0.), 2_220_000_000)
    assert mission.stage == "waiting_gate"
    mission.observe(.135, "open", .49, 2_300_000_000)
    assert mission.command((.49, 0., 0.), 2_310_000_000) == (0., 0., "waiting_gate")
    assert mission.stage == "to_finish"
    assert mission.command((.49, 0., 0.), 2_320_000_000)[0] > 0


def test_final_turn_returns_in_opposite_heading_and_passes_the_checker():
    config = GateFinishConfig()
    path = final_route(config)
    assert np.all(np.diff(path[:, 4]) > 0)
    assert path[-1, :3] == pytest.approx((1.05, .835, math.pi))


def seen_line(mission, progress, distance):
    """Three frames with the stop line at the same distance, as the robot drives up."""
    for stamp in range(3):
        mission.observe(distance, "closed", progress, stamp * 90_000_000)


@pytest.mark.parametrize("error", [0., .10, -.10])
def test_stop_line_corrects_the_progress(error):
    config = GateFinishConfig()
    mission = GateFinish(config)
    real = .30
    seen_line(mission, real + error, config.stop_line_m - real)
    assert mission.aligned((real + error, 0., 0.)) == pytest.approx((real, 0., 0.))
    # The robot stops at the same distance from the real line.
    stop = config.stop_line_m - config.stop_standoff_m
    assert mission.command((stop - .02 + error, 0., 0.), 10**9)[0] > 0
    assert mission.command((stop + error, 0., 0.), 2*10**9) == (0., 0., "waiting_gate")


def test_line_in_another_place_is_not_the_stop_line():
    config = GateFinishConfig()
    mission = GateFinish(config)
    seen_line(mission, .30, config.stop_line_m - .30 + config.stop_line_search_m + .02)
    assert not mission.line_seen
    assert mission.shift == 0.


@pytest.mark.parametrize("offset, turn", [(0., 0.), (.06, .035), (-.08, -.03)])
def test_lane_middle_corrects_the_axis(offset, turn):
    """The estimate is moved sideways and turned; the camera still sees the real lane."""
    mission = GateFinish(GateFinishConfig())
    cosine, sine = math.cos(turn), math.sin(turn)
    for progress in np.arange(0., .48, .01):
        real = (progress, .01, .02)
        ahead, across = .35, -real[1] - .35*math.sin(real[2])
        estimate = (cosine*real[0] - sine*real[1], sine*real[0] + cosine*real[1] + offset,
                    real[2] + turn)
        mission.observe_lane(ahead, across / math.cos(real[2]), estimate)
    assert mission.aligned(estimate) == pytest.approx(real, abs=.008)


def test_lane_far_from_the_expected_one_is_ignored():
    config = GateFinishConfig()
    mission = GateFinish(config)
    mission.observe_lane(.35, config.lane_search_m + .02, (0., 0., 0.))
    assert mission.axis == (0., 0.)
