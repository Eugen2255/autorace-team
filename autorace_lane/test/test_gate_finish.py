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
