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


AT_LINE = (.49, 0., 0.)
FLAG = np.array([[1.02, .09], [1.02, .11], [1.02, .13]])
POST = np.array([[1.02, -.23], [1.02, -.235]])


class Gate:
    """A robot at the stop line that gets a frame and a scan every 0.1 s."""

    def __init__(self, mission=None, now=10**9):
        self.mission, self.now = mission or GateFinish(GateFinishConfig()), now
        self.pose = AT_LINE
        assert self.mission.command(self.pose, self.now) == (0., 0., "waiting_gate")

    def see(self, position, points=POST, seconds=1.):
        """Return after how many seconds the robot drives on, or None."""
        for step in range(1, round(seconds * 10) + 1):
            self.now += 100_000_000
            self.mission.observe(None, position, self.pose[0], self.now)
            self.mission.observe_arm(points, self.now)
            self.mission.command(self.pose, self.now)
            if self.mission.stage != "waiting_gate":
                return step / 10
        return None


def test_drives_on_soon_after_the_flag_goes_up():
    gate = Gate()
    assert gate.see("closed", FLAG, 4.) is None
    assert gate.see("open") == pytest.approx(.5, abs=.11)
    assert gate.mission.command(AT_LINE, gate.now)[0] > 0


def test_one_closed_frame_begins_the_confirmation_again():
    gate = Gate()
    gate.see("closed", seconds=2.)
    for _ in range(5):
        assert gate.see("open", seconds=.3) is None
        assert gate.see("closed", seconds=.1) is None


@pytest.mark.parametrize("camera", ["open", None])
def test_flag_in_the_scan_overrules_the_camera(camera):
    gate = Gate()
    assert gate.see(camera, FLAG, 19.5) is None


def test_something_else_in_the_scan_does_not_hold_the_robot_for_good():
    gate = Gate()
    assert gate.see("open", FLAG, 30.) == pytest.approx(20., abs=.2)
    assert gate.see("open", FLAG, .5) == .1  # and it does not turn the robot back


@pytest.mark.parametrize("camera, scan", [(None, FLAG), ("closed", POST)])
def test_arm_that_one_sensor_still_sees_holds_the_robot(camera, scan):
    gate = Gate()
    gate.see("closed", FLAG, 4.)
    assert gate.see(camera, scan, 60.) is None


@pytest.mark.parametrize("approach, then, seconds", [
    ("closed", None, None),  # the arm may be there still, out of the picture
    ("closed", "open", 1.),
    (None, None, 12.),
])
def test_arm_seen_only_on_the_way_to_the_line_is_not_forgotten(approach, then, seconds):
    mission, now = GateFinish(GateFinishConfig()), 10**9
    for x in np.arange(.10, .48, .02):
        now += 100_000_000
        mission.observe(None, approach, x, now)
        assert mission.command((x, 0., 0.), now)[0] > 0
    gate = Gate(mission, now)
    waited = gate.see(then, POST, 60.)
    assert waited is None if seconds is None else waited == pytest.approx(seconds, abs=.2)


def test_time_alone_never_sends_the_robot_under_the_arm():
    # The only sensor that has seen the lowered arm still sees it...
    assert Gate().see(None, FLAG, 90.) is None
    gate = Gate()
    gate.mission.observe = lambda *_: None
    assert gate.see("closed", FLAG, 90.) is None
    # ...or is lost.
    gate = Gate()
    gate.see("closed", POST, 4.)
    gate.mission.observe = lambda *_: None
    assert gate.see("closed", POST, 90.) is None


def test_dead_camera_leaves_the_decision_to_the_lidar():
    gate = Gate()
    gate.see("closed", FLAG, 2.)
    gate.mission.observe = lambda *_: None
    assert gate.see("closed", FLAG, 4.) is None
    assert gate.see("closed", POST, 10.) == pytest.approx(3., abs=.2)
    gate = Gate()
    gate.mission.observe = lambda *_: None
    assert gate.see("closed", POST, 30.) == pytest.approx(12., abs=.2)


def test_lowered_flag_never_lets_the_robot_go():
    gate = Gate()
    assert gate.see("closed", POST, 60.) is None  # the flag is below the scan plane


def test_flag_that_left_the_lane_unseen_opens_the_gate():
    gate = Gate()
    gate.see("closed", POST, 4.)
    assert gate.see(None, POST, 10.) == pytest.approx(3., abs=.2)


def test_unrecognised_gate_does_not_hold_the_robot_for_good():
    assert Gate().see("open", POST, 30.) == pytest.approx(6., abs=.2)
    assert Gate().see(None, POST, 30.) == pytest.approx(12., abs=.2)


@pytest.mark.parametrize("position, points", [("closed", POST), ("open", FLAG)])
@pytest.mark.parametrize("progress, stops", [(.55, True), (.78, True), (.88, False)])
def test_arm_lowered_again_stops_the_robot_before_it(position, points, progress, stops):
    gate = Gate()
    gate.see("closed", FLAG, 4.)
    gate.see("open")
    mission = gate.mission
    for x in np.arange(.49, progress, .02):
        mission.command((x, 0., 0.), gate.now)
    for _ in range(2):
        gate.now += 100_000_000
        mission.observe(None, position, progress, gate.now)
        mission.observe_arm(points, gate.now)
        speed = mission.command((progress, 0., 0.), gate.now)[0]
    assert (speed == 0., mission.stage == "waiting_gate") == (stops, stops)


@pytest.mark.parametrize("before", ["closed", "open"])
def test_robot_stopped_by_two_false_readings_drives_on(before):
    gate = Gate()
    gate.see(before, POST, 4.)
    assert gate.see("open", POST, 10.) is not None
    for _ in range(2):
        gate.now += 100_000_000
        gate.mission.observe(None, "closed", .55, gate.now)
        gate.mission.command((.55, 0., 0.), gate.now)
    assert gate.mission.stage == "waiting_gate"
    assert gate.see(None, POST, 30.) == pytest.approx(3., abs=.2)


def test_arm_seen_by_the_lidar_alone_must_leave_its_scans():
    gate = Gate()
    assert gate.see(None, FLAG, 5.) is None
    assert gate.see(None, POST, 10.) == pytest.approx(3., abs=.2)


def test_barrier_does_not_matter_on_the_way_back():
    mission = GateFinish(GateFinishConfig())
    mission.stage = "to_finish"
    mission.index = len(mission.route) - 40
    assert not mission.watches_the_arm()


def test_only_a_long_interruption_begins_the_confirmation_again():
    gate = Gate()
    gate.see("closed", FLAG, 2.)
    gate.see("open", seconds=.3)
    gate.now += 500_000_000
    assert gate.see("open", seconds=.3) is None
    gate.now += 200_000_000
    assert gate.see("open", seconds=.2) is not None


def test_red_thing_above_the_road_does_not_hide_the_lowered_flag():
    image = cv2.imread(str(FIXTURES / "closed.png"))
    height, width = image.shape[:2]
    cv2.rectangle(image, (int(.65*width), int(.05*height)), (int(.75*width), int(.15*height)),
                  (20, 20, 230), -1)
    assert gate_position(image) == "closed"


def test_route_is_found_again_from_farther_away():
    mission = GateFinish(GateFinishConfig())
    mission.stage = "to_finish"
    beside = (1.2, .25, 0.)
    assert mission.command(beside, 10**9) == (0., 0., "off_route")
    mission.search_wider()
    assert mission.command(beside, 10**9)[0] > 0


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
        mission.lane.observe(ahead, across / math.cos(real[2]), estimate)
    assert mission.aligned(estimate) == pytest.approx(real, abs=.008)


def test_lane_far_from_the_expected_one_is_ignored():
    config = GateFinishConfig()
    mission = GateFinish(config)
    mission.lane.observe(.35, config.lane_search_m + .02, (0., 0., 0.))
    assert mission.aligned((.2, .01, .1)) == pytest.approx((.2, .01, .1))
