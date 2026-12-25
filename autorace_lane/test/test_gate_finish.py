import itertools
from pathlib import Path
import math

import cv2
import numpy as np
import pytest

from autorace_lane.camera_model import CameraModel
from autorace_lane.gate_finish import (
    GateFinish, GateFinishConfig, final_route, gate_position, stop_line_distance,
    striped_flag_position,
)


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "gate_frames"


@pytest.mark.parametrize("position", ["closed", "open"])
def test_positive_barrier_position_and_transverse_stop_line(position):
    im = cv2.imread(str(FIXTURES / f"{position}.png"))
    assert gate_position(im) == position
    assert striped_flag_position(im) is None  # the flag of the simulator is all red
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
# The arm where it crosses the plane of the lidar, 39 and 22 degrees above the road.
RAISED = np.array([[.84, -.23], [.83, -.21], [.84, -.185]])
HALF_RAISED = np.array([[.83, -.14], [.83, -.11], [.83, -.08]])


class Gate:
    """A robot at the stop line that gets a frame and a scan every 0.1 s."""

    def __init__(self, mission=None, now=10**9):
        self.mission, self.now = mission or GateFinish(GateFinishConfig()), now
        self.pose = AT_LINE
        assert self.mission.command(self.pose, self.now) == (0., 0., "waiting_gate")

    def see(self, position, points=POST, seconds=1., by_stripes=None):
        """Return after how many seconds the robot drives on, or None."""
        for step in range(1, round(seconds * 10) + 1):
            self.now += 100_000_000
            self.mission.observe(None, position, self.pose[0], self.now, by_stripes)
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
    # And it does not turn the robot back.
    assert drive_under_the_arm(gate, lambda x: ("open", FLAG)) == "to_finish"


@pytest.mark.parametrize("scan", [POST, FLAG], ids=["camera", "both"])
def test_only_the_time_in_which_the_sensors_disagree_counts(scan):
    gate = Gate()
    assert gate.see("closed", scan, 25.) is None
    assert gate.see("open", FLAG, 30.) == pytest.approx(20., abs=.2)


@pytest.mark.parametrize("camera, scan", [(None, FLAG), ("closed", POST)])
def test_arm_that_one_sensor_still_sees_holds_the_robot(camera, scan):
    gate = Gate()
    gate.see("closed", FLAG, 4.)
    assert gate.see(camera, scan, 60.) is None


@pytest.mark.parametrize("approach, scan, then, seconds", [
    ("closed", POST, None, None),  # the arm may be there still, out of the picture
    ("closed", POST, "open", 1.),
    (None, FLAG, None, 3.),  # the place in the scan does not depend on that of the robot
    (None, POST, None, 12.),
])
def test_arm_seen_only_on_the_way_to_the_line_is_not_forgotten(approach, scan, then, seconds):
    mission, now = GateFinish(GateFinishConfig()), 10**9
    for x in np.arange(.10, .48, .02):
        now += 100_000_000
        mission.observe(.621 - x, approach, x, now)
        mission.observe_arm(scan, now)
        assert mission.command((x, 0., 0.), now)[0] > 0
    gate = Gate(mission, now + 50_000_000)
    for late in (150_000_000, 80_000_000, 10_000_000):  # taken before the stop, come after it
        mission.observe(None, approach, .49, gate.now - late)
    waited = gate.see(then, POST, 60.)
    assert waited is None if seconds is None else waited == pytest.approx(seconds, abs=.25)


def test_only_what_is_seen_from_the_line_shows_that_the_arm_has_gone():
    mission, now = GateFinish(GateFinishConfig()), 10**9
    for number in range(60):
        x, now = .10 + .006 * number, now + 100_000_000
        mission.observe(.621 - x, None, x, now)
        mission.observe_arm(FLAG if number < 20 else POST, now)
        mission.command((x, 0., 0.), now)
    assert mission.arm_seen
    gate = Gate(mission, now)
    mission.observe_arm(POST, now - 900_000_000)  # a scan that comes late
    assert gate.see(None, POST, 10.) == pytest.approx(3.1, abs=.2)


@pytest.mark.parametrize("before, after, seconds", [
    (None, None, 12.), ("closed", "open", 2.), ("closed", None, 3.),
])
def test_slow_camera_does_not_hold_the_robot_for_good(before, after, seconds):
    gate = Gate()

    def wait(position, limit):
        for step in range(1, limit * 10 + 1):
            gate.now += 100_000_000
            if step % 10 == 0:
                gate.mission.observe(None, position, .49, gate.now)
            gate.mission.observe_arm(POST, gate.now)
            gate.mission.command(AT_LINE, gate.now)
            if gate.mission.stage != "waiting_gate":
                return step / 10
        return None

    if before:
        assert wait(before, 5) is None
    assert wait(after, 40) == pytest.approx(seconds, abs=1.1)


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


def test_something_red_behind_the_lane_does_not_hold_the_robot_for_good():
    assert Gate().see("both", POST, 60.) is None  # it may be the flag, below the scan plane
    gate = Gate()
    assert gate.see("closed", FLAG, 4.) is None
    assert gate.see("both", FLAG, 30.) is None
    for _ in range(20):  # the red thing at the post comes and goes, the one in the lane stays
        assert gate.see("both", POST, .3) is None
        assert gate.see("closed", POST, .1) is None
    assert gate.see("both", POST, 30.) == pytest.approx(20., abs=.2)
    # It does not stop the robot again behind the line, but the arm in the scan does.
    for points, stage in ((POST, "to_finish"), (FLAG, "waiting_gate")):
        for _ in range(3):
            gate.see("closed", points, .1)
        assert gate.mission.stage == stage


def test_flag_recognised_in_every_other_frame_holds_the_robot():
    gate = Gate()
    for _ in range(300):
        assert gate.see("closed", POST, .1) is None
        assert gate.see(None, POST, .1) is None


@pytest.mark.parametrize("still_seen", [("closed", POST), (None, FLAG)], ids=["camera", "lidar"])
def test_sensor_that_misses_the_arm_once_does_not_open_the_gate(still_seen):
    """The other sensor has lost the lowered arm long ago."""
    gate = Gate()
    gate.see("closed", FLAG, 1.)
    for _ in range(10):
        assert gate.see(*still_seen, 4.) is None
        assert gate.see(None, POST, .1) is None
        assert gate.see(*still_seen, .1) is None
        assert gate.see(None, POST, 2.8) is None
    assert gate.see(*still_seen, .1) is None
    assert gate.see(None, POST, 10.) == pytest.approx(3., abs=.2)


def test_arm_in_two_scans_is_not_forgotten_at_the_next_one():
    gate = Gate()
    gate.see("closed", POST, 4.)
    assert gate.see(None, POST, 2.8) is None
    assert gate.see(None, FLAG, .2) is None
    assert gate.see(None, POST, 10.) == pytest.approx(3., abs=.2)


def test_lidar_that_misses_the_arm_in_every_third_scan_holds_the_robot():
    gate = Gate()
    for _ in range(100):
        assert gate.see(None, FLAG, .2) is None
        assert gate.see(None, POST, .1) is None
    assert gate.see("open") == pytest.approx(.5, abs=.11)


# What the camera saw of the lowered arm on the real track on 24 December 2026, in seconds. Most
# of the time there was something red at the post too.
REAL_LOWERED_ARM = [("both", 3.5), ("closed", .2), ("both", .6), ("closed", .1), ("both", 6.1),
                    ("closed", 1.5), ("both", .2), ("closed", .5)]


@pytest.mark.parametrize("lidar_sees", [0., 1., 4., 99.])
def test_red_thing_at_the_post_of_the_lowered_arm_is_not_the_raised_flag(lidar_sees):
    gate, begin = Gate(), 10**9
    gate.see("both", FLAG, .5)
    for _ in range(3):
        for position, seconds in REAL_LOWERED_ARM:
            for _ in range(round(seconds * 10)):
                sees = (gate.now - begin) / 1e9 < lidar_sees
                assert gate.see(position, FLAG if sees else POST, .1) is None
    assert gate.see("open", POST) == pytest.approx(.5, abs=.11)


def test_single_points_in_the_place_of_the_arm_do_not_hold_the_robot_for_good():
    gate = Gate()
    for _ in range(10):
        assert gate.see(None, FLAG, .1) is None
        assert gate.see(None, POST, 1.) is None
    assert gate.see(None, POST, 2.) is not None


def test_rare_false_readings_do_not_hold_the_robot_for_good():
    gate = Gate()
    for _ in range(4):
        assert gate.see(None, POST, 2.9) is None
        assert gate.see("closed", POST, .1) is None
    assert gate.see(None, POST, 10.) == pytest.approx(3., abs=.2)


def test_flag_that_left_the_lane_unseen_opens_the_gate():
    gate = Gate()
    gate.see("closed", POST, 4.)
    assert gate.see(None, POST, 10.) == pytest.approx(3., abs=.2)


def test_unrecognised_gate_does_not_hold_the_robot_for_good():
    assert Gate().see("open", POST, 30.) == pytest.approx(6., abs=.2)
    assert Gate().see(None, POST, 30.) == pytest.approx(12., abs=.2)


@pytest.mark.parametrize("position, points", [("closed", POST), ("open", FLAG)])
@pytest.mark.parametrize("progress, stops", [(.55, True), (.78, True), (.88, False)])
def test_arm_lowered_again_sends_the_robot_back_from_it(position, points, progress, stops):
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
    assert (speed < 0, mission.stage == "backing_up") == (stops, stops)


@pytest.mark.parametrize("before, at_the_line, seconds", [
    ("closed", "closed", None), ("closed", "open", .8), ("closed", None, 3.), ("open", None, 12.),
])
def test_robot_decides_again_at_the_line_if_the_arm_came_back(before, at_the_line, seconds):
    gate = Gate()
    gate.see(before, POST, 4.)
    assert gate.see("open", POST, 10.) is not None
    mission, pose = gate.mission, np.array([.80, .03, .10])
    mission.command(pose, gate.now)
    for number in range(400):  # the camera sees the arm twice, from nearer it sees nothing
        gate.now += 50_000_000
        mission.observe(None, "closed" if number < 2 else None, pose[0], gate.now)
        speed, turn, status = mission.command(pose, gate.now)
        if mission.stage == "waiting_gate":
            break
        assert (speed < 0, status) == (True, "backing_up") if number else speed > 0
        pose += np.array([speed * math.cos(pose[2]), speed * math.sin(pose[2]), turn]) * .05
    assert pose == pytest.approx([.49, 0., 0.], abs=.04)
    gate.pose = tuple(pose)
    waited = gate.see(at_the_line, POST, 40.)
    assert waited is None if seconds is None else waited == pytest.approx(seconds, abs=.2)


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
    gate.now += 1_300_000_000
    assert gate.see("open", seconds=.3) is None
    gate.now += 200_000_000
    assert gate.see("open", seconds=.2) is not None


def test_red_thing_above_the_road_does_not_hide_the_lowered_flag():
    image = cv2.imread(str(FIXTURES / "closed.png"))
    height, width = image.shape[:2]
    cv2.rectangle(image, (int(.65*width), int(.05*height)), (int(.75*width), int(.15*height)),
                  (20, 20, 230), -1)
    assert gate_position(image) == "both"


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


def drive_under_the_arm(gate, sees):
    """From the line until the robot has passed the arm or is back at the line.

    sees(x) gives what the camera and the lidar see from there.
    """
    mission, x = gate.mission, gate.pose[0]
    while mission.stage != "waiting_gate" and mission.watches_the_arm():
        gate.now += 100_000_000
        position, points = sees(x)
        mission.observe(None, position, x, gate.now)
        mission.observe_arm(points, gate.now)
        x += .1 * mission.command((x, 0., 0.), gate.now)[0]
    return mission.stage


@pytest.mark.parametrize("before, at_the_line, nearer, last_wait", [
    ((("closed", FLAG),), ("open", POST), ("closed", POST), 3.),
    ((("closed", FLAG),), ("open", POST), ("both", POST), 3.),
    ((("closed", FLAG),), ("open", POST), ("open", FLAG), 1.),
])
def test_sensor_that_is_mistaken_near_the_arm_turns_the_robot_back_only_twice(
        before, at_the_line, nearer, last_wait):
    gate = Gate()
    for reading in before:
        gate.see(*reading, 4.)
    for number in range(3):
        waited = gate.see(*at_the_line, 20.)
        assert waited == pytest.approx(last_wait, abs=.3) if number == 2 else waited < 1.
        stage = drive_under_the_arm(gate, lambda x: nearer if x > .60 else at_the_line)
        assert stage == ("to_finish" if number == 2 else "waiting_gate")


@pytest.mark.parametrize("scan_from", [.49, .60], ids=["from the line only", "on the way"])
def test_arm_that_both_sensors_see_turns_the_robot_back_every_time(scan_from):
    gate = Gate()
    gate.see("closed", FLAG, 4.)
    for _ in range(5):
        assert gate.see("open", POST, 20.) is not None
        assert drive_under_the_arm(gate, lambda x: (
            ("closed" if x > .60 else None), FLAG if x > scan_from > .50 else POST,
        )) == "waiting_gate"
        assert gate.see("closed", FLAG, 1.) is None
    assert not gate.mission.doubted
    assert gate.see("open", POST, 20.) is not None
    assert drive_under_the_arm(gate, lambda x: ("open", POST)) == "to_finish"


@pytest.mark.parametrize("at_the_line", ["open", None])  # is the raised flag recognised?
def test_camera_is_trusted_every_time_if_the_lidar_never_sees_the_arm(at_the_line):
    gate = Gate()
    gate.see("closed", POST, 4.)
    for number in range(6):
        waited = gate.see(at_the_line, POST, 20.)
        assert waited == pytest.approx(12. if number > 1 else 3. if at_the_line is None else .5,
                                       abs=.4)
        assert drive_under_the_arm(
            gate, lambda x: ("closed" if x > .60 else at_the_line, POST)) == "waiting_gate"


@pytest.mark.parametrize("sees", [
    lambda number: ("closed" if number % 2 else None, POST),
    lambda number: ("open", FLAG if number % 2 else POST),
], ids=["camera", "lidar"])
def test_arm_recognised_in_every_other_reading_turns_the_robot_back(sees):
    gate, number = Gate(), itertools.count()
    gate.see("closed", FLAG, 4.)
    assert gate.see("open", POST, 20.) is not None
    assert drive_under_the_arm(gate, lambda x: (
        sees(next(number)) if x > .60 else ("open", POST))) == "waiting_gate"


def test_single_false_readings_do_not_turn_the_robot_back():
    gate, number = Gate(), itertools.count()
    gate.see("closed", FLAG, 4.)
    assert gate.see("open", POST, 20.) is not None
    assert drive_under_the_arm(gate, lambda x: [
        ("closed", POST), ("open", POST), ("open", FLAG), ("open", POST)
    ][next(number) % 4]) == "to_finish"


def test_camera_that_died_with_the_arm_in_sight_does_not_turn_the_robot_back():
    gate = Gate()
    gate.see("closed", FLAG, 4.)
    mission = gate.mission
    while mission.stage == "waiting_gate":
        gate.now += 100_000_000
        mission.observe_arm(POST, gate.now)
        mission.command(AT_LINE, gate.now)
    assert mission.released_by == "the lidar no longer sees the arm"
    assert mission.command((.52, 0., 0.), gate.now)[0] > 0


@pytest.mark.parametrize("red", ["closed", "both"])
def test_red_thing_without_stripes_does_not_hold_the_robot_at_a_striped_flag(red):
    gate = Gate()
    assert gate.see("closed", FLAG, 5., by_stripes="closed") is None
    assert gate.see(red, RAISED, 5., by_stripes="open") == pytest.approx(.5, abs=.1)
    # The raised flag may be out of the picture. Then the lidar decides.
    gate = Gate()
    gate.see("closed", FLAG, 5., by_stripes="closed")
    assert gate.see(red, RAISED, 10., by_stripes=None) == pytest.approx(3.1, abs=.2)


def test_red_thing_holds_the_robot_until_the_flag_has_shown_its_stripes():
    gate = Gate()
    gate.see("closed", FLAG, 5., by_stripes=None)
    gate.see("closed", FLAG, .2, by_stripes="closed")  # two frames may be false
    assert gate.see("closed", RAISED, 15., by_stripes=None) is None


def test_arm_raised_before_the_robot_came_opens_the_gate_beside_a_red_thing():
    assert Gate().see("closed", RAISED, 20., by_stripes="open") == pytest.approx(1.5, abs=.2)


def test_arm_raised_too_low_holds_the_robot_until_it_goes_higher():
    # The top of the lidar would pass 1-2 cm below it.
    gate = Gate()
    gate.see("closed", FLAG, 5., by_stripes="closed")
    assert gate.see("both", HALF_RAISED, 12., by_stripes="open") is None
    assert gate.see("both", RAISED, 5., by_stripes="open") == pytest.approx(.1, abs=.1)


@pytest.mark.parametrize("by_stripes, stops", [("closed", True), (None, False)])
def test_on_the_way_to_the_arm_only_the_striped_flag_turns_the_robot_back(by_stripes, stops):
    gate = Gate()
    gate.see("closed", FLAG, 4., by_stripes="closed")
    gate.see("open", RAISED, by_stripes="open")
    assert gate.mission.stage == "to_finish"
    for _ in range(3):  # a hand of the judge is red too
        gate.now += 100_000_000
        gate.mission.observe(None, "both", .55, gate.now, by_stripes)
        gate.mission.command((.55, 0., 0.), gate.now)
    assert (gate.mission.stage == "backing_up") == stops


def test_red_and_white_thing_seen_for_a_moment_is_not_the_flag():
    gate = Gate()
    for by_stripes in ("closed", None) * 10:
        gate.see("closed", POST, .1, by_stripes)
    assert not gate.mission.flag_is_striped
