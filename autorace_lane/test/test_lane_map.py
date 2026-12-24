import math

import numpy as np
import pytest

from autorace_lane.lane_map import LaneMap, lane_drawing
from autorace_lane.lap_paths import GATE, PARKING, ROADWORKS, START, connections
from autorace_lane.roadworks import to_local
from autorace_lane.section_sensors import PlanarPose


def driven(error, until=None, scale=1., noise=.008, wrong=0, sections=("bumps", "to_roadworks")):
    """The lane map after a drive over the sections, the odometry pose and the true place.

    The odometry frame is the track turned and moved by error, and it measures the way with a
    wrong scale. The camera sees the tapes on a line 35 cm ahead, across the robot.
    """
    middle, normal, half = lane_drawing()
    tapes = [middle + side * half[:, None] * normal for side in (1, -1)]
    paths = connections()
    lane = np.vstack([paths[name] for name in sections])
    lane = lane if until is None else lane[lane[:, 0] >= until]
    random, seen = np.random.default_rng(1), LaneMap()
    cosine, sine = math.cos(error[2]), math.sin(error[2])

    def odometry(x, y, yaw):
        x, y = scale * x, scale * y
        return PlanarPose(0, 0, error[0] + cosine*x - sine*y, error[1] + sine*x + cosine*y,
                          yaw + error[2])

    for k, (x, y, yaw, *_) in enumerate(lane):
        raw = odometry(x, y, yaw)
        seen.drive(raw)
        edges = [edge_in_view(tape, side, x, y, yaw) for tape, side in zip(tapes, (1, -1))]
        if None not in edges:
            beside = random.normal(0, noise) + (.15 if wrong and k % wrong == 0 else 0.)
            seen.observe(.35, sum(edges) / 2 + beside, raw, True)
    return seen, raw, lane[-1, :3]


def edge_in_view(tape, side, x, y, yaw):
    """How far to the left the camera sees the tape 35 cm ahead of the robot, or None."""
    ahead, left = to_local(tape, x, y, yaw).T
    crosses = (ahead[:-1] - .35) * (ahead[1:] - .35) <= 0
    seen = left[:-1][crosses & (0 < side * left[:-1]) & (side * left[:-1] < .5)]
    return seen[abs(seen).argmin()] if len(seen) else None


def test_drawing_follows_the_lane_all_the_way_round():
    middle, normal, half = lane_drawing()
    assert half.min() == pytest.approx(.249)  # in the zigzag and in the roadworks
    assert half[0] == half[-1] == pytest.approx(.324)
    beginning = middle[np.abs(middle[:20] - middle[-1]).sum(axis=1).argmin()]
    assert middle[-1] == pytest.approx(beginning, abs=.025)  # round; a point is every 3 cm
    assert np.linalg.norm(normal, axis=1) == pytest.approx(1.)
    assert np.linalg.norm(np.diff(middle, axis=0), axis=1).max() < .031

    def beside(x, y):
        nearest = np.linalg.norm(middle - (x, y), axis=1).argmin()
        return abs((np.array((x, y)) - middle[nearest]) @ normal[nearest])

    for x, y, _ in (START, ROADWORKS, GATE, (0., *PARKING[1:])):
        assert beside(x, y) < .004
    # The path over the bumps was measured on the same track model by itself.
    assert max(beside(x, y) for x, y, *_ in connections()["bumps"][::5]) < .010


def corrected(fix, place):
    return place[0] + fix.dx, place[1] + fix.dy, place[2] + fix.dyaw


@pytest.mark.parametrize("error", [(.11, -.02, -.045), (-.10, .04, .04), (0., 0., 0.)])
@pytest.mark.parametrize("scale", [1., .99, 1.01])
def test_zigzag_tells_the_place_before_the_roadworks(error, scale):
    seen, raw, place = driven(error, until=ROADWORKS[0], scale=scale)
    # The estimate takes the frame of the odometry for the track.
    fix = seen.fix(raw, (raw.x, raw.y, raw.yaw))
    x, y, yaw = corrected(fix, (raw.x, raw.y, raw.yaw))
    assert math.hypot(x - place[0], y - place[1]) < .025
    assert abs(math.remainder(yaw - place[2], math.tau)) < math.radians(1.)


@pytest.mark.parametrize("error", [(.06, -.04, .07), (-.05, .04, -.05)])
def test_way_round_from_the_parking_tells_the_place_before_the_barrier(error):
    seen, raw, place = driven(error, scale=1.01, sections=("to_gate",))
    x, y, yaw = corrected(seen.fix(raw, (raw.x, raw.y, raw.yaw)), (raw.x, raw.y, raw.yaw))
    assert abs(y - place[1]) < .015
    assert abs(x - place[0]) < .04  # along the straight the stop line tells the rest
    assert abs(math.remainder(yaw - place[2], math.tau)) < math.radians(1.)


def test_wrong_middles_do_not_move_the_robot():
    seen, raw, place = driven((.05, -.02, -.02), until=ROADWORKS[0], wrong=8)
    x, y, _ = corrected(seen.fix(raw, (raw.x, raw.y, raw.yaw)), (raw.x, raw.y, raw.yaw))
    assert math.hypot(x - place[0], y - place[1]) < .03


def test_place_stays_when_the_lane_does_not_fit_or_is_hardly_seen():
    seen, raw, _ = driven((0., 0., 0.), until=ROADWORKS[0])
    assert seen.fix(raw, (raw.x - .9, raw.y - .5, raw.yaw + .5)) is None
    assert LaneMap().fix(raw, (raw.x, raw.y, raw.yaw)) is None


def test_far_middles_are_forgotten():
    seen, raw, _ = driven((0., 0., 0.), until=ROADWORKS[0])
    assert 50 < len(seen.seen) <= 176
    seen.drive(PlanarPose(0, 0, raw.x - 4., raw.y, raw.yaw))
    assert not seen.seen
