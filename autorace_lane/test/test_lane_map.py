import math

import numpy as np
import pytest

from autorace_lane.lane_map import LaneMap, lane_drawing
from autorace_lane.lap_paths import ROADWORKS, connections
from autorace_lane.section_sensors import PlanarPose


def driven(error, until, scale=1., noise=.008, wrong=0):
    """The lane map after a drive over the zigzag, the odometry pose and the true place.

    The odometry frame is the track turned and moved by error, and it measures the way with a
    wrong scale. The camera sees the middle of the lane 35 cm ahead.
    """
    paths = connections()
    lane = np.vstack((paths["bumps"], paths["to_roadworks"]))
    lane = lane[lane[:, 0] >= until] if until < 1. else lane
    random, seen = np.random.default_rng(1), LaneMap()
    cosine, sine = math.cos(error[2]), math.sin(error[2])

    def odometry(x, y, yaw):
        x, y = scale * x, scale * y
        return PlanarPose(0, 0, error[0] + cosine*x - sine*y, error[1] + sine*x + cosine*y,
                          yaw + error[2])

    for k, (x, y, yaw, *_) in enumerate(lane):
        raw = odometry(x, y, yaw)
        seen.drive(raw)
        middle, _ = lane_drawing()
        ahead = np.linalg.norm(middle - (x + .35*math.cos(yaw), y + .35*math.sin(yaw)), axis=1)
        dx, dy = middle[ahead.argmin()] - (x, y)
        beside = random.normal(0, noise) + (.15 if wrong and k % wrong == 0 else 0.)
        seen.observe(math.cos(yaw)*dx + math.sin(yaw)*dy,
                     math.cos(yaw)*dy - math.sin(yaw)*dx + beside, raw, True)
    return seen, raw, lane[-1, :3]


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
    count = len(seen.seen)
    assert 100 < count <= 176
    seen.drive(PlanarPose(0, 0, raw.x - 4., raw.y, raw.yaw))
    assert not seen.seen
