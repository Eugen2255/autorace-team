"""The lap speeds must stay within what the route controllers can hold."""

from collections import deque
from dataclasses import replace
import math

import numpy as np
import pytest

from autorace_lane.lap_node import RUNTIME_RPS, SPEED, WIDE_AGAIN_MPS, WIDE_SLALOM
from autorace_lane.lap_paths import PathFollower, connections
from autorace_lane.roadworks import RoadworksConfig, path_at, steering


def drive(start, command, offset, limit=1.):
    """Worst distance from the route for a robot that steers by a pose 0.15 s old."""
    pose, seen, worst = np.array(start, dtype=float), deque(maxlen=4), 0.
    for _ in range(1200):
        seen.append(pose.copy())
        linear, angular = command(seen[0])
        if not linear:
            return worst
        linear = min(linear, limit)
        pose += np.array([linear*math.cos(pose[2]), linear*math.sin(pose[2]), angular]) * .05
        worst = max(worst, offset(pose))
    raise AssertionError("the section does not end")


@pytest.mark.parametrize("limit", [1., .11], ids=["full-speed", "slow-drive"])
@pytest.mark.parametrize("name", ["to_bumps", "to_roadworks", "to_parking", "to_gate"])
def test_robot_keeps_to_the_connection(name, limit):
    path = connections()[name]
    follower = PathFollower(path, SPEED[name])
    ended = []

    def command(pose):
        linear, angular, status = follower.command(pose)
        ended.append(status)
        return linear, angular

    worst = drive(path[0, :3], command,
                  lambda pose: np.linalg.norm(path[:, :2] - pose[:2], axis=1).min(), limit)
    assert ended[-1] == "arrived"
    assert worst < .025


@pytest.mark.parametrize("aside", [-.15, -.08, .08, .15])
@pytest.mark.parametrize("name", ["to_bumps", "to_roadworks", "to_parking", "to_gate"])
def test_connection_ends_for_a_robot_beside_it(name, aside):
    path = connections()[name]
    follower, ended = PathFollower(path, SPEED[name]), []

    def command(pose):
        linear, angular, status = follower.command(pose)
        ended.append(status)
        return linear, angular

    follower.index = max(0, len(path) - 40)
    x, y, yaw = path[follower.index, :3]  # 30 cm are too few to come back to it
    drive((x - aside * math.sin(yaw), y + aside * math.cos(yaw), yaw), command, lambda _: 0.)
    assert ended[-1] == "arrived"


@pytest.mark.parametrize("side", [-1, 1])
def test_robot_keeps_to_the_slalom(side):
    config = RoadworksConfig(speed_mps=SPEED["roadworks"])

    def command(pose):
        if pose[0] >= config.finish_m:
            return 0., 0.
        return config.speed_mps, steering(*pose, side, config)

    worst = drive((0., 0., 0.), command,
                  lambda pose: abs(path_at(pose[0], side, config)[0] - pose[1]))
    assert worst < .010


@pytest.mark.parametrize("wide, speed, turn_limit", [
    ({}, SPEED["roadworks"], .80), (WIDE_SLALOM, WIDE_SLALOM["speed_mps"], .80),
    (WIDE_SLALOM, WIDE_AGAIN_MPS, RUNTIME_RPS),  # so the last try needs no raised limits
])
def test_paths_around_the_blocks_can_be_driven(wide, speed, turn_limit):
    config = replace(RoadworksConfig(), **wide)
    path = np.array([path_at(x, 1, config) for x in np.arange(0., config.finish_m, .005)])
    assert speed * abs(path[:, 2]).max() <= turn_limit
    assert path_at(config.finish_m, 1, config) == pytest.approx((0., 0., 0.))
