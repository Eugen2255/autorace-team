import math
from types import SimpleNamespace

import numpy as np
import pytest

from autorace_lane.roadworks import (
    RoadworksConfig, first_block_side, in_the_way, laser_points, obstacle_in_sweep, path_at,
    steering,
)


CONFIG = RoadworksConfig()


@pytest.mark.parametrize("obstacle_side", [-1, 1])
def test_path_crosses_on_free_side_then_returns_to_center(obstacle_side):
    for index in range(3):
        progress = CONFIG.first_block_m + index * CONFIG.block_spacing_m
        lateral, heading, curvature = path_at(progress, obstacle_side, CONFIG)
        assert lateral == pytest.approx(-obstacle_side * (-1)**index * CONFIG.lateral_offset_m)
        assert heading == pytest.approx(0)
        assert curvature == pytest.approx(0)
    assert path_at(CONFIG.finish_m, obstacle_side, CONFIG) == pytest.approx((0., 0., 0.))


@pytest.mark.parametrize("side", [-1, 1])
def test_detects_first_block_from_lidar_points(side):
    obstacle = np.column_stack((np.linspace(.37, .45, 20), side * np.linspace(.10, .25, 20)))
    other_block = np.column_stack((np.full(10, .91), np.full(10, -side * .15)))
    assert first_block_side(np.vstack((obstacle, other_block)), CONFIG) == side
    assert first_block_side(np.vstack((obstacle, obstacle * [1, -1])), CONFIG) is None
    assert first_block_side(np.vstack((obstacle, np.tile([.40, .01], (3, 1)))), CONFIG) is None


def test_laser_mount_preserves_translation_and_heading():
    scan = SimpleNamespace(
        angle_min=-math.pi, angle_increment=math.pi / 2, range_min=.05, range_max=12.,
        ranges=[.53, math.inf, 1.0, math.inf],
    )
    hits = laser_points(scan, -.13, 0., math.pi)
    assert hits == pytest.approx(np.array([[.40, 0.], [-1.13, 0.]]))
    scan.ranges[0] = -math.inf
    assert laser_points(scan, -.13, 0., math.pi) is None


def test_blind_sector_cannot_clear_the_sweep():
    rays = 720
    ranges = [math.inf] * rays
    scan = SimpleNamespace(
        angle_min=-math.pi, angle_increment=2 * math.pi / rays, range_min=.05, range_max=12.,
        ranges=ranges,
    )
    for i in range(300, 400):  # 50 deg without measurements, 86% of rays still usable
        ranges[i] = math.nan
    assert laser_points(scan, 0., 0., 0.) is None
    for i in range(300, 400):
        ranges[i] = math.nan if i % 4 == 0 else math.inf
    assert laser_points(scan, 0., 0., 0.).shape == (0, 2)


def test_sweep_stops_for_front_or_unexpected_rear_contact():
    assert obstacle_in_sweep(np.array([[.135, 0.]]), .075, 0.)
    assert obstacle_in_sweep(np.array([[-.22, .12]]), .075, 0.)
    assert not obstacle_in_sweep(np.array([[.135, .18]]), .075, 0.)
    # A turning rear corner can reach an object outside the original rectangle.
    assert obstacle_in_sweep(np.array([[-.11, -.17]]), .075, .75)


def test_noise_at_the_edge_of_the_robot_is_not_in_the_way():
    edge, inside = [0., .115], [.05, .09]
    assert not in_the_way(np.array([edge, edge]), .075, 0.)
    assert in_the_way(np.array([edge] * 3), .075, 0.)
    assert in_the_way(np.array([inside]), .075, 0.)


def test_robot_may_back_away_from_a_block_that_it_almost_touches():
    front, beside, behind = [(.075, 0.)], [(-.10, .114)], [(-.235, .03)]
    for near in (front, beside):
        assert in_the_way(np.array(near * 3), .06, 0.)
        assert not in_the_way(np.array(near * 3), -.06, 0.)
    assert in_the_way(np.array(behind * 3), -.06, 0.)
    assert in_the_way(np.array([(-.10, .095)]), -.06, 0.)  # inside the body


@pytest.mark.parametrize("speed", [.075, -.06])
def test_steering_brings_the_robot_to_the_path_in_both_directions(speed):
    x, y, yaw = .60, path_at(.60, 1, CONFIG)[0] + .08, path_at(.60, 1, CONFIG)[1]
    for _ in range(round(.45 / abs(speed) / .02)):
        yaw += steering(x, y, yaw, 1, CONFIG, speed) * .02
        x, y = x + speed * .02 * math.cos(yaw), y + speed * .02 * math.sin(yaw)
    assert abs(x - .60) > .3
    assert abs(y - path_at(x, 1, CONFIG)[0]) < .04
