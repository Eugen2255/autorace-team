"""The nodes that drive one section alone keep the rules of the full lap."""

import math
from unittest.mock import Mock

import numpy as np
import pytest

from autorace_lane.gate_finish import GateFinish, GateFinishConfig
from autorace_lane.gate_finish_node import GateFinishNode
from autorace_lane.parking import Parking, ParkingConfig
from autorace_lane.parking_node import ParkingNode
from autorace_lane.section_sensors import PlanarPose


NOW = 100_000_000_000


def parking():
    node = ParkingNode.__new__(ParkingNode)
    node.config, node.cell_pub, node.reported_cell = ParkingConfig(), Mock(), 0
    node.mission = Parking(node.config)
    node.mission.stage, node.mission.free_cell = "reversing", 0
    return node, (node.config.near_cell_x_m, node.config.parked_y_m, math.pi / 2)


def gate():
    node = GateFinishNode.__new__(GateFinishNode)
    node.mission = GateFinish(GateFinishConfig())
    node.mission.stage, node.mission.stop_progress = "backing_up", .55
    node.mission.stopped_ns, node.observe = NOW - 10**9, Mock()
    return node, (.75, 0., 0.)


@pytest.mark.parametrize("make", [parking, gate])
def test_section_does_not_back_up_into_a_gap_of_the_scan(make):
    node, place = make()
    node.origin = PlanarPose(0, 0, 0., 0., 0.)
    node.sensors = Mock(odometry=[PlanarPose(NOW, NOW, *place)])
    node.sensors.scan.points = node.sensors.points_around.return_value = np.empty((0, 2))
    node.sensors.scan.stamp = NOW
    node.sensors.shows_the_way = lambda linear, angular: True
    assert node.command(NOW)[0] < 0
    node.sensors.shows_the_way = lambda linear, angular: linear > 0
    assert node.command(NOW) == (0., 0., "blind_behind")
