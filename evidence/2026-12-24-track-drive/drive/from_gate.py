#!/usr/bin/env python3
"""The lap controller that begins at the barrier instead of the start: the last section alone, for a short trial.

FROM=gate bash race.sh puts this file before autorace_lap in its launch file. The robot stands in the middle of the lane, facing
the barrier, its nose about 40 cm before the stop line. The rest it finds out itself: the middle of the lane and the line.
"""
import math
import sys

from autorace_lane import lap_node
from autorace_lane.lap_paths import GATE

BEFORE_M = .11  # the axle in the frame of the section, where the stop line is at 0.62


class FromGate(lap_node.LapController):
    def __init__(self):
        super().__init__()
        self.start_place = GATE[0] - BEFORE_M, GATE[1], math.pi

    def start_command(self, pose, now, dt):
        """Called as soon as the controller is switched on: no traffic light can be seen from here."""
        self.get_logger().warning("Beginning at the barrier")
        self.enter("gate")
        return 0., 0., "transition"


if __name__ == "__main__":
    sys.argv = sys.argv[1:]  # the first one is the autorace_lap that this file replaces
    lap_node.LapController = FromGate
    lap_node.main()
