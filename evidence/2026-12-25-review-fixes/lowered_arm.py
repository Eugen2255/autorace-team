"""The arm stays down and the lidar does not see its flag any more: does the robot drive under it?

Forty drives of two minutes with the real rule of the barrier. The lidar sees the flag for one second, the camera
misses one frame in a hundred. The flag is seen clearly, or as on the real track on 24 December: there the camera saw
something red at the post too, as if the arm was up. In autorace_lane, with ROS sourced:
PYTHONPATH=$PWD:$PYTHONPATH python3 ../evidence/2026-12-25-review-fixes/lowered_arm.py
"""
from collections import Counter
from pathlib import Path
import random
import re

import numpy as np

from autorace_lane.gate_finish import GateFinish, GateFinishConfig

LOG = Path(__file__).resolve().parents[1] / "2026-12-24-track-drive/data/run-20261224-173843.log"
FLAG, NOTHING = np.array([[1.02, .09], [1.02, .11], [1.02, .13]]), np.empty((0, 2))
LINE_M, ARM_M, NOSE_M = .49, 1.02, .082


def seen_on_the_real_track():
    """What the camera saw every 0.1 s, from the stop at the line until the arm went up."""
    position, since, frames = None, None, []
    for time, key, value in re.findall(r"\+([\d.]+)  (barrier|stage) +(\S+)", LOG.read_text()):
        if since is not None:
            frames += [position] * round(10 * (float(time) - since))
        if value == "gate/waiting_gate" or since is not None:
            since = float(time)
        if key == "barrier":
            if since is not None and value == "unknown":
                return frames
            position = value


def drive(seed, seen, seconds=120):
    chance, mission = random.Random(seed), GateFinish(GateFinishConfig())
    now, x, first, left = 10**9, LINE_M, chance.randrange(len(seen)), False
    mission.command((x, 0., 0.), now)
    for frame in range(10 * seconds):
        for _ in range(2):  # the controller works twice as often as the camera and the lidar
            now += 50_000_000
            x += .05 * mission.command((x, 0., 0.), now)[0]
        if x + NOSE_M >= ARM_M:
            return "hit the arm"
        left |= x > LINE_M + .01
        missed = chance.random() < .01
        mission.observe(None, None if missed else seen[(first + frame) % len(seen)], x, now)
        mission.observe_arm(FLAG if frame < 10 else NOTHING, now)
    return "left the line, came back" if left else "stood at the line"


if __name__ == "__main__":
    for name, seen in (("clearly", ["closed"]), ("as on the real track", seen_on_the_real_track())):
        results = Counter(drive(seed, seen) for seed in range(40))
        print(f"flag seen {name:20}", dict(results))
