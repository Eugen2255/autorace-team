"""What the lidar did not see during a recorded drive: far walls, near things and a hand over it.

    python3 gaps.py ../2026-12-24-floor-drive/data/compass-off.npz

Prints the rays that came back, the widest gap in any direction of travel, the widest hole in a
thing that stood near in the scans before and after, and what a hand over the lidar looked like.
"""

import math
import sys

import numpy as np

from autorace_lane.roadworks import obstacle_in_sweep
from autorace_lane.scan_guard import TRAVEL_HALF_ANGLE_RAD, widest_blind_arc


LIDAR_X = -.13
NEAR_M, HAND_M = 1.5, .12  # nothing outside the robot can be 12 cm from the lidar on every side
HAND_RAYS = 5
COMMANDS = (.10, 0.), (-.10, 0.), (0., .30), (0., -.30)


def longest_run(flags):
    return max((len(run) for run in "".join("x" if f else " " for f in flags).split()), default=0)


def by_degree(ranges, first, step):
    """The nearest echo in every degree, infinite where there was none."""
    rays = np.flatnonzero(ranges > 0)
    nearest = np.full(360, np.inf)
    np.minimum.at(nearest, np.degrees(first + rays * step).astype(int) % 360, ranges[rays])
    return nearest


def main():
    data = np.load(sys.argv[1])
    scans, angles = data["ranges_mm"] / 1000., data["angles"]
    rays = np.rint(math.tau / angles[:, 1]).astype(int) + 1
    back = np.array([(scan > 0).sum() for scan in scans]) / rays
    print(f"{len(scans)} scans; rays that came back: {back.min():.0%} to {back.max():.0%}")

    ways = np.radians(np.arange(0, 360, 10))
    gaps = np.degrees([[widest_blind_arc(first + step * np.flatnonzero(scan > 0) - way, step,
                                         TRAVEL_HALF_ANGLE_RAD) for way in ways]
                       for scan, (first, step) in zip(scans[::4], angles[::4])])
    print(f"widest gap within 60 degrees of 36 directions: {gaps.max():.0f} degrees; "
          f"wider than 10 in {(gaps > 10.01).mean():.0%} of the cases")

    seen = np.array([by_degree(scan, *angle) for scan, angle in zip(scans, angles)])
    stood = ((seen[:-2] < NEAR_M) & (seen[2:] < NEAR_M)
             & (abs(np.where(np.isinf(seen[:-2]), 0, seen[:-2])
                    - np.where(np.isinf(seen[2:]), 0, seen[2:])) < .05))
    holes = stood & np.isinf(seen[1:-1])
    print(f"a thing nearer than {NEAR_M} m gave no echo in {holes.sum() / stood.sum():.1%} of the "
          f"cases, the widest hole was {max(map(longest_run, holes))} degrees")

    held = [i for i, scan in enumerate(scans) if ((scan > 0) & (scan < HAND_M)).sum() >= HAND_RAYS]
    widths, lost, widest, far, passed = [], [], [], [], 0
    for i in held:
        first, step = angles[i]
        towards = first + step * np.arange(rays[i])
        scan = scans[i][:rays[i]]
        hand = towards[(scan > 0) & (scan < HAND_M)]
        middle = np.angle(np.exp(1j * hand).mean())
        away = np.remainder(towards - middle + math.pi, math.tau) - math.pi
        order = np.argsort(away)
        edge = np.remainder(hand - middle + math.pi, math.tau) - math.pi
        inside = order[(away[order] >= edge.min()) & (away[order] <= edge.max())]
        widths.append(math.degrees(np.ptp(edge)))
        far.append(scan[(scan > 0) & (scan < HAND_M)].max())
        lost.append((scan[inside] == 0).mean())
        widest.append(longest_run(scan[inside] == 0) * math.degrees(step))
        hits = scan > 0
        points = np.column_stack((LIDAR_X + scan[hits] * np.cos(towards[hits]),
                                  scan[hits] * np.sin(towards[hits])))
        passed += any(not obstacle_in_sweep(points, *command) for command in COMMANDS)
    print(f"a hand over the lidar: {len(held)} scans, {min(widths):.0f} to {max(widths):.0f} "
          f"degrees wide, up to {max(far):.2f} m away, no echo from up to {max(lost):.0%} of it, widest hole {max(widest):.1f} degrees; "
          f"scans that would let the robot move: {passed}")


if __name__ == "__main__":
    main()
