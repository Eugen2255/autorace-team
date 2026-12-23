"""The place on the track found from the roadworks blocks in one lidar scan."""

import math

import numpy as np
import pytest

from autorace_lane.landmarks import MAX_RANGE_M, block_centres, find_place
from autorace_lane.roadworks import RoadworksConfig
from block_scan import from_local, lidar_hits


CONFIG = RoadworksConfig()
ENTRY, SLALOM = (.42, 1.66, 2.95), (-.45, 1.75, 3.30)


def look(place, estimate, centres, first_side):
    """Scan from the real place, read by a robot that believes it is at the estimate."""
    points = from_local(lidar_hits(place, centres), *estimate)
    fix = find_place(points, estimate, first_side, CONFIG)
    return None if fix is None else np.add(estimate, (fix.dx, fix.dy, fix.dyaw))


def test_blocks_stand_as_in_the_simulator():
    assert block_centres(1, CONFIG) == pytest.approx(
        np.array([[-.19, 1.532], [-.68, 1.908], [-1.17, 1.532]]))
    assert block_centres(-1, CONFIG)[:, 1] == pytest.approx([1.908, 1.532, 1.908])


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("place", [ENTRY, SLALOM], ids=["entry", "slalom"])
@pytest.mark.parametrize("error", [(0., 0., 0.), (.08, -.06, .05), (-.05, .09, -.08)])
def test_scan_shows_the_place(side, place, error):
    seen = look(place, np.add(place, error), block_centres(side, CONFIG), side)
    assert seen[:2] == pytest.approx(place[:2], abs=.012)
    assert seen[2] == pytest.approx(place[2], abs=.015)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("error", [(0., 0., 0.), (.14, .10, .05), (-.16, -.08, -.05)])
def test_first_look_tells_the_layouts_apart(side, error):
    seen = look(ENTRY, np.add(ENTRY, error), block_centres(side, CONFIG), None)
    assert seen[:2] == pytest.approx(ENTRY[:2], abs=.015)
    assert seen[2] == pytest.approx(ENTRY[2], abs=.02)


@pytest.mark.parametrize("side", [1, None], ids=["known layout", "first look"])
def test_unclear_scan_gives_no_place(side):
    centres = block_centres(1, CONFIG)
    assert look(ENTRY, ENTRY, centres, side) is not None
    # No block at all, one block of three, and something else standing between them.
    assert look(ENTRY, ENTRY, centres[:0], side) is None
    assert look(ENTRY, ENTRY, centres[2:], side) is None
    clutter = np.array([[.02, 1.62], [.02, 1.82]])
    assert look(ENTRY, ENTRY, np.vstack((centres, clutter)), side) is None


def test_blocks_far_away_are_not_used():
    centres = block_centres(1, CONFIG)
    far = (centres[0, 0] + MAX_RANGE_M + .05, 1.532, math.pi)
    assert look(far, far, centres, 1) is None


@pytest.mark.parametrize("error", [(.35, 0.), (0., .35), (-.49, .376)])
def test_large_disagreement_is_not_trusted(error):
    estimate = np.add(ENTRY, (*error, 0.))
    assert look(ENTRY, estimate, block_centres(1, CONFIG), 1) is None


PARKING = -.68, .72, math.pi / 2


@pytest.mark.parametrize("shift_m", [-.045, -.02, 0., .02, .045])
def test_displaced_blocks_beyond_the_roadworks_do_not_turn_the_robot(shift_m):
    blocks = block_centres(-1, CONFIG) + np.array([[0., shift_m], [0., -shift_m], [0., shift_m]])
    points = from_local(lidar_hits(PARKING, blocks[1:]), *PARKING)
    free = find_place(points, PARKING, -1, CONFIG)
    assert (abs(math.degrees(free.dyaw)) > 3.) == bool(shift_m)
    held = find_place(points, PARKING, -1, CONFIG, beyond=True)
    if abs(shift_m) > .03:
        assert held is None  # they do not fit the heading: the odometry alone is better
    else:
        assert abs(math.degrees(held.dyaw)) < .6
        assert math.hypot(held.dx, held.dy) < .02


def test_wrong_heading_beyond_the_roadworks_is_corrected_little_by_little():
    estimate = np.add(PARKING, (.05, -.04, math.radians(4.)))
    blocks, errors = block_centres(-1, CONFIG)[1:], []
    for _ in range(100):
        points = from_local(lidar_hits(PARKING, blocks), *estimate)
        fix = find_place(points, estimate, -1, CONFIG, beyond=True)
        estimate = np.add(estimate, .3 * np.array([fix.dx, fix.dy, fix.dyaw]))
        errors.append(abs(math.degrees(estimate[2] - PARKING[2])))
    assert 3. < errors[0] < 4.
    assert errors[-1] < 1.
    assert estimate[:2] == pytest.approx(PARKING[:2], abs=.02)
