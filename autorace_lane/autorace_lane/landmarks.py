"""Find the robot's place on the track from the roadworks blocks in the lidar scan.

Wheel odometry drifts, and nothing else tells the lap controller where the robot is.
The three blocks have a known size and place, so the scan shows how far the estimate is off.
"""

from dataclasses import dataclass
import math

import numpy as np

from .lap_paths import ROADWORKS


# Half of the block footprint in the race rules (85 x 180 mm), and the distance of the
# block centres from the middle of the lane, as in the simulator world.
BLOCK_HALF_M = np.array([.0425, .09])
BLOCK_OFFSET_M = .188

# Points farther than this from a block face do not belong to it; the limit shrinks while
# the match improves. Until the layout is known, the match also starts from places around
# the estimate: by the time the robot sees the blocks it may be 20 cm off.
GATES_M = (.16, .12, .08, .05, .04, .04)
SEARCH_M = tuple((dx, dy) for dx in (0., -.13, .13) for dy in (0., -.13, .13))
POINT_SIGMA_M = .010

# A scan is used only if the blocks explain it and it fixes all three coordinates.
MIN_POINTS = 12
MIN_BLOCK_POINTS = 5
MIN_SHARE = .80
MAX_RMS_M = .020
MAX_SHIFT_SIGMA_M = .020
MAX_TURN_SIGMA_RAD = .015
# One block farther along the lane the other layout looks almost the same. An error of up
# to half the block spacing can still be told from it.
MAX_SHIFT_M = .24
MAX_TURN_RAD = .13
# Such a match leaves nothing to look for. The search from the other places takes nine
# times longer, tens of milliseconds on the robot's computer.
CLEAR_SHARE = .95
CLEAR_RMS_M = .017
# From beyond the roadworks only two blocks may be seen. If they stand a few centimetres off in
# opposite directions, they look turned by up to 10 degrees. So from there the heading of the
# odometry holds back the turn of the match, by so much for each point, square metres.
TURN_STIFFNESS_M2 = .5
# Farther away a centimetre in the place of a block turns into several centimetres in the
# place of the robot, and the odometry alone is better.
MAX_RANGE_M = 1.5


@dataclass(frozen=True)
class Fix:
    """Move from the estimated place to the seen one; the robot turns about its own axle."""

    dx: float
    dy: float
    dyaw: float
    points: int
    share: float
    rms_m: float

    @property
    def clear(self):
        return self.share >= CLEAR_SHARE and self.rms_m <= CLEAR_RMS_M

    @property
    def score(self):
        """Number of explained points, fewer when they lie away from the faces."""
        return self.points * (1 - (self.rms_m / GATES_M[-1])**2)


def block_centres(first_side, config):
    """Track coordinates of the blocks; first_side is 1 when the first one is on the left."""
    along = config.first_block_m + config.block_spacing_m * np.arange(3)
    across = first_side * BLOCK_OFFSET_M * np.array([1, -1, 1])
    x, y, yaw = ROADWORKS
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.column_stack((x + cosine*along - sine*across, y + sine*along + cosine*across))


def face_offsets(points, centres, lidar):
    """Offset of each point to the nearest block face that is turned to the lidar.

    Return the distances, the offsets, a mask of the offset components that count (along
    a face a point may slide freely, past its end it may not) and the block numbers.
    """
    nearest = np.full(len(points), np.inf)
    offsets = np.zeros((len(points), 2))
    counts = np.zeros((len(points), 2), dtype=bool)
    block = np.zeros(len(points), dtype=int)
    for number, centre in enumerate(centres):
        local = points - centre
        towards = lidar - centre
        for axis, other in ((0, 1), (1, 0)):
            if abs(towards[axis]) <= BLOCK_HALF_M[axis]:
                continue
            gap = np.empty_like(local)
            gap[:, axis] = math.copysign(BLOCK_HALF_M[axis], towards[axis]) - local[:, axis]
            half = BLOCK_HALF_M[other]
            gap[:, other] = np.clip(local[:, other], -half, half) - local[:, other]
            distance = np.hypot(gap[:, 0], gap[:, 1])
            closer = distance < nearest
            nearest[closer] = distance[closer]
            offsets[closer] = gap[closer]
            counts[closer, axis] = True
            counts[closer, other] = gap[closer, other] != 0
            block[closer] = number
    return nearest, offsets, counts, block


def around_the_blocks(points, config):
    """Mask of the points between the roadworks entry and the last block, margins included."""
    along = ROADWORKS[0] + .20 - points[:, 0]
    across = abs(points[:, 1] - ROADWORKS[1])
    end = .20 + config.first_block_m + 2*config.block_spacing_m + BLOCK_HALF_M[0] + GATES_M[0]
    return ((along >= 0) & (along <= end)
            & (across <= BLOCK_OFFSET_M + BLOCK_HALF_M[1] + GATES_M[0]))


def match_blocks(points, place, first_side, config, guess=(0., 0.), first_look=False,
                 lidar=(0., 0.), beyond=False):
    """Fit the blocks to the lidar points around the roadworks, or return None.

    The points are track coordinates computed from the estimated place (x, y, yaw).
    The match starts from that place moved by guess. At the first look the layout is
    still a guess too, so both blocks nearest to the entry must be in sight. The lidar is
    given in the frame of the robot: from there it is seen which faces a block shows.
    beyond tells that the robot has left the roadworks.
    """
    centres = block_centres(first_side, config)
    robot = np.asarray(place[:2], dtype=float)
    shift, turn = np.array(guess, dtype=float), 0.
    around = points[around_the_blocks(points + shift, config)]
    for gate in GATES_M:
        cosine, sine = math.cos(turn), math.sin(turn)
        arm = (around - robot) @ np.array([[cosine, sine], [-sine, cosine]])
        yaw = place[2] + turn
        eye = (robot[0] + shift[0] + math.cos(yaw)*lidar[0] - math.sin(yaw)*lidar[1],
               robot[1] + shift[1] + math.sin(yaw)*lidar[0] + math.cos(yaw)*lidar[1])
        distance, offsets, counts, block = face_offsets(robot + shift + arm, centres, np.array(eye))
        used = distance <= gate
        if np.count_nonzero(used) < MIN_POINTS:
            return None
        rows, targets = [], []
        for axis in (0, 1):
            pick = used & counts[:, axis]
            row = np.zeros((np.count_nonzero(pick), 3))
            row[:, axis] = 1.
            row[:, 2] = -arm[pick, 1] if axis == 0 else arm[pick, 0]
            rows.append(row)
            targets.append(offsets[pick, axis])
        rows, targets = np.vstack(rows), np.concatenate(targets)
        information = rows.T @ rows
        if np.linalg.eigvalsh(information)[0] < 1e-3:
            return None
        hold = TURN_STIFFNESS_M2 * np.count_nonzero(used) if beyond else 0.
        step = np.linalg.solve(information + np.diag((0., 0., hold)),
                               rows.T @ targets - (0., 0., hold * turn))
        shift += step[:2]
        turn += step[2]

    found = np.count_nonzero(used)
    sigma = POINT_SIGMA_M * np.sqrt(np.diag(np.linalg.inv(information)))
    rms = math.sqrt(np.mean(distance[used]**2))
    if (found < MIN_SHARE * len(around) or rms > MAX_RMS_M
            or sigma[:2].max() > MAX_SHIFT_SIGMA_M or sigma[2] > MAX_TURN_SIGMA_RAD
            or np.hypot(*shift) > MAX_SHIFT_M or abs(turn) > MAX_TURN_RAD):
        return None
    if first_look and np.bincount(block[used], minlength=3)[:2].min() < MIN_BLOCK_POINTS:
        return None
    return Fix(float(shift[0]), float(shift[1]), float(turn), int(found), found / len(around), rms)


def find_place(points, place, first_side, config, lidar=(0., 0.), beyond=False):
    """Match the known block layout, or the better of the two while it is not known."""
    centres = np.vstack([block_centres(side, config) for side in (1, -1)])
    if np.hypot(*(centres - place[:2]).T).min() > MAX_RANGE_M:
        return None
    if first_side:
        return match_blocks(points, place, first_side, config, lidar=lidar, beyond=beyond)
    best = None
    for guess in SEARCH_M:
        fixes = [match_blocks(points, place, side, config, guess, first_look=True, lidar=lidar)
                 for side in (1, -1)]
        best = max(filter(None, (best, *fixes)), key=lambda fix: fix.score, default=None)
        if best is not None and best.clear:
            break
    return best
