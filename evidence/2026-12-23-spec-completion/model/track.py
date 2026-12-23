"""The 2026 track for the lap model: what the camera and the lidar of the robot see.

The markings come from the meshes of the simulator, the things on the track are boxes. The
colours, the camera and the lidar are those of the simulated robot.
"""

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

CELL_M = .003
CORNER_M = np.array([-2.6, -2.35])
SIZE = int(4.7 / CELL_M), int(5.2 / CELL_M)
SKY = (128, 118, 108)  # colours are BGR
FLOOR = (145, 143, 139)
SURFACES = (  # number of the mesh and its colour, in the order of drawing
    ("01", (104, 97, 90)), ("07", (158, 115, 64)), ("09", (127, 143, 36)),
    ("14", (82, 113, 131)), ("02", (244, 244, 244)), ("03", (41, 214, 248)),
    ("10", (236, 228, 212)),
)
TAPES = SURFACES[4][1], SURFACES[5][1]
ORANGE, GREEN, RED = (21, 83, 133), (88, 115, 37), (28, 45, 133)
WHITE, BLACK, BROWN = (240, 240, 240), (33, 33, 31), (81, 60, 40)
LAMPS = {"red": (.168, (60, 60, 250)), "yellow": (.146, (40, 200, 255)),
         "green": (.124, (110, 255, 70))}

FOCAL_PX = .318535 * 640
CAMERA = np.array([[FOCAL_PX, 0, 320.], [0, FOCAL_PX, 240.], [0, 0, 1]])
CAMERA_AT, CAMERA_PITCH = (.065, -.00567, .103), .20
LIDAR_AT, LIDAR_Z, RAYS = (-.13, 0.), .156, 450
NEAR_M = .02


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    bottom: float
    top: float
    size: tuple
    color: tuple
    yaw: float = 0.

    def corners(self):
        a, b = self.size[0] / 2, self.size[1] / 2
        return rotated(np.array([(a, b), (-a, b), (-a, -b), (a, -b)]), self.yaw) + (self.x, self.y)


def rotated(points, yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[cosine, sine], [-sine, cosine]])


def cells(colors):
    """One number for each colour."""
    return colors.astype(int) @ (1, 256, 65536)


def triangles(path):
    data = np.frombuffer(path.read_bytes()[84:], dtype=np.dtype([
        ("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("rest", "<u2")]))
    return data["points"]


def blocks(first_side, moved=((0., 0.),) * 3):
    """The roadworks; first_side is 1 if the first block is on the left."""
    return [Box(-.19 - .49 * i + dx, 1.72 - first_side * .188 * (-1)**i + dy, 0., .2,
                (.085, .18), ORANGE) for i, (dx, dy) in enumerate(moved)]


def parking_marker(cell):
    return Box((-1.22, -.68)[cell], .85, 0., .2, (.12, .18), GREEN)


def barrier(is_open):
    post = Box(-1.02, -.63, 0., .06, (.05, .04), (10, 107, 224))
    if is_open:
        return [post, Box(-1.02, -.65, .05, .41, (.014, .015), WHITE),
                Box(-1.02, -.59, .365, .415, (.004, .12), RED)]
    return [post, Box(-1.02, -.83, .0425, .0575, (.014, .36), WHITE),
            Box(-1.02, -.99, .05, .17, (.004, .05), RED)]


def traffic_light(color):
    yaw, y = -1.256637, -1.31
    height, lamp = LAMPS[color]
    return [Box(-.57 + .018 * math.sin(yaw), y - .018 * math.cos(yaw), .104, .188,
                (.058, .028), BLACK, yaw),
            Box(-.57, y, .006, .102, (.026, .008), BLACK, yaw),
            Box(-.6004, y - .0099, height - .011, height + .011, (.022, .006), lamp, yaw)]


SIGN = Box(-1.44, 1.28, .035, .125, (.09, .004), BROWN)


class Track:
    def __init__(self, meshes):
        self.picture = np.full((*SIZE, 3), FLOOR, np.uint8)
        for number, color in SURFACES:
            shapes = triangles(Path(meshes) / f"surface-{number}.stl")
            if number == "01":  # the road also has a lower side
                shapes = shapes[shapes[:, :, 2].min(axis=1) > 0]
            for shape in (shapes[:, :, :2] - CORNER_M) / CELL_M:
                cv2.fillConvexPoly(self.picture, np.round(shape * 16).astype(np.int32), color, shift=4)
        colors = cells(self.picture)
        beyond = colors == cells(np.array(FLOOR))
        for tape in TAPES:
            _, parts, boxes, _ = cv2.connectedComponentsWithStats(
                (colors == cells(np.array(tape))).astype(np.uint8))
            borders = np.flatnonzero(boxes[:, 2] * CELL_M > 1.)[1:]  # not the arrows and dashes
            beyond |= np.isin(parts, borders)
        self.to_tape_m = CELL_M * (
            cv2.distanceTransform((~beyond).astype(np.uint8), cv2.DIST_L2, 5)
            - cv2.distanceTransform(beyond.astype(np.uint8), cv2.DIST_L2, 5))

    def lane_clearance(self, points):
        """Distance to the tape; negative on the tape and outside of the lane."""
        column, row = ((points - CORNER_M) / CELL_M).astype(int).T
        return float(self.to_tape_m[np.clip(row, 0, SIZE[0] - 1),
                                    np.clip(column, 0, SIZE[1] - 1)].min())

    def camera_picture(self, pose, boxes):
        x, y, yaw = pose
        eye = np.array([*(rotated(np.array(CAMERA_AT[:2]), yaw) + (x, y)), CAMERA_AT[2]])
        level, down = math.cos(CAMERA_PITCH), math.sin(CAMERA_PITCH)
        forward = np.array([math.cos(yaw) * level, math.sin(yaw) * level, -down])
        right = np.array([math.sin(yaw), -math.cos(yaw), 0.])
        axes = np.stack((right, np.cross(forward, right), forward))
        ground = np.array([[CELL_M, 0, CORNER_M[0] - eye[0]], [0, CELL_M, CORNER_M[1] - eye[1]],
                           [0, 0, -eye[2]]])
        image = cv2.warpPerspective(self.picture, CAMERA @ axes @ ground, (640, 480),
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=SKY)
        image[:max(0, int(240 - FOCAL_PX * math.tan(CAMERA_PITCH)) + 2)] = SKY
        for box in sorted(boxes, key=lambda b: -math.hypot(b.x - eye[0], b.y - eye[1])):
            corners = np.array([(*xy, z) for z in (box.bottom, box.top) for xy in box.corners()])
            seen = in_front((corners - eye) @ axes.T)
            if len(seen):
                pixels = np.clip(FOCAL_PX * seen[:, :2] / seen[:, 2:] + (320, 240), -4000, 4000)
                cv2.fillConvexPoly(image, cv2.convexHull(np.round(pixels * 16).astype(np.int32)),
                                   box.color, shift=4)
        return image


def in_front(corners):
    """Corners of a box in the camera frame, cut off at the near plane."""
    points = [c for c in corners if c[2] >= NEAR_M]
    for i, a in enumerate(corners):
        for b in corners[:i]:
            if (a[2] - NEAR_M) * (b[2] - NEAR_M) < 0:
                points.append(a + (NEAR_M - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(points)


def lidar_points(pose, boxes, noise_m, rng):
    """A scan as points in base_link; what the lidar plane does not meet is not seen."""
    x, y, yaw = pose
    origin = rotated(np.array(LIDAR_AT), yaw) + (x, y)
    bearings = np.arange(RAYS) * math.tau / RAYS
    rays = np.column_stack((np.cos(bearings + yaw), np.sin(bearings + yaw)))
    ranges = np.full(RAYS, np.inf)
    for box in boxes:
        if not box.bottom <= LIDAR_Z <= box.top:
            continue
        start = rotated(origin - (box.x, box.y), -box.yaw)
        ray = rotated(rays, -box.yaw)
        half = np.array(box.size) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            one, other = (-half - start) / ray, (half - start) / ray
        enter, leave = np.fmin(one, other).max(axis=1), np.fmax(one, other).min(axis=1)
        hit = (enter <= leave) & (enter > .05)
        ranges[hit] = np.minimum(ranges[hit], enter[hit])
    seen = np.isfinite(ranges)
    ranges = ranges[seen] + rng.normal(0., noise_m, np.count_nonzero(seen))
    return np.column_stack((LIDAR_AT[0] + ranges * np.cos(bearings[seen]),
                            LIDAR_AT[1] + ranges * np.sin(bearings[seen])))
