"""Laps with a crooked camera, driven with the settings that calibrate_camera measures for it.

crooked_camera.py            every camera of CAMERAS
crooked_camera.py --now      the same cameras with the settings of the simulator

The camera stands where the simulator's one does. It is turned, its lens bends the picture and its
optical centre is not in the middle. The first sheet of the calibration lies a little askew.
"""

import argparse
from dataclasses import dataclass
import math
from multiprocessing import Pool

import cv2
import numpy as np

from autorace_lane.calibrate_camera import SQUARE_M, board_corners, calibrate, placed
from autorace_lane.camera_model import CameraModel

import lap_model

SIZE = 640, 480
IDEAL = CameraModel()
FOCAL_PX = IDEAL.focal_width_ratio * SIZE[0]
DISTANCE_M = .25
ASKEW = .003, -.004, math.radians(1)  # of the first sheet: ahead, left, turned
# The other sheets, metres before the camera and to the left of it, and how they are turned.
SHEETS = (.10, .02, .05), (.28, .02, -.10), (.22, .12, .25), (.24, -.12, -.30), (.33, -.05, .40)


@dataclass(frozen=True)
class Camera:
    pitch_deg: float = math.degrees(IDEAL.pitch_rad)
    roll_deg: float = 0.
    yaw_deg: float = 0.  # to the left
    centre_px: tuple = (0., 0.)  # to the right of the middle and below it
    lens: float = 1.  # .87 pulls the tapes in by about 6 %, .8 by about 9 %

    def axes(self):
        """Unit vectors along the picture, down the picture and into it; ahead, left, up."""
        pitch, roll, yaw = map(math.radians, (self.pitch_deg, self.roll_deg, self.yaw_deg))
        right = np.array([math.sin(yaw), -math.cos(yaw), 0.])
        ahead = np.array([math.cos(yaw), math.sin(yaw), 0.])
        up = np.array([0., 0., 1.])
        down = -math.sin(pitch) * ahead - math.cos(pitch) * up
        return np.array([math.cos(roll) * right + math.sin(roll) * down,
                         math.cos(roll) * down - math.sin(roll) * right,
                         math.cos(pitch) * ahead - math.sin(pitch) * up])

    def pixels(self, points):
        """Where the camera sees points given from its optical centre: ahead, left, up."""
        across, along, depth = self.axes() @ points.T
        flat = np.column_stack((across, along)) / depth[:, None]
        radius = np.hypot(*flat.T)[:, None] + 1e-12
        flat *= np.tan(self.lens * np.arctan(radius)) / self.lens / radius
        return FOCAL_PX * flat + np.array(SIZE) / 2 + self.centre_px

    def maps(self):
        """For cv2.remap: which pixel of the ideal picture each pixel of this camera shows."""
        u, v = np.meshgrid(np.arange(SIZE[0]) + .5, np.arange(SIZE[1]) + .5)
        flat = np.stack((u - SIZE[0]/2 - self.centre_px[0], v - SIZE[1]/2 - self.centre_px[1]))
        flat /= FOCAL_PX
        radius = np.hypot(*flat) + 1e-12
        flat *= np.tan(np.minimum(np.arctan(self.lens * radius) / self.lens, 1.5)) / radius
        rays = np.stack((*flat, np.ones_like(u)), axis=-1) @ self.axes()
        across, along, depth = np.moveaxis(rays @ Camera().axes().T, -1, 0)
        depth = np.where(depth > .05, depth, np.nan)
        return ((SIZE[0]/2 + FOCAL_PX * across / depth - .5).astype(np.float32),
                (SIZE[1]/2 + FOCAL_PX * along / depth - .5).astype(np.float32))

    def measured(self):
        """The settings from the calibration program; the corners are found within .2 px."""
        noise = np.random.default_rng(0)
        first = np.add((DISTANCE_M - IDEAL.forward_m, -IDEAL.lateral_m, 0.), ASKEW)
        places = []
        for sheet in (first, *SHEETS):
            corners = placed(board_corners(SQUARE_M), *sheet)
            points = np.column_stack((corners, np.full(len(corners), -IDEAL.height_m)))
            places.append(self.pixels(points) + noise.normal(0., .2, (len(corners), 2)))
        return calibrate(places, SIZE, DISTANCE_M).camera


CAMERAS = (
    Camera(pitch_deg=8.5), Camera(roll_deg=2.), Camera(roll_deg=-2.), Camera(roll_deg=3.),
    Camera(yaw_deg=3.), Camera(yaw_deg=5.), Camera(lens=.8),
    Camera(pitch_deg=13.2, roll_deg=1., yaw_deg=1.5, centre_px=(-12., 10.), lens=.87),
)


class CrookedLap(lap_model.Model):
    def __init__(self, camera, settings):
        self.maps = camera.maps()
        super().__init__(lap_model.Trial(late_s=.05, settings=settings))

    def see(self, picture, stamp):
        grey = 70, 70, 70
        super().see(cv2.remap(picture, *self.maps, cv2.INTER_LINEAR, borderValue=grey), stamp)


def one(case):
    camera, is_measured = case
    return CrookedLap(camera, camera.measured() if is_measured else IDEAL).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--now", action="store_true", help="do not calibrate")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    with Pool(args.processes) as pool:
        for camera, result in zip(CAMERAS, pool.imap(one, [(c, not args.now) for c in CAMERAS])):
            changed = {k: v for k, v in vars(camera).items() if v != getattr(Camera, k)}
            print(lap_model.kind_of(result), result, changed, flush=True)


if __name__ == "__main__":
    main()
