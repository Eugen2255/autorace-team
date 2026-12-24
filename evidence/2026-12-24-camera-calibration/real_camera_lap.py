"""Laps of the model with the camera of the real robot, as calibrate_camera measured it.

real_camera_lap.py [FOLDER [WORDS]]    only the cases with these words

FOLDER holds worlds/autorace_2026/meshes of the simulator. Without it the package robot_bringup is used.
"""
import os
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from dataclasses import replace
import math
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import ament_index_python.packages as packages
import cv2
import numpy as np

cv2.setNumThreads(1)
own = packages.get_package_share_directory
packages.get_package_share_directory = lambda name: (
    sys.argv[1] if name == "robot_bringup" and len(sys.argv) > 1 else own(name))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-23-spec-completion/model"))
import lap_model
import track
from autorace_lane.camera_model import CameraModel

REAL = CameraModel(height_m=.0914, forward_m=.0619, lateral_m=-.0033, pitch_rad=.1774, focal_width_ratio=.3776)
SIMULATOR = CameraModel()


def stand(camera):
    track.FOCAL_PX = camera.focal_width_ratio * 640
    track.CAMERA = np.array([[track.FOCAL_PX, 0, 320.], [0, track.FOCAL_PX, 240.], [0, 0, 1]])
    track.CAMERA_AT = camera.forward_m, camera.lateral_m, camera.height_m
    track.CAMERA_PITCH = camera.pitch_rad


def bend_maps(focal, roll_deg, lens):
    """For cv2.remap: a picture rolled by roll_deg (right side lower) through a lens that pulls the edges in."""
    u, v = np.meshgrid(np.arange(640) + .5 - 320, np.arange(480) + .5 - 240)
    x, y = u / focal, v / focal
    if lens != 1:
        r = np.hypot(x, y) + 1e-12
        grow = np.tan(np.minimum(np.arctan(lens * r) / lens, 1.5)) / r
        x, y = x * grow, y * grow
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    x, y = c * x - s * y, s * x + c * y
    return (320 + focal * x - .5).astype(np.float32), (240 + focal * y - .5).astype(np.float32)


class Lap(lap_model.Model):
    def __init__(self, camera, roll, lens, trial):
        stand(camera)
        self.maps = bend_maps(track.FOCAL_PX, roll, lens) if roll or lens != 1 else None
        super().__init__(trial)

    def see(self, picture, stamp):
        if self.maps:
            picture = cv2.remap(picture, *self.maps, cv2.INTER_LINEAR, borderValue=(70, 70, 70))
        super().see(picture, stamp)


def one(case):
    name, camera, roll, lens, trial = case
    start = time.time()
    try:
        return name, Lap(camera, roll, lens, trial).run(), time.time() - start
    except Exception as error:
        return name, {"passed": False, "contact": None, "lane_cm": 0, "error": repr(error)[:150]}, time.time() - start


def cases():
    T, fast, slow = lap_model.Trial, lap_model.RAISED, lap_model.COURSE
    other = dict(first_side=-1, occupied_cell=0)
    yield "simulator camera, own settings", SIMULATOR, 0, 1, T(late_s=.05)
    yield "real camera, SIMULATOR settings", REAL, 0, 1, T(late_s=.05, settings=SIMULATOR)
    yield "real camera, calibrated", REAL, 0, 1, T(late_s=.05, settings=REAL)
    yield "real camera, calibrated, other layout", REAL, 0, 1, T(late_s=.05, settings=REAL, **other)
    yield "the same with the roll of -1 deg", REAL, -1, 1, T(late_s=.05, settings=REAL)
    yield "roll and lens 6 %", REAL, -1, .87, T(late_s=.05, settings=REAL)
    yield "settings 1 cm too far to the left", REAL, -1, 1, T(late_s=.05, settings=replace(REAL, lateral_m=REAL.lateral_m + .01))
    yield "settings 1 cm too far to the right", REAL, -1, 1, T(late_s=.05, settings=replace(REAL, lateral_m=REAL.lateral_m - .01))
    yield "course limits 0.10 m/s", REAL, -1, .87, T(limits=slow, late_s=.05, settings=REAL)
    yield "course limits, other layout", REAL, -1, .87, T(limits=slow, late_s=.05, settings=REAL, **other)


if __name__ == "__main__":
    with Pool(7) as pool:
        for name, result, took in pool.imap_unordered(one, [c for c in cases() if len(sys.argv) < 3 or sys.argv[2] in c[0]]):
            print("%-40s %-11s %s (%.0f s)" % (name, lap_model.kind_of(result), result, took), flush=True)
