"""Watch the chessboard sheet before the robot. Only listens to the camera.

sheet_watch.py tilt    prints tilt, roll, heading (deg), then height, distance to the near edge of the
                       squares and how far left they lie (cm), all from the lens
sheet_watch.py test    checks itself on drawn pictures
"""
from dataclasses import replace
import math
import os
import sys
import time

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"  # the driver of the robot cannot build the OpenCV programs
import cv2
import numpy as np

from autorace_lane.calibrate_camera import (
    board_corners, find_from_above, placed, SQUARE_M, to_picture)
from autorace_lane.camera_model import CameraModel

CAMERA = CameraModel(focal_width_ratio=.3776)  # of the robot, not of the simulator
last_tilt = [CAMERA.pitch_rad]


def find(grey):
    for tilt in (last_tilt[0], .17, .04, .10, .27):
        corners = find_from_above(grey, replace(CAMERA, pitch_rad=max(.01, tilt)))
        if corners is not None:
            return corners
    return None


def attitude(corners, size):
    """Tilt down, roll (right side lower), heading left of the axis of the sheet; height, ahead, left."""
    width, rows = size
    focal = CAMERA.focal_width_ratio * width
    to_px, _ = cv2.findHomography(board_corners(SQUARE_M), corners)
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (rows - 1) / 2], [0, 0, 1]])
    h = np.linalg.inv(k) @ to_px
    down = np.linalg.inv(h).T @ [0, 0, 1]
    down = down / np.linalg.norm(down) * (1 if down[1] > 0 else -1)
    right = np.cross(down, [0, 0, 1])
    right /= np.linalg.norm(right)
    ahead = np.cross(right, down)
    away, near = h[:, 0], h[:, 2]
    if near[2] < 0:
        away, near = -away, -near
    near = near / math.sqrt(np.linalg.norm(h[:, 0]) * np.linalg.norm(h[:, 1]))
    tilt = math.asin(down[2])
    last_tilt[0] = tilt
    return (math.degrees(tilt), math.degrees(math.atan2(down[0], down[1])),
            math.degrees(math.atan2(away @ right, away @ ahead)),
            100 * near @ down, 100 * near @ ahead, -100 * near @ right)


def drawn(tilt, roll, x, y, yaw, noise=4.):
    """Picture of the sheet by a camera with this tilt and roll, the sheet turned by yaw."""
    per_m, rng = 4000, np.random.default_rng(3)
    sheet = np.full((round(.297 * per_m), round(.21 * per_m)), 235, np.uint8)
    side = round(SQUARE_M * per_m)
    for i in range(8):
        for j in range(5):
            if (i + j) % 2 == 0:
                top, left = round(.0285 * per_m) + i * side, round(.03 * per_m) + j * side
                sheet[top:top + side, left:left + side] = 25
    ends = np.array([(.0, .105), (.0, -.105), (.297, -.105), (.297, .105)]) - (.0285, 0)
    px = np.array([(0, sheet.shape[0]), (sheet.shape[1], sheet.shape[0]), (sheet.shape[1], 0), (0, 0)], np.float32)
    view = CAMERA.focal_width_ratio, CAMERA.height_m, math.radians(tilt), math.radians(roll)
    seen = to_picture(placed(ends, x, y, math.radians(yaw)), view, (640, 480)).astype(np.float32)
    big = cv2.warpPerspective(sheet, cv2.getPerspectiveTransform(px, (seen + .5) * 4 - .5), (2560, 1920),
                              borderValue=170, flags=cv2.INTER_AREA)
    grey = cv2.resize(big, (640, 480), interpolation=cv2.INTER_AREA).astype(float)
    return np.clip(grey + rng.normal(0, noise, grey.shape), 0, 255).astype(np.uint8)


def test():
    worst = 0.
    for tilt, roll, x, y, yaw in ((.5, 0, .185, 0, 0), (3, 1, .185, .01, -2), (6, -2, .185, 0, 0),
                                  (11.5, 0, .185, 0, 0), (11.5, 2, .20, -.02, 3), (16, 0, .17, 0, 0)):
        last_tilt[0] = CAMERA.pitch_rad
        start, corners = time.time(), find(drawn(tilt, roll, x, y, yaw))
        took = time.time() - start
        if corners is None:
            print("tilt", tilt, "roll", roll, "sheet NOT FOUND", "%.1f s" % took)
            worst = 99
            continue
        got = attitude(corners, (640, 480))
        worst = max(worst, abs(got[0] - tilt), abs(got[1] - roll), abs(got[2] + yaw))
        print("tilt %.1f roll %.1f sheet turned %.0f ->" % (tilt, roll, yaw), " ".join("%.1f" % v for v in got), "%.2f s" % took)
    print("worst error %.2f deg:" % worst, "OK" if worst < .8 else "BAD")
    return worst < .8


def frames():
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    rclpy.init()
    node, got = rclpy.create_node("sheet_watch"), []
    node.create_subscription(Image, "/camera/image_raw", lambda m: got.__setitem__(slice(None), [m]),
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    while True:
        end = time.time() + .35
        while time.time() < end or not got:
            rclpy.spin_once(node, timeout_sec=.05)
            if time.time() > end + 5:
                break
        if not got:
            print("camera silent", flush=True)
            continue
        m = got.pop()
        yield cv2.cvtColor(np.frombuffer(m.data, np.uint8).reshape(m.height, -1, 3)[:, :m.width], cv2.COLOR_RGB2GRAY)


def main():
    if sys.argv[1:] == ["test"]:
        sys.exit(not test())
    if sys.argv[1:] != ["tilt"]:
        sys.exit(__doc__)
    for grey in frames():
        corners = find(grey)
        if corners is None:
            print("no sheet", flush=True)
        else:
            print("tilt %.1f roll %.1f heading %.1f height %.1f ahead %.1f left %.1f"
                  % attitude(corners, grey.shape[::-1]), flush=True)


if __name__ == "__main__":
    main()
