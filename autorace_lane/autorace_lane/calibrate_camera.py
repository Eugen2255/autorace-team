"""Measure the camera of the robot with a chessboard that lies on the floor.

ros2 run autorace_lane calibrate_camera --distance 0.25

1. Print calibration/chessboard-a4.pdf at 100 % and check with a ruler that a square is 30 mm.
2. The robot stands still on a level floor, its camera is fixed for good and publishes pictures.
3. Put the sheet flat before the robot, the arrow towards it, the middle line on the axis of the
   robot. Measure in metres how far the near edge of the squares is from the axle of the drive
   wheels: this is --distance.
4. Press Enter. Then move and turn the sheet on the floor, nearer and farther, to the left and to
   the right, and press Enter for each place. Six places are enough. Measure the last one too, to
   compare it with the result. Enter q to finish.

The program prints the camera settings for config/robocar_real.yaml. They describe the camera as
the other nodes see it: a pinhole that looks straight ahead, with its centre in the middle of the
picture. How well this suits the real camera is printed too, in millimetres on the floor.
"""

import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .camera_model import CAMERA_PARAMETERS, CameraModel


ACROSS, ALONG = 4, 7  # inner corners of the printed board: it has 5 x 8 squares
SQUARE_M = .030
MIN_PLACES = 3
LOOK_AHEAD_M = .30  # from the camera to the part of the floor that matters most
# The search for the board: the floor before the camera seen from above, in metres.
NEAR_M, FAR_M, SIDE_M, PIXELS_PER_M = .05, .65, .36, 1000
TILTS_DEG = 0, 5, -5, 10  # of the camera against the expected one
EDGE_PX = 3  # a board that reaches the edge of the picture may be cut
# The corners of a flat board fit a perspective view. A bent sheet, or a wrong one, does not.
MAX_BEND_PX = 2.5
# The nodes know neither of the two turns. In the model of a lap the robot stays in the lane with
# somewhat more than this.
MAX_ROLL_RAD, MAX_YAW_RAD = math.radians(2), math.radians(3)
MAX_PICTURE_ERROR_PX = 1.5
PICTURES = 5  # looked at for each place


@dataclass(frozen=True)
class Calibration:
    camera: CameraModel  # what the nodes need
    yaw_rad: float  # the camera looks so far to the left of the way ahead
    roll_rad: float
    picture_error_px: float
    floor_error_m: np.ndarray  # of the camera model at each corner of each place
    places_m: np.ndarray  # middle of the near edge of the squares, ahead of the axle and left


def board_corners(square_m):
    """Inner corners in the frame of the board, row by row from the near one, left to right.

    The origin is the middle of the near edge of the squares, x goes away from the robot.
    """
    along, across = np.mgrid[1:ALONG + 1, 1:ACROSS + 1]
    return square_m * np.column_stack((along.ravel(), (ACROSS + 1) / 2 - across.ravel()))


def placed(points, x, y, yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[cosine, sine], [-sine, cosine]]) + (x, y)


def to_picture(floor, view, size):
    """Pixels of points on the floor, given ahead and to the left of the point under the camera.

    The view is the focal length as a share of the picture width, the height, pitch and roll.
    """
    focal, height, pitch, roll = view
    width, rows = size
    x, y = floor.T
    depth = x * math.cos(pitch) + height * math.sin(pitch)
    down = (height * math.cos(pitch) - x * math.sin(pitch)) / depth
    right = -y / depth
    u = right * math.cos(roll) + down * math.sin(roll)
    v = down * math.cos(roll) - right * math.sin(roll)
    return np.column_stack((width * (.5 + focal * u) - .5, rows / 2 + width * focal * v - .5))


def view_of(camera):
    return np.array([camera.focal_width_ratio, camera.height_m, camera.pitch_rad, 0.])


def find_board(grey, camera=CameraModel()):
    """Pixels of the inner corners in the order of board_corners(), or None."""
    for tilt in TILTS_DEG:
        corners = find_from_above(
            grey, replace(camera, pitch_rad=camera.pitch_rad + math.radians(tilt)))
        if corners is not None:
            return corners
    return None


def find_from_above(grey, camera):
    """Look for the board in the picture turned into a view from above.

    From the camera the far squares are only a few pixels high. Seen from above they are as
    large as the near ones, even if the camera is tilted a little otherwise than expected.
    """
    size = grey.shape[1], grey.shape[0]
    floor = np.array([(FAR_M, SIDE_M), (FAR_M, -SIDE_M), (NEAR_M, -SIDE_M), (NEAR_M, SIDE_M)])
    wide, high = round(2 * SIDE_M * PIXELS_PER_M), round((FAR_M - NEAR_M) * PIXELS_PER_M)
    above = np.array([(0, 0), (wide, 0), (wide, high), (0, high)], np.float32)
    to_above = cv2.getPerspectiveTransform(
        to_picture(floor, view_of(camera), size).astype(np.float32), above)
    top_view = cv2.warpPerspective(grey, to_above, (wide, high), flags=cv2.INTER_CUBIC,
                                   borderValue=128)
    found, corners = cv2.findChessboardCornersSB(
        top_view, (ACROSS, ALONG), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not found:
        return None
    # OpenCV may return (N, 2) or (N, 1, 2). The transform needs two channels.
    grid = cv2.perspectiveTransform(
        corners.reshape(-1, 1, 2), np.linalg.inv(to_above)).reshape(ALONG, ACROSS, 2)
    if grid[0, :, 1].mean() < grid[-1, :, 1].mean():
        grid = grid[::-1]  # the near row is lower in the picture
    across, along = grid[0, -1] - grid[0, 0], grid[-1, 0] - grid[0, 0]
    if across[0] * along[1] - across[1] * along[0] > 0:
        grid = grid[:, ::-1]
    corners = grid.reshape(-1, 2)
    if (corners.min() < EDGE_PX or (corners.max(axis=0) > np.array(size) - 1 - EDGE_PX).any()
            or bend(corners) > MAX_BEND_PX):
        return None
    return corners


def bend(corners):
    """How far the corners are from a perspective view of the flat board, pixels."""
    board = board_corners(1.)
    to_corners, _ = cv2.findHomography(board, corners)
    if to_corners is None:
        return math.inf
    flat = cv2.perspectiveTransform(board[None], to_corners)[0]
    return float(np.linalg.norm(flat - corners, axis=1).max())


def lay_out(corners, board, view, size):
    """Rough place of the board on the floor: x, y and yaw before the camera."""
    camera = CameraModel(view[1], 0., 0., view[2], view[0])
    seen = [camera.road_point((u + .5) / size[0], (v + .5) / size[1], size[1] / size[0])
            for u, v in corners]
    if None in seen:
        raise ValueError("The board seems to stand above the floor")
    seen = np.array(seen)
    middle, centre = seen.mean(axis=0), board.mean(axis=0)
    a, b = board - centre, seen - middle
    yaw = math.atan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))
    return *(middle - placed(centre[None], 0., 0., yaw)[0]), yaw


def fit(places, size, square_m, camera):
    """Fit the view and the places of the board on the floor to the corners in the pictures."""
    board, view = board_corners(square_m), view_of(camera)
    guess = np.concatenate([view, *(lay_out(corners, board, view, size) for corners in places)])

    def errors(values):
        return np.concatenate([
            (to_picture(placed(board, *place), values[:4], size) - corners).ravel()
            for place, corners in zip(values[4:].reshape(-1, 3), places)])

    values, now, damping = guess, errors(guess), 1e-3
    for _ in range(100):
        steps = 1e-6 * np.eye(len(values))
        slope = np.column_stack([(errors(values + step) - errors(values - step)) / 2e-6
                                 for step in steps])
        normal = slope.T @ slope
        change = np.linalg.solve(normal + damping * np.diag(np.diag(normal)), -slope.T @ now)
        new = errors(values + change)
        if new @ new < now @ now:
            done = now @ now - new @ new < 1e-9 * (now @ now)
            values, now, damping = values + change, new, damping / 5
            if done:
                break
        else:
            damping *= 5
            if damping > 1e9:
                break
    return values[:4], values[4:].reshape(-1, 3), math.sqrt(now @ now / (len(now) / 2))


def calibrate(places, size, distance_m, square_m=SQUARE_M, camera=CameraModel()):
    """The camera from the corners of the board at several places, the first of them measured."""
    (focal, height, pitch, roll), boards, picture_error = fit(places, size, square_m, camera)
    x, y, board_yaw = boards[0]
    yaw = -board_yaw  # the board lies straight before the robot
    lens = np.array([distance_m, 0.]) - placed(np.array([[x, y]]), 0., 0., yaw)[0]
    # The nodes know no yaw of the camera: let them be right where they look.
    lateral = lens[1] + math.sin(yaw) * LOOK_AHEAD_M
    model = CameraModel(*map(float, (height, lens[0], lateral, pitch, focal)))
    corners, off = board_corners(square_m), []
    for pixels, place in zip(places, boards):
        true = placed(placed(corners, *place), *lens, yaw)
        seen = [model.road_point((u + .5) / size[0], (v + .5) / size[1], size[1] / size[0])
                for u, v in pixels]
        off.append(np.linalg.norm(np.array(seen) - true, axis=1))
    return Calibration(model, float(yaw), float(roll), picture_error, np.array(off),
                       placed(boards[:, :2], *lens, yaw))


def report(result):
    """The settings and what is wrong with them, as text."""
    off = 1000 * result.floor_error_m
    lines = ["Put these lines into config/robocar_real.yaml:", ""]
    lines += [f"    {name}: {getattr(result.camera, field):.5f}"
              for name, field in CAMERA_PARAMETERS.items()]
    lines += ["", f"With them the nodes see the squares {off.mean():.1f} mm away from their places "
              f"on average and {off.max():.0f} mm at most.",
              "The near edge of the squares lay so far ahead of the axle and to the left of the "
              "middle, metres:"]
    lines += [f"    {number}: {ahead:.3f} {left:+.3f}"
              for number, (ahead, left) in enumerate(result.places_m, 1)]
    lines.append("Compare one of them, not the first, with a ruler.")
    if abs(result.roll_rad) > MAX_ROLL_RAD:
        roll = math.degrees(abs(result.roll_rad))
        lines.append(f"WARNING: the camera is rolled by {roll:.1f} deg. The nodes expect a level "
                     "one: straighten it and measure again.")
    if abs(result.yaw_rad) > MAX_YAW_RAD:
        yaw, side = math.degrees(abs(result.yaw_rad)), "left" if result.yaw_rad > 0 else "right"
        lines.append(f"WARNING: the camera looks {yaw:.1f} deg to the {side}. Turn it straight "
                     "ahead, or put the first sheet straight.")
    if result.picture_error_px > MAX_PICTURE_ERROR_PX:
        lines.append(f"WARNING: the corners do not fit, {result.picture_error_px:.1f} px. Is the "
                     "sheet flat, has the robot moved?")
    return "\n".join(lines)


def take_pictures(node, topic, count=PICTURES, timeout_s=5., encoding="mono8"):
    """Pictures taken from now on: a new subscription does not get the old ones."""
    messages = []
    subscription = node.create_subscription(
        Image, topic, messages.append, qos_profile_sensor_data)
    deadline = time.monotonic() + timeout_s
    while len(messages) < count and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.1)
    node.destroy_subscription(subscription)
    return [CvBridge().imgmsg_to_cv2(message, encoding) for message in messages[:count]]


def first_with_board(pictures):
    for picture in pictures:
        corners = find_board(picture)
        if corners is not None:
            return picture, corners
    return None


def places_from_camera(topic, folder):
    """Ask the user to move the sheet; return the corners at each place and the picture size."""
    rclpy.init(args=[])
    node = rclpy.create_node("calibrate_camera")
    places, size = [], None
    try:
        while True:
            where = "anywhere on the floor" if places else "straight before the robot, measured"
            answer = input(f"Place {len(places) + 1}, {where}: Enter when ready, q to finish ")
            if answer.strip().lower() == "q":
                break
            pictures = take_pictures(node, topic)
            seen = first_with_board(pictures)
            if not pictures:
                print(f"  No pictures on {topic}: does the camera run in this ROS_DOMAIN_ID?")
            elif seen is None:
                print("  The board is not seen: all its squares must be in the picture, "
                      "without glare. Move the sheet and try again.")
            else:
                picture, corners = seen
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f"{len(places) + 1:02d}.png"), picture)
                size = picture.shape[1], picture.shape[0]
                places.append(corners)
                print("  Seen.")
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if places:
        print(f"The pictures are in {folder}")
    return places, size


def places_from_folder(folder):
    """The same from saved pictures; the first one shows the measured place."""
    places, size = [], None
    for number, path in enumerate(sorted(folder.glob("*.png"))):
        picture = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        corners = None if picture is None else find_board(picture)
        if corners is not None:
            size = picture.shape[1], picture.shape[0]
            places.append(corners)
        elif number == 0:
            raise ValueError(f"The board is not seen in {path}, the picture of the measured place")
        else:
            print(f"The board is not seen in {path}: skipped")
    return places, size


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance", type=float, required=True,
                        help="Metres from the axle of the drive wheels to the near edge of the "
                             "squares when the sheet lies at its first place")
    parser.add_argument("--square", type=float, default=SQUARE_M,
                        help="Side of a printed square in metres")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--pictures", type=Path,
                        help="Take the PNG files of this folder instead of the camera")
    args = parser.parse_args()
    if not .1 <= args.distance <= .6:
        parser.error("--distance is in metres, from 0.1 to 0.6")
    if not .01 <= args.square <= .06:
        parser.error("--square is in metres, from 0.01 to 0.06")
    if args.pictures:
        places, size = places_from_folder(args.pictures)
    else:
        places, size = places_from_camera(
            args.image_topic,
            Path.home() / "camera_calibration" / time.strftime("%Y-%m-%d-%H%M%S"))
    if len(places) < MIN_PLACES:
        raise SystemExit(f"The board was seen at {len(places)} places, {MIN_PLACES} are needed")
    print(report(calibrate(places, size, args.distance, args.square)))


if __name__ == "__main__":
    main()
