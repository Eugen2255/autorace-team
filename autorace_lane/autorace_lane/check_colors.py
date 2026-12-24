"""Check that the nodes recognise the things of the track in the pictures of the real camera.

ros2 run autorace_lane check_colors

The limits fit the light of 24 December 2026 on the real track. Calibrate the camera first. Then
put the robot where it meets each thing and enter the name of the thing:

  lane              both tapes, on a straight
  red yellow green  the lamp that is lit, from the start line
  zone              the near edge of the braking zone, 0.2 to 0.7 m from the drive axle
  line              the stop line, 0.15 to 0.65 m from the drive axle
  closed open       the flag of the barrier, from the stop line
  marker            the marker of the occupied parking cell, about a metre away

The motors are not needed. The program tells whether the nodes recognise the thing, and how much
darker or brighter the picture may become before they do not. It keeps a picture of each thing:
after a change of the limits check them all again without the robot, with --pictures FOLDER.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import time

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
import yaml

from .calibrate_camera import take_pictures
from .camera_model import CAMERA_PARAMETERS, CameraModel
from .detector import DetectorConfig, detect
from .gate_finish import gate_position, stop_line_distance
from .inspect_frames import detector_config
from .parking import marker_colors, marker_mask
from .start_brake import LAMP_HUES, StartBrakeConfig, braking_entry_distance, signal_color


# Each thing that can be checked and where its colour limits are.
LIMITS = {
    "lane": "yellow_lower, white_lower and tape_brightness_share in config/robocar_real.yaml",
    **dict.fromkeys(LAMP_HUES, "LAMP_HUES and LIT_V in start_brake.py"),
    "zone": "ZONE_HSV in start_brake.py",
    "line": "LINE_HSV in gate_finish.py",
    **dict.fromkeys(("closed", "open"), "gate_position() in gate_finish.py"),
    "marker": "MARKER_HSV in parking.py",
}
BRIGHTNESS = np.geomspace(1 / 3, 3, 45)  # factors that are tried, 5 % apart
TO_SPARE = 1.15  # less than this between the picture and a limit is worth a warning
MARKER_PX = 25  # the least height of a marker in the picture
PICTURES = 10  # looked at for each thing


@dataclass(frozen=True)
class Settings:
    detector: DetectorConfig
    camera: CameraModel
    start: StartBrakeConfig
    marker_colors: tuple


def read_settings(*files):
    """Settings of the nodes from ROS parameter files. A later file wins, as in the launch."""
    detector, lap = {}, {}
    for path in files:
        content = yaml.safe_load(Path(path).read_text())
        for node, values in (("lane_detector", detector), ("autorace_lap", lap)):
            for section in ("/**", node):
                values.update(content.get(section, {}).get("ros__parameters", {}))
    camera = CameraModel(**{field: lap[name] for name, field in CAMERA_PARAMETERS.items()
                            if name in lap})
    start = StartBrakeConfig(
        camera_height_m=camera.height_m, camera_forward_m=camera.forward_m,
        camera_pitch_rad=camera.pitch_rad, camera_focal_width_ratio=camera.focal_width_ratio)
    return Settings(detector_config(detector), camera, start,
                    marker_colors(lap.get("parking_marker_colors", ["green"])))


def has_marker(bgr, color):
    """Whether something upright of this colour is in the picture."""
    _, _, blobs, _ = cv2.connectedComponentsWithStats(marker_mask(bgr, (color,)))
    _, _, width, height, area = blobs[1:].T
    return bool(np.any((height >= MARKER_PX) & (height >= .7 * width)
                       & (area >= .5 * width * height)))


def look(thing, bgr, settings):
    """Whether the nodes recognise the thing in the picture, and what they see, as text."""
    if thing == "lane":
        reason = detect(bgr, settings.detector).reason
        return reason == "ok", "both tapes" if reason == "ok" else reason
    if thing == "marker":
        colors = [color for color in settings.marker_colors if has_marker(bgr, color)]
        return bool(colors), " and ".join(colors) or "nothing"
    if thing in ("zone", "line"):
        distance = (braking_entry_distance(bgr, settings.start) if thing == "zone"
                    else stop_line_distance(bgr, settings.camera))
        return distance is not None, "nothing" if distance is None else f"{distance:.2f} m away"
    if thing in LAMP_HUES:
        seen = signal_color(bgr)
        return seen == thing or {seen, thing} == {"red", "yellow"}, seen
    seen = gate_position(bgr)
    return seen == thing, seen or "nothing"


def rescaled(thing, bgr, factor):
    """The picture as bright as stated. The middle of a lit lamp stays white in a darker one too."""
    scaled = cv2.convertScaleAbs(bgr, alpha=factor)
    return np.where(bgr >= 240, bgr, scaled) if thing in LAMP_HUES else scaled


def brightness_range(thing, bgr, settings):
    """The least and the greatest factor of the brightness with which the thing is recognised.

    For a recognised thing they enclose 1. For another one both are the factor nearest to 1
    that would help, or the result is None.
    """
    good = [look(thing, rescaled(thing, bgr, factor), settings)[0] for factor in BRIGHTNESS]
    now = len(BRIGHTNESS) // 2
    if not good[now]:
        helpful = BRIGHTNESS[good]
        if not len(helpful):
            return None
        nearest = helpful[np.argmin(abs(np.log(helpful)))]
        return nearest, nearest
    low = high = now
    while low > 0 and good[low - 1]:
        low -= 1
    while high < len(good) - 1 and good[high + 1]:
        high += 1
    return BRIGHTNESS[low], BRIGHTNESS[high]


def judge(thing, pictures, settings):
    """Look for the thing in pictures of the same view: recognised in all, the worst one, text."""
    seen = [look(thing, picture, settings) for picture in pictures]
    count = sum(good for good, _ in seen)
    worst = next((i for i, (good, _) in enumerate(seen) if not good), 0)
    limits = brightness_range(thing, pictures[worst], settings)
    share = f" in {count} of {len(pictures)} pictures" if len(pictures) > 1 else ""
    if count == len(pictures):
        low, high = limits
        text = (f"{thing}: recognised{share}, {seen[0][1]}. The picture may be from {low:.2f} to "
                f"{high:.2f} times as bright.")
        if min(1 / low, high) < TO_SPARE:
            text += f"\n  WARNING: that is little to spare. The limits: {LIMITS[thing]}."
        return True, pictures[worst], text
    text = (f"{thing}: NOT recognised" + (f", only{share}" if count else "")
            + f". The nodes see: {seen[worst][1]}.\n  ")
    if limits is None:
        text += ("Another brightness does not help: the colour is not the expected one, or the "
                 "thing is not where the nodes look for it.")
    else:
        text += (f"It would be in a picture {limits[0]:.2f} times as bright: divide the limits of "
                 f"the brightness V by {limits[0]:.2f}.")
    return False, pictures[worst], f"{text}\n  The limits: {LIMITS[thing]}."


def check_camera(topic, folder, settings):
    """Ask what the robot looks at and check it; return the last verdict on each thing."""
    rclpy.init(args=[])
    node = rclpy.create_node("check_colors")
    verdicts, number = {}, 0
    print("Things:", *LIMITS)
    try:
        while True:
            thing = input("What does the robot look at? (q to finish) ").strip().lower()
            if thing == "q":
                break
            if thing not in LIMITS:
                print("  Enter one of:", *LIMITS)
                continue
            pictures = take_pictures(node, topic, PICTURES, encoding="bgr8")
            if not pictures:
                print(f"  No pictures on {topic}: does the camera run in this ROS_DOMAIN_ID?")
                continue
            verdicts[thing], picture, text = judge(thing, pictures, settings)
            print(text)
            number += 1
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{number:02d}-{thing}.png"), picture)
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if number:
        print(f"The pictures are in {folder}")
    return verdicts


def check_folder(folder, settings):
    """The same with saved pictures. The name of the thing is in the name of the file."""
    verdicts = {}
    for path in sorted(folder.glob("*.png")):
        thing, picture = re.sub(r"[\d_-]+", "", path.stem), cv2.imread(str(path))
        if thing not in LIMITS or picture is None:
            print(f"{path.name}: skipped, its name is not like 01-lane.png")
            continue
        good, _, text = judge(thing, [picture], settings)
        verdicts[thing] = good and verdicts.get(thing, True)
        print(f"{path.name}: {text}")
    return verdicts


def summary(verdicts):
    lines = []
    for title, things in (
        ("Recognised", [thing for thing, good in verdicts.items() if good]),
        ("NOT recognised", [thing for thing, good in verdicts.items() if not good]),
        ("Not checked", [thing for thing in LIMITS if thing not in verdicts]),
    ):
        if things:
            lines.append(f"{title}: {', '.join(things)}")
    return "\n".join(lines)


def main():
    config = Path(get_package_share_directory("autorace_lane")) / "config"
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--pictures", type=Path,
                        help="Check the PNG files of this folder instead of the camera")
    parser.add_argument("--detector-params", type=Path,
                        default=config / "lane_detector_2026.yaml")
    parser.add_argument("--robot-params", type=Path, default=config / "robocar_real.yaml")
    args = parser.parse_args()
    settings = read_settings(args.detector_params, args.robot_params)
    if args.pictures:
        verdicts = check_folder(args.pictures, settings)
    else:
        verdicts = check_camera(
            args.image_topic,
            Path.home() / "color_check" / time.strftime("%Y-%m-%d-%H%M%S"), settings)
    print(summary(verdicts))


if __name__ == "__main__":
    main()
