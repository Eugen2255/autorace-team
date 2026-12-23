"""Write a copy of the AutoRace 2026 world in which some stations cannot be recognised.

    python3 make_world.py /tmp/world.sdf --light right --hide zone flag marker lane

--light right puts the traffic light where the race rules have it. --hide changes the look of a
station so that its detector fails, while the station itself stays in place:
  zone    the braking zone has the colour of the road
  lane    both tapes are covered for 0.9 m at the entry of the zigzag
  marker  the marker of the occupied cell is violet, and too narrow for the lidar's threshold
  flag    the flag of the barrier is blue and ends below the lidar's scan plane
--dim 0.6 leaves so much of the light in the room; the lamps of the traffic light shine as before.
The copy always has the walls of a room. Without them no beam of the lidar comes back while the
robot stands on a speed bump with its nose up, and robocar_runtime does not let it drive on.
"""

import argparse
import math
from pathlib import Path
import re

from ament_index_python.packages import get_package_share_directory


LANE_Y = -1.74  # the light is mirrored across the middle of the start straight
ROAD = (.10, .12, .13)
ROOM_X, ROOM_Y = 3.6, 3.3  # half of the room, the track is in the middle


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"The world has changed: {text.count(old)} x {old!r}")
    return text.replace(old, new)


def colours(r, g, b):
    return f"<ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>"


def model(text, name):
    found = re.search(rf'<model name="{name}">.*?</model>', text, re.S)
    if found is None:
        raise ValueError(f"No model {name}")
    return found.group()


def dimmed(text, share):
    for kind, level in (("ambient", .75), ("diffuse", .9)):
        old = f"<{kind}>{level} {level} {level} 1</{kind}>"
        text = replace(text, old, old.replace(str(level), f"{share * level:.4f}"))
    return text


def light_on_the_right(text):
    for name, x, y in (("traffic_light", "-0.57", "-1.31"), ("light_red", "-0.6004", "-1.3199"),
                       ("light_yellow", "-0.6004", "-1.3199"), ("light_green", "-0.6004", "-1.3199")):
        old = model(text, name)
        new = replace(old, f"<pose>{x} {y}", f"<pose>{x} {2*LANE_Y - float(y):.4f}")
        new = replace(new, "0 0 -1.256637</pose>", f"0 0 {1.256637 - math.pi:.6f}</pose>")
        text = replace(text, old, new)
    return text


def hide_zone(text):
    return replace(text, "<ambient>0.23 0.168 0.09 1</ambient><diffuse>0.23 0.168 0.09 1</diffuse>",
                   colours(*ROAD))


def hide_marker(text):
    old = model(text, "parking_marker")
    new = replace(old, "0.120 0.180 0.200", "0.024 0.024 0.200", 2)
    new = replace(new, colours("0.08", "0.72", "0.42"), colours(.5, .1, .6))
    return replace(text, old, new)


def hide_flag(text):
    old = model(text, "gate_boom")
    new = replace(old, "<pose>0 -0.34 0.06 0 0 0</pose>", "<pose>0 -0.34 0.03 0 0 0</pose>", 2)
    new = replace(new, "<size>0.004 0.05 0.12</size>", "<size>0.004 0.05 0.06</size>", 2)
    for red in (colours("0.96", "0.08", "0.04"), colours("0.96", "0.12", "0.04")):
        new = new.replace(red, colours(.05, .15, .8))
    return replace(text, old, new)


def hide_lane(text):
    plate = f"""    <model name="cover">
      <static>true</static><pose>2.02 1.40 0.0045 0 0 0</pose>
      <link name="body"><visual name="plate">
        <geometry><box><size>1.0 0.9 0.001</size></box></geometry>
        <material>{colours(*ROAD)}<specular>0 0 0 1</specular></material>
      </visual></link>
    </model>
  </world>"""
    return replace(text, "  </world>", plate)


def with_walls(text):
    walls = "".join(f"""
      <link name="wall_{number}"><pose>{x} {y} 0.5 0 0 0</pose>
        <collision name="col"><geometry><box><size>{long} {wide} 1</size></box></geometry></collision>
        <visual name="vis"><geometry><box><size>{long} {wide} 1</size></box></geometry>
          <material>{colours(.35, .36, .38)}</material></visual></link>"""
                    for number, (x, y, long, wide) in enumerate((
                        (ROOM_X, 0, .1, 2 * ROOM_Y), (-ROOM_X, 0, .1, 2 * ROOM_Y),
                        (0, ROOM_Y, 2 * ROOM_X, .1), (0, -ROOM_Y, 2 * ROOM_X, .1))))
    return replace(text, "  </world>", f"""    <model name="room">
      <static>true</static>{walls}
    </model>
  </world>""")


HIDE = {"zone": hide_zone, "lane": hide_lane, "marker": hide_marker, "flag": hide_flag}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--light", choices=("left", "right"), default="left")
    parser.add_argument("--hide", nargs="*", choices=tuple(HIDE), default=())
    parser.add_argument("--dim", type=float, default=1.)
    args = parser.parse_args()
    worlds = Path(get_package_share_directory("robot_bringup")) / "worlds"
    text = with_walls((worlds / "autorace_2026.sdf").read_text())
    if args.light == "right":
        text = light_on_the_right(text)
    for station in args.hide:
        text = HIDE[station](text)
    if args.dim != 1.:
        text = dimmed(text, args.dim)
    args.output.write_text(text)


if __name__ == "__main__":
    main()
