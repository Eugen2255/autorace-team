"""The blocks of the real track in Gazebo: real_blocks.py LAYOUT WORLD_IN WORLD_OUT RUN_LAP_IN RUN_LAP_OUT

run_lap.py puts the blocks into their places too, so its copy gets the same places.
"""
from pathlib import Path
import re
import sys

# Measured by the lidar on 24 December 2026. Each block: x from, x to, y of its inner face, and the side it reaches to.
AFTERNOON = {"work_block_1": (-.659, -.534, 1.842, 1), "work_block_2": (-1.068, -.943, 1.568, -1),
             "work_block_3": (-1.484, -1.359, 1.845, 1)}
# Where they stood in the whole lap of the evening, by the lidar on the true way of the robot.
EVENING = {"work_block_1": (-.489, -.390, 1.860, 1), "work_block_2": (-.936, -.839, 1.583, -1),
           "work_block_3": (-1.269, -1.176, 1.856, 1)}


def mirror(blocks):
    """The same with the first block on the left: the middle of the lane is at y = 1.72."""
    return {name: (x0, x1, round(3.44 - y, 3), -side) for name, (x0, x1, y, side) in blocks.items()}


LAYOUTS = {
    # When people pushed the robot around the track, an hour before its own drives.
    "noon": {"work_block_1": (-.452, -.345, 1.78, 1), "work_block_2": (-.963, -.835, 1.60, -1),
             "work_block_3": (-1.398, -1.29, 1.78, 1)},
    # Where the robot saw them in the drive that failed, by its own odometry. Its place was 11 cm off.
    "afternoon": AFTERNOON,
    # The same blocks after the place of the robot has been corrected by the lane.
    "corrected": {"work_block_1": (-.518, -.393, 1.904, 1), "work_block_2": (-.953, -.828, 1.625, -1),
                  "work_block_3": (-1.345, -1.220, 1.952, 1)},
    "mirrored": mirror(AFTERNOON),
    "evening": EVENING,
    "evening-mirrored": mirror(EVENING),
}
WIDE = .25
SIZE = "0.085 0.180 0.200"  # of a block in the world of the course

layout, world_in, world_out, run_in, run_out = sys.argv[1:]
world, places = Path(world_in).read_text(), {}
for name, (x0, x1, face, side) in LAYOUTS[layout].items():
    x, y = places[name] = round((x0 + x1) / 2, 4), round(face + side * WIDE / 2, 4)
    block = re.search(rf'<model name="{name}">.*?</model>', world, re.S).group()
    assert SIZE in block, name
    moved = re.sub(r"<pose>[^<]*</pose>", f"<pose>{x} {y} 0 0 0 0</pose>",
                   block.replace(SIZE, f"{x1 - x0:.3f} {WIDE} 0.200"), count=1)
    world = world.replace(block, moved)
Path(world_out).write_text(world)

run = Path(run_in).read_text()
script = re.search(r'NEARER_BLOCKS = """.*?"""', run, re.S).group()
run = run.replace(script, f'''NEARER_BLOCKS = """
from referee_console import sim_track_control as t
put, at = t._set_pose, {places}
t._set_pose = lambda name, x, y, z, **turn: put(name, *(at[name] if name in at else (x, y)), z, **turn)
t.main()
"""''')
Path(run_out).write_text(run.replace("NEARER_BLOCKS.format(args.blocks_nearer)", "NEARER_BLOCKS"))
print(places)
