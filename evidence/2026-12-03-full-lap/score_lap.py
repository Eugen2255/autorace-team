"""Verify a continuous AutoRace lap against the world geometry and ROS evidence."""

import argparse
import json
from pathlib import Path
import runpy

import cv2
import numpy as np


STAGES = (
    "start/waiting_green", "start/accelerating", "start/braking", "start/stopped",
    "to_bumps", "bumps", "to_roadworks", "roadworks", "to_parking",
    "parking/survey_turn", "parking/selecting", "parking/align_approach",
    "parking/approach_cell", "parking/turn_into_cell", "parking/entering",
    "parking/parked", "parking/reversing", "parking/align_exit", "parking/returning",
    "to_gate", "gate/approach", "gate/waiting_gate", "gate/to_finish", "finished",
)


def signed(mask, scale):
    return (cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            - cv2.distanceTransform(1-mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)) / scale


def events(run, key, value, after=0.):
    return next(t for t, name in run[key] if name == value and t >= after)


def sample_window(rows, begin, end):
    return rows[(rows[:, 0] >= begin) & (rows[:, 0] < end)]


def bay_name(occupied):
    return "right" if occupied == "left" else "left"


def verify(run, mesh, geometry, axle_only=False):
    if run["outcome"] != "finished":
        raise ValueError(f"Incomplete lap: {run['outcome']}")
    stage = {value: events(run, "stage", value) for value in STAGES}
    if any(stage[a] >= stage[b] for a, b in zip(STAGES, STAGES[1:])):
        raise ValueError("Incorrect stage order")
    poses = np.asarray(run["poses"])
    cmd = np.asarray(run["commands"])
    odom = np.asarray(run["odom"])
    bump_rows = sample_window(poses, stage["bumps"], stage["to_roadworks"])
    roadwork_rows = sample_window(poses, stage["roadworks"], stage["to_parking"])
    footprint = geometry["chassis_polygon"]

    def minimum_zone_margin(rows, corners):
        points = np.concatenate([footprint(x, y, yaw) for _, x, y, _, yaw, _ in rows])
        lo, hi = np.asarray(corners)
        return min(float((points-lo).min()), float((hi-points).min()))

    def zero_window(begin, end, name):
        elapsed = sample_window(odom, begin, end)
        if len(elapsed) < 8 or abs(elapsed[:, 1:]).max() > .005:
            raise ValueError(f"Missing stationary interval {name}")
        return sample_window(poses, begin, end)

    start_motion = next(t for t, v, _ in cmd if v > .005)
    green = events(run, "signal", "green")
    if start_motion <= green or np.any(abs(cmd[cmd[:, 0] < green, 1:]) > .001):
        raise ValueError("Moved before the camera confirmed green")
    braked = zero_window(stage["start/stopped"]+.20, stage["to_bumps"]-.08, "braking")
    brake_margin = minimum_zone_margin(braked, [[1.12, -2.065],[1.48, -1.415]])
    axle_margin = min(braked[:, 1].min()-1.12, 1.48-braked[:, 1].max())

    bumps = []
    for y in (-.47, .21):
        at = bump_rows[(abs(bump_rows[:, 2]-y)<.115) & (bump_rows[:, 1]>1.75)]
        bumps.append(float(at[:, 3].max()))
    if not all(value > .008 for value in bumps):
        raise ValueError("Missing one or both bump crests")

    left_first = run["first"] == "left"
    first_seen = run["first_block"][-1][1]
    if first_seen != run["first"]:
        raise ValueError("Wrong first roadworks block")
    obstacles = []
    for i, x in enumerate((-.19,-.68,-1.17)):
        left = left_first if i % 2 == 0 else not left_first
        nearer = run.get("blocks_nearer", 0.)
        y = 1.532 + nearer if left else 1.908 - nearer
        row = roadwork_rows[np.argmin(abs(roadwork_rows[:, 1]-x))]
        if (row[2] > y) != left:
            raise ValueError(f"Passed block {i+1} on the occupied side")
        obstacles.append((x, y, .0425, .09))
    occupied = run["occupied"]
    chosen = bay_name(occupied)
    if run["free_cell"][-1][1] != chosen:
        raise ValueError("Wrong parking cell")
    obstacles.append((-1.22 if occupied=="left" else -.68, .85, .06, .09))
    held = zero_window(stage["parking/parked"]+.20, stage["parking/reversing"]-.08, "parking")
    bay = [[-1.49, .48],[-.96, 1.17]] if chosen == "left" else [[-.94, .48],[-.41, 1.17]]
    parking_margin = minimum_zone_margin(held, bay)
    entering = sample_window(cmd, stage["parking/entering"]+.12, stage["parking/parked"]-.08)
    reversing = sample_window(cmd, stage["parking/reversing"]+.12, stage["parking/align_exit"])
    if entering[:, 1].min() < 0 or entering[:, 1].max() < .03 or reversing[:, 1].min() > -.03:
        raise ValueError("Missing forward parking entry or reverse exit")

    waiting = zero_window(stage["gate/waiting_gate"]+.20, run["triggers"]["gate_open_requested"],
                          "gate")
    gate_margin = min(footprint(x, y, yaw)[:, 0].min() + .618 for _, x, y, _, yaw, _ in waiting)
    # A flag that the camera cannot recognise is never reported open: then only the arm counts.
    seen = [t for t, name in run["barrier"] if name == "open" and t >= stage["gate/waiting_gate"]]
    open_seen = seen[0] if seen else run["triggers"]["gate_open_requested"]
    if open_seen >= stage["gate/to_finish"] or np.any(
        abs(sample_window(cmd, stage["gate/waiting_gate"]+.20, open_seen)[:, 1:]) > .001
    ):
        raise ValueError("Moved before the gate lift was confirmed")

    exit_hold = zero_window(stage["finished"]+.20, poses[-1, 0]+.1, "finish")
    finish_margin = min(footprint(x, y, yaw)[:, 0].min()+1.384 for _, x, y, _, yaw, _ in exit_hold)
    max_step = np.linalg.norm(np.diff(poses[:, 1:3], axis=0), axis=1).max()
    if not (max_step < .036 and abs(poses[0, 1]+1.42) < .012
            and abs(poses[0, 2]+1.74-run.get("aside", 0.)) < .012 and abs(poses[-1, 2]+1.74) < .09):
        raise ValueError("Motion trace has discontinuities or unexpected endpoints")

    road = geometry["surface"](mesh, 1)
    parking = geometry["surface"](mesh, 7)
    white = geometry["longitudinal_tape"](geometry["surface"](mesh, 2), 2.44)
    yellow = geometry["longitudinal_tape"](geometry["surface"](mesh, 3), 1.75)
    road_with_bay = road | parking | geometry["surface"](mesh, 9) | geometry["surface"](mesh, 14)
    station = road_with_bay & (~(white | yellow)).astype(np.uint8)
    points_to_pixels = geometry["pixels"]
    lo, hi = points_to_pixels(np.array([[-.96, .48],[-.94, 1.17]]))
    cv2.rectangle(station, tuple(lo), tuple(hi), 0, -1)
    free = np.ones_like(road)
    for x, y, hx, hy in obstacles:
        lo, hi = points_to_pixels(np.array([[x-hx, y-hy],[x+hx, y+hy]]))
        cv2.rectangle(free, tuple(lo), tuple(hi), 0, -1)

    margin = geometry["clearances"](poses, signed(station, geometry["SCALE"]))
    obstacle_margin = geometry["clearances"](poses, signed(free, geometry["SCALE"]))
    data = {
        "first": first_seen, "occupied": occupied, "selected": chosen, "samples": len(poses),
        "sim_time_s": round(stage["finished"], 3),
        "peak_speed_mps": round(float(odom[:, 1].max()), 4),
        "brake_zone_clearance_m": round(brake_margin, 4),
        "brake_zone_axle_clearance_m": round(float(axle_margin), 4),
        "bump_max_z_m": [round(v, 4) for v in bumps],
        "parking_clearance_m": round(parking_margin, 4),
        "gate_stop_line_gap_m": round(float(gate_margin),4),
        "gate_stationary_s": round(float(waiting[-1, 0] - waiting[0, 0]), 3),
        "finish_gap_m": round(float(finish_margin), 4),
        "min_lane_clearance_m": round(float(margin.min()), 4),
        "lane_or_station_touch_samples": int((margin <= 0).sum()),
        "min_obstacle_clearance_m": round(float(obstacle_margin.min()), 4),
        "obstacle_touch_samples": int((obstacle_margin <= 0).sum()),
        "max_pose_step_m": round(float(max_step), 4),
        "worst_clearance_pose": poses[margin.argmin(), :3].round(5).tolist(),
    }
    if min(axle_margin if axle_only else brake_margin, parking_margin, gate_margin, finish_margin) <= .015:
        raise ValueError(f"Station clearance failed: {data}")
    if data["lane_or_station_touch_samples"] or data["obstacle_touch_samples"]:
        raise ValueError(f"Contact detected: {data}")
    return data, (road, parking, white, yellow), obstacles


def plot(records, geometry, destination):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, len(records), figsize=(6*len(records),5.6), squeeze=False,
                             layout="constrained")
    for ax, (run, result, (road, parking, white, yellow), obstacles) in zip(axes.flat, records):
        palette = np.full((*road.shape,3), [226,231,235], dtype=np.uint8)
        palette[road != 0] = [80,91,98]
        palette[parking != 0] = [62,106,137]
        palette[white] = [254,254,254]
        palette[yellow] = [248,203,47]
        x, y = geometry["ORIGIN"]
        h, w = road.shape
        scale = geometry["SCALE"]
        ax.imshow(palette, origin="lower", extent=[x,x+w/scale,y,y+h/scale])
        for xb,yb,hx,hy in obstacles:
            ax.add_patch(Rectangle((xb-hx,yb-hy),2*hx,2*hy,fc="#a06422"))
        p = np.asarray(run["poses"])
        ax.plot(p[:,1],p[:,2],c="#63e8f4",lw=2)
        ax.scatter(p[0,1],p[0,2],marker="o",s=32,c="#e5f3ad",zorder=4,label="Старт")
        ax.scatter(p[-1,1],p[-1,2],marker="s",s=32,c="#fa9213",zorder=4,label="Финиш")
        first = "слева" if result["first"]=="left" else "справа"
        cell = "левая" if result["selected"]=="left" else "правая"
        ax.set(xlabel="X, м",ylabel="Y, м",title=f"Блок {first} · свободна {cell} клетка")
        ax.legend(loc="lower center",ncol=2)
    fig.savefig(destination,dpi=135)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--axle-only", action="store_true",
                        help="the braking zone was hidden: as in the rules, only the driving "
                             "axle has to stand in it, not the whole robot")
    args = parser.parse_args()
    geometry = runpy.run_path(str(Path(__file__).resolve().parents[1]/
                                  "2026-12-02-pr13-course"/"score_course.py"))
    records = []
    for path in args.runs:
        run = json.loads(path.read_text())
        records.append((run,*verify(run,args.meshes,geometry,args.axle_only)))
    print(json.dumps([record[1] for record in records],ensure_ascii=False,indent=2))
    if args.plot:
        plot(records,geometry,args.plot)


if __name__ == "__main__":
    main()
