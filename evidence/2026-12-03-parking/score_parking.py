"""Verify the selected bay, parked footprint and return to the traffic lane."""

import argparse
import json
from pathlib import Path
import runpy

import cv2
import numpy as np


CELLS = {
    "left": np.array([[-1.49, .48], [-.96, 1.17]]),
    "right": np.array([[-.94, .48], [-.41, 1.17]]),
}
MARKERS = {"left": (-1.22, .85), "right": (-.68, .85)}


def signed_distance(mask, scale):
    return (cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            - cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)) / scale


def verify(run, geometry, meshes):
    stages = {name: t for t, name in run["stages"]}
    expected = "right" if run["occupied"] == "left" else "left"
    selected = run["cell"][-1][1] if run["cell"] else None
    if run["outcome"] != "finished" or selected != expected:
        raise ValueError(f"Incorrect outcome or cell: {run['outcome']}, {selected}")
    chronological = ("selecting", "approach_cell", "entering", "parked", "reversing", "returning", "finished")
    if any(name not in stages for name in chronological):
        raise ValueError(f"Missing parking stages: {stages}")
    if any(stages[a] >= stages[b] for a, b in zip(chronological, chronological[1:])):
        raise ValueError(f"Unexpected parking order: {stages}")

    poses = np.asarray(run["poses"])
    commands = np.asarray(run["commands"])
    odom = np.asarray(run["odom"])
    entering = commands[(commands[:, 0] >= stages["entering"]+.12) & (commands[:, 0] < stages["parked"]-.06)]
    reversing = commands[(commands[:, 0] >= stages["reversing"]+.12) & (commands[:, 0] < stages["returning"])]
    if not (len(entering) and len(reversing) and entering[:, 1].max() > .03
            and entering[:, 1].min() >= 0 and reversing[:, 1].min() < -.03):
        raise ValueError("Missing forward entry or reverse exit")

    hold_start, hold_end = stages["parked"] + .20, stages["reversing"] - .08
    held = poses[(poses[:, 0] >= hold_start) & (poses[:, 0] <= hold_end)]
    held_odom = odom[(odom[:, 0] >= hold_start) & (odom[:, 0] <= hold_end)]
    if not len(held) or not len(held_odom):
        raise ValueError("Missing settled parking interval")
    footprint = geometry["chassis_polygon"]
    held_corners = np.concatenate([footprint(*pose[1:]) for pose in held])
    lo, hi = CELLS[selected]
    parked_clearance = min((held_corners - lo).min(), (hi - held_corners).min())
    heading_error = abs(held[:, 3] - np.pi / 2).max()

    road = geometry["surface"](meshes, 1)
    bay = geometry["surface"](meshes, 7)
    white = geometry["longitudinal_tape"](geometry["surface"](meshes, 2), 2.44)
    yellow = geometry["longitudinal_tape"](geometry["surface"](meshes, 3), 1.75)
    allowed = (road | bay) & (~(white | yellow)).astype(np.uint8)
    occupied_mask = np.zeros_like(road)
    center = np.array(MARKERS[run["occupied"]])
    half_size = np.array([.06, .09])
    oblo, obhi = geometry["pixels"](np.array([center - half_size, center + half_size]))
    cv2.rectangle(occupied_mask, tuple(oblo), tuple(obhi), 1, -1)
    divlo, divhi = geometry["pixels"](np.array([[-.96, .48], [-.94, 1.17]]))
    cv2.rectangle(allowed, tuple(divlo), tuple(divhi), 0, -1)

    zeros = np.zeros(len(poses))
    rows = np.column_stack((poses[:, :3], zeros, poses[:, 3], zeros))
    road_margin = geometry["clearances"](rows, signed_distance(allowed, geometry["SCALE"]))
    obstacle_margin = geometry["clearances"](rows, signed_distance(1 - occupied_mask, geometry["SCALE"]))
    tail = commands[commands[:, 0] >= stages["finished"] + .20]
    if not len(tail):
        raise ValueError("Missing exit stop evidence")
    result = {
        "occupied": run["occupied"], "selected": selected,
        "samples": len(poses), "hold_samples": len(held),
        "parked_clearance_m": round(float(parked_clearance), 4),
        "parked_heading_error_deg": round(float(np.rad2deg(heading_error)), 2),
        "max_abs_parked_linear_mps": round(float(abs(held_odom[:, 1]).max()), 6),
        "max_abs_parked_angular_rps": round(float(abs(held_odom[:, 2]).max()), 6),
        "observed_hold_s": round(float(held[-1, 0] - held[0, 0]), 3),
        "min_station_clearance_m": round(float(road_margin.min()), 4),
        "min_marker_clearance_m": round(float(obstacle_margin.min()), 4),
        "station_touch_samples": int((road_margin <= 0).sum()),
        "marker_touch_samples": int((obstacle_margin <= 0).sum()),
        "exit_pose": poses[-1, 1:].round(5).tolist(),
        "max_abs_exit_command": round(float(np.abs(tail[:, 1:]).max()), 6),
    }
    x, y, yaw = result["exit_pose"]
    if not (
        parked_clearance > 0 and heading_error < .15
        and result["max_abs_parked_linear_mps"] < .005 and result["max_abs_parked_angular_rps"] < .025
        and result["observed_hold_s"] >= 1.75 and not result["station_touch_samples"]
        and not result["marker_touch_samples"] and x >= -.29 and abs(y - .035) < .055
        and abs(yaw) < .12 and result["max_abs_exit_command"] == 0
    ):
        raise ValueError(f"Parking verification failed: {result}")
    return result, (road, bay, white, yellow), held


def plot(records, geometry, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    fig, axes = plt.subplots(1, len(records), figsize=(11.5, 4.5), layout="constrained", squeeze=False)
    for ax, (run, result, (road, bay, white, yellow), held) in zip(axes.flat, records):
        colors = np.full((*road.shape, 3), [226, 231, 235], dtype=np.uint8)
        colors[road != 0] = [83, 92, 99]
        colors[bay != 0] = [62, 106, 137]
        colors[white] = [255, 255, 255]
        colors[yellow] = [248, 204, 46]
        origin = geometry["ORIGIN"]
        xmax, ymax = origin + np.array(road.shape[::-1]) / geometry["SCALE"]
        ax.imshow(colors, origin="lower", extent=[origin[0], xmax, origin[1], ymax])
        ax.plot([-.95, -.95], [.48, 1.17], c="#cbe6f0", lw=2)
        marker = np.array(MARKERS[run["occupied"]])
        ax.add_patch(Rectangle(marker - [.06, .09], .12, .18, fc="#74b68a", ec="#163630",
                               label="Занятая клетка"))
        poses = np.array(run["poses"])
        ax.plot(poses[:, 1], poses[:, 2], c="#62e7fe", lw=2, label="Траектория оси")
        chassis = geometry["chassis_polygon"](*held[len(held)//2, 1:])
        ax.add_patch(Polygon(chassis, fill=False, ec="#e6f5ac", lw=2, label="Габарит в клетке"))
        side = "левая" if result["selected"] == "left" else "правая"
        ax.set(xlim=(-1.93, -.13), ylim=(-.33, 1.20), xlabel="X, м", ylabel="Y, м",
               title=f"Свободна {side} клетка")
        ax.legend(loc="lower right")
    fig.savefig(output, dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    geometry = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "2026-12-02-pr13-course" / "score_course.py"))
    records = []
    for file in args.runs:
        run = json.loads(file.read_text())
        records.append((run, *verify(run, geometry, args.meshes)))
    print(json.dumps([record[1] for record in records], indent=2, ensure_ascii=False))
    if args.plot:
        plot(records, geometry, args.plot)


if __name__ == "__main__":
    main()
