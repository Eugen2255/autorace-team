"""Measure stop-line and checkerboard clearance using sampled Robocar poses."""

import argparse
import json
from pathlib import Path
import runpy

import cv2
import numpy as np


STOP_NEAR_X = -.618
FINISH_FAR_X = -1.384


def evaluate(run, meshes, geometry):
    stages = {stage: time for time, stage in run["stages"]}
    stopped = stages["waiting_gate"]
    released = stages["to_finish"]
    finished = stages["finished"]
    open_seen = next(time for time, value in run["gate"] if value == "open" and time >= stopped)
    closed_seen = [time for time, value in run["gate"] if value == "closed" and time < open_seen]
    requested = run["gate_open_requested_s"]
    pose = np.asarray(run["poses"])
    command = np.asarray(run["commands"])
    odom = np.asarray(run["odom"])
    hold = pose[(pose[:, 0] >= stopped + .20) & (pose[:, 0] <= requested)]
    held_speed = odom[(odom[:, 0] >= stopped + .20) & (odom[:, 0] <= requested)]
    closed_command = command[(command[:, 0] >= stopped + .20) & (command[:, 0] < open_seen)]
    exit_poses = pose[pose[:, 0] >= finished + .20]
    exit_speed = odom[odom[:, 0] >= finished + .20]
    resumed_at = command[(command[:, 0] >= stopped + .20) & (command[:, 1] > .005), 0]

    chassis = geometry["chassis_polygon"]
    front = min(chassis(*row[1:])[:, 0].min() for row in hold)
    tail = min(chassis(*row[1:])[:, 0].min() for row in exit_poses)

    road = geometry["surface"](meshes, 1)
    white = geometry["longitudinal_tape"](geometry["surface"](meshes, 2), 2.44)
    yellow = geometry["longitudinal_tape"](geometry["surface"](meshes, 3), 1.75)
    mask = road & (~(white | yellow)).astype(np.uint8)
    distance = (cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                - cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)) / geometry["SCALE"]
    zeros = np.zeros(len(pose))
    margin = geometry["clearances"](np.column_stack((pose[:, :3], zeros, pose[:, 3], zeros)), distance)
    result = {
        "outcome": run["outcome"],
        "poses": len(pose),
        "measured_wait_s": round(float(hold[-1, 0] - hold[0, 0]), 3),
        "movements_while_waiting": int(np.any(np.abs(closed_command[:, 1:]) > .001, axis=1).sum()),
        "max_abs_held_speed_mps": round(float(np.abs(held_speed[:, 1]).max()), 6),
        "stop_line_gap_m": round(float(front - STOP_NEAR_X), 4),
        "open_seen_s": round(open_seen, 3),
        "release_s": round(released, 3),
        "resumed_s": round(float(resumed_at[0]), 3),
        "exit_max_abs_speed_mps": round(float(np.abs(exit_speed[:, 1]).max()), 6),
        "finish_gap_m": round(float(tail - FINISH_FAR_X), 4),
        "finish_hold_s": round(float(exit_poses[-1, 0] - exit_poses[0, 0]), 3),
        "min_lane_clearance_m": round(float(margin.min()), 4),
        "lane_touch_samples": int((margin <= 0).sum()),
        "final_pose": pose[-1, 1:].round(5).tolist(),
    }
    x, y, yaw = result["final_pose"]
    if not (
        run["outcome"] == "finished" and closed_seen and requested > stopped
        and result["measured_wait_s"] >= 1.8 and result["stop_line_gap_m"] > .025
        and result["movements_while_waiting"] == 0 and result["max_abs_held_speed_mps"] < .003
        and open_seen < released <= resumed_at[0]
        and result["finish_gap_m"] > .045 and result["finish_hold_s"] >= .85
        and result["exit_max_abs_speed_mps"] < .003 and result["lane_touch_samples"] == 0
        and x > FINISH_FAR_X and abs(y + 1.74) < .09 and abs(yaw) < .2
    ):
        raise ValueError(f"Gate/finish verification failed: {result}")
    return result, (road, white, yellow), hold, exit_poses


def plot(run, geometry, background, hold, exit_poses, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    road, white, yellow = background
    fig, (map_ax, speed_ax) = plt.subplots(1, 2, figsize=(11.7, 5.0), layout="constrained")
    palette = np.full((*road.shape, 3), [226, 231, 235], dtype=np.uint8)
    palette[road != 0] = [79, 88, 95]
    palette[white] = [252, 252, 252]
    palette[yellow] = [246, 205, 48]
    origin = geometry["ORIGIN"]
    xmax, ymax = origin + np.array(road.shape[::-1]) / geometry["SCALE"]
    map_ax.imshow(palette, origin="lower", extent=[origin[0], xmax, origin[1], ymax])
    map_ax.plot([STOP_NEAR_X]*2, [-1.038, -.718], color="white", lw=4, label="Стоп-линия")
    map_ax.plot([FINISH_FAR_X]*2, [-2.00, -1.47], color="#91d29b", lw=3, label="Финишный створ")
    p = np.asarray(run["poses"])
    map_ax.plot(p[:, 1], p[:, 2], c="#5ce5f1", lw=2, label="Траектория оси")
    for stopped_pose in (hold[len(hold)//2], exit_poses[-1]):
        footprint = geometry["chassis_polygon"](*stopped_pose[1:])
        map_ax.add_patch(Polygon(footprint, fill=False, ec="#5ce5f1", lw=2))
    map_ax.set(xlim=(-2.55, .17), ylim=(-2.13, -.5), xlabel="X, м", ylabel="Y, м",
               title="Остановка перед линией и после створа")
    map_ax.legend(loc="lower right")
    commands = np.asarray(run["commands"])
    odom = np.asarray(run["odom"])
    speed_ax.plot(commands[:, 0], commands[:, 1], lw=2, c="#397bbb", label="Команда")
    speed_ax.plot(odom[:, 0], odom[:, 1], lw=.9, c="#be762c", ls="--", label="Одометрия")
    stages = {name: t for t, name in run["stages"]}
    speed_ax.axvspan(stages["waiting_gate"], stages["to_finish"], color="#d5bd69", alpha=.28,
                     label="Ожидание подъёма")
    speed_ax.set(xlabel="Время симуляции, с", ylabel="Скорость, м/с", ylim=(-.008, .135),
                 title="Команды и фактическая скорость")
    speed_ax.legend(loc="upper center", ncol=2)
    speed_ax.grid(alpha=.3)
    fig.savefig(output, dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    geometry = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "2026-12-02-pr13-course" / "score_course.py"))
    run = json.loads(args.run.read_text())
    result, background, hold, exit_poses = evaluate(run, args.meshes, geometry)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.plot:
        plot(run, geometry, background, hold, exit_poses, args.plot)


if __name__ == "__main__":
    main()
