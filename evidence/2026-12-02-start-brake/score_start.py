"""Check departure, hold and ground-truth footprint for the start/brake trial."""

import argparse
import json
from pathlib import Path
import runpy

import cv2
import numpy as np


def evaluate(run, meshes, geometry):
    poses = np.asarray(run["poses"])
    commands = np.asarray(run["command"])
    odom = np.asarray(run["odom"])
    marks = run["marks"]
    before_green = (commands[:, 0] >= marks["armed"]) & (commands[:, 0] < marks["green_seen"])
    still = poses[(poses[:, 0] >= marks["armed"]) & (poses[:, 0] < marks["green_seen"])]
    hold = poses[poses[:, 0] >= marks["stop"] + .20]
    hold_vel = odom[odom[:, 0] >= marks["stop"] + .20, 1]
    active = commands[:, 1] > .001
    if not (before_green.any() and len(still) and len(hold) and len(hold_vel) and active.any()):
        raise ValueError("Missing pre-start, motion or hold samples")

    floor = geometry["surface"](meshes, 1)
    white = geometry["longitudinal_tape"](geometry["surface"](meshes, 2), 2.44)
    yellow = geometry["longitudinal_tape"](geometry["surface"](meshes, 3), 1.75)
    inside = floor & (~(white | yellow)).astype(np.uint8)
    distance = (cv2.distanceTransform(inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                - cv2.distanceTransform(1 - inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
    distance /= geometry["SCALE"]
    pose_rows = np.column_stack((poses[:, :3], np.zeros(len(poses)), poses[:, 3], np.zeros(len(poses))))
    lane_clearance = geometry["clearances"](pose_rows, distance)

    zone_triangles = np.frombuffer(
        (meshes / "surface-14.stl").read_bytes(), dtype=geometry["STL_TRIANGLE"], offset=84
    )["vertices"][:, :, :2].reshape(-1, 2)
    lo, hi = zone_triangles.min(0), zone_triangles.max(0)
    footprint = geometry["chassis_polygon"]
    held_corners = np.concatenate([footprint(*pose[1:]) for pose in hold])
    zone_margin = min((held_corners - lo).min(), (hi - held_corners).min())
    moving_time = commands[active, 0].min()
    result = {
        "outcome": run["outcome"],
        "first_motion_command_after_green_s": round(float(moving_time - marks["green_seen"]), 4),
        "pre_green_command_count": int(before_green.sum()),
        "pre_green_max_command_abs": round(float(np.abs(commands[before_green, 1:]).max()), 6),
        "pre_green_movement_m": round(float(np.linalg.norm(still[:, 1:3] - still[0, 1:3], axis=1).max()), 6),
        "peak_odom_speed_mps": round(float(odom[:, 1].max()), 4),
        "time_green_to_stop_s": round(marks["stop"] - marks["green_seen"], 3),
        "hold_duration_s": round(float(hold[-1, 0] - marks["stop"]), 3),
        "hold_peak_abs_speed_mps": round(float(abs(hold_vel).max()), 6),
        "hold_poses": len(hold),
        "course_poses": len(poses),
        "course_touch_count": int((lane_clearance <= 0).sum()),
        "min_lane_clearance_m": round(float(lane_clearance.min()), 4),
        "min_stop_margin_m": round(float(zone_margin), 4),
        "last_pose_xy_yaw": [round(float(v), 6) for v in hold[-1, 1:]],
        "braking_zone_bounds": np.round(np.array([lo, hi], dtype=float), 3).tolist(),
    }
    return result, (floor, white, yellow, lo, hi)


def plot(run, geometry, background, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    floor, white, yellow, lo, hi = background
    fig, (view, graph) = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    colors = np.full((*floor.shape, 3), [231, 235, 239], dtype=np.uint8)
    colors[floor != 0] = (79, 89, 96)
    colors[white] = (250, 250, 250)
    colors[yellow] = (243, 202, 55)
    origin = geometry["ORIGIN"]
    xmax, ymax = origin + np.array(floor.shape[::-1]) / geometry["SCALE"]
    view.imshow(colors, origin="lower", extent=[origin[0], xmax, origin[1], ymax])
    view.add_patch(Rectangle(lo, *(hi - lo), facecolor="#dfa052", alpha=.65))
    x0, y0 = run["poses"][0][1:3]
    view.annotate("Старт", (x0, y0), xytext=(x0, -1.49), color="white",
                  arrowprops={"arrowstyle": "-", "color": "white"}, ha="center")
    poses = np.asarray(run["poses"])
    view.plot(poses[:, 1], poses[:, 2], lw=2, c="#52def0", label="Положение оси")
    stop = geometry["chassis_polygon"](*poses[-1, 1:])
    view.add_patch(Polygon(stop, fill=False, lw=2, ec="#52def0", label="Габарит при остановке"))
    view.set(xlim=(-1.70, 1.88), ylim=(-2.18, -1.30), xlabel="X, м", ylabel="Y, м",
             title="Траектория и зона торможения")
    view.legend(loc="lower left")

    cmd = np.asarray(run["command"])
    odom = np.asarray(run["odom"])
    graph.plot(cmd[:, 0], cmd[:, 1], c="#346dc2", label="Команда после защиты", lw=2)
    graph.plot(odom[:, 0], odom[:, 1], c="#bf742a", linestyle="--", label="Одометрия", lw=1)
    marks = run["marks"]
    for key, caption in (("yellow_seen", "Жёлтый"), ("green_seen", "Зелёный"),
                         ("braking", "Зона найдена"), ("stop", "Нулевая команда")):
        graph.axvline(marks[key], color="#71818d", alpha=.65, lw=1)
        graph.text(marks[key], .275, caption, va="bottom", ha="center", fontsize=9)
    graph.set(xlabel="Время симуляции, с", ylabel="Скорость, м/с", ylim=(-.018, .365),
              title="Ожидание сигнала, разгон и торможение")
    graph.grid(alpha=.24)
    graph.legend(loc="upper center", ncol=2)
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
    result, background = evaluate(run, args.meshes, geometry)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.plot:
        plot(run, geometry, background, args.plot)
    if not (
        result["outcome"] == "stopped"
        and result["first_motion_command_after_green_s"] > 0
        and result["pre_green_max_command_abs"] == 0
        and result["pre_green_movement_m"] < .003
        and result["peak_odom_speed_mps"] > .20
        and result["hold_peak_abs_speed_mps"] < .005
        and result["course_touch_count"] == 0
        and result["min_stop_margin_m"] > 0
    ):
        raise SystemExit("Trial did not satisfy the measured acceptance conditions")


if __name__ == "__main__":
    main()
