"""Verify full-chassis clearance and the sequence of roadworks passes."""

import argparse
import json
from pathlib import Path
import runpy

import cv2
import numpy as np


BLOCK_X = (-.19, -.68, -1.17)
BLOCK_HALF = np.array([.0425, .090])


def score(run, geometry, meshes):
    pose_rows = np.asarray(run["poses"])
    columns = np.zeros(len(pose_rows))
    full_rows = np.column_stack((pose_rows[:, :3], columns, pose_rows[:, 3], columns))
    surface = geometry["surface"]
    tape = geometry["longitudinal_tape"]
    clearance = geometry["clearances"]
    road = surface(meshes, 1)
    white = tape(surface(meshes, 2), 2.44)
    yellow = tape(surface(meshes, 3), 1.75)
    along_lane = road & (~(yellow | white)).astype(np.uint8)

    def signed_distance(allowed):
        return (cv2.distanceTransform(allowed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                - cv2.distanceTransform(1 - allowed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                ) / geometry["SCALE"]

    lane_distances = clearance(full_rows, signed_distance(along_lane))
    layout = run["requested_layout"]
    low, high = ((1.532, 1.908) if layout == "left" else (1.908, 1.532))
    blocks = np.column_stack((BLOCK_X, (low, high, low)))
    block_results = []
    for x, y in blocks:
        filled = np.zeros_like(road)
        lo, hi = geometry["pixels"](np.array([[x, y] - BLOCK_HALF, [x, y] + BLOCK_HALF]))
        cv2.rectangle(filled, tuple(lo), tuple(hi), 1, -1)
        distances = clearance(full_rows, signed_distance(1 - filled))
        crossing = pose_rows[np.argmin(abs(pose_rows[:, 1] - x))]
        side = "right" if crossing[2] > y else "left"
        block_results.append({
            "block": len(block_results) + 1,
            "side_used": side,
            "clearance_m": round(float(distances.min()), 4),
            "touch_samples": int((distances <= 0).sum()),
        })

    tail = np.asarray([values for values in run["command"] if values[0] >= run["halt_s"] + .2])
    if not len(tail):
        raise ValueError("Missing stop data")
    last = pose_rows[-1]
    result = {
        "layout": layout, "outcome": run["outcome"],
        "detected_first_side": run["side"][-1][1] if run["side"] else None,
        "duration_s": round(run["halt_s"], 3),
        "measured_poses": len(pose_rows),
        "lane_clearance_m": round(float(lane_distances.min()), 4),
        "lane_touch_samples": int((lane_distances <= 0).sum()),
        "blocks": block_results,
        "exit_x_m": round(float(last[1]), 4),
        "exit_y_m": round(float(last[2]), 4),
        "peak_abs_command_after_stop": round(float(np.abs(tail[:, 1:]).max()), 6),
    }
    return result, (road, white, yellow), blocks


def plot(records, geometry, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    fig, axes = plt.subplots(2, 1, figsize=(10.6, 5.6), layout="constrained")
    for ax, (run, result, (road, white, yellow), blocks) in zip(axes, records):
        colors = np.full((*road.shape, 3), [229, 234, 238], dtype=np.uint8)
        colors[road != 0] = [76, 86, 93]
        colors[white] = [250, 250, 250]
        colors[yellow] = [248, 205, 50]
        origin = geometry["ORIGIN"]
        xmax, ymax = origin + np.array(road.shape[::-1]) / geometry["SCALE"]
        ax.imshow(colors, origin="lower", extent=[origin[0], xmax, origin[1], ymax])
        for index, center in enumerate(blocks, start=1):
            ax.add_patch(Rectangle(center - BLOCK_HALF, *(2*BLOCK_HALF), color="#cf6728"))
            ax.text(*center, str(index), ha="center", va="center", color="white", weight="bold")
        poses = np.array(run["poses"])
        ax.plot(poses[:, 1], poses[:, 2], c="#56dce9", lw=2)
        for idx in range(0, len(poses), max(1, len(poses) // 13)):
            chassis = geometry["chassis_polygon"](*poses[idx, 1:])
            ax.add_patch(Polygon(chassis, fill=False, ec="#56dce9", alpha=.7))
        min_block = 100 * min(b["clearance_m"] for b in result["blocks"])
        side = "слева" if result["layout"] == "left" else "справа"
        ax.set(
            xlim=(-1.75, .49), ylim=(1.33, 2.14), xlabel="X, м", ylabel="Y, м",
            title=f"Первый блок {side} · запас до блока {min_block:.1f} см",
        )
    fig.savefig(output, dpi=135)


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
        records.append((run, *score(run, geometry, args.meshes)))
    results = [record[1] for record in records]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.plot:
        plot(records, geometry, args.plot)
    for result in results:
        layout = result["layout"]
        free_side = "right" if layout == "left" else "left"
        expected_sides = [free_side, layout, free_side]
        blocks = result["blocks"]
        if not (
            result["outcome"] == "finished" and result["detected_first_side"] == layout
            and result["exit_x_m"] < -1.55 and result["lane_touch_samples"] == 0
            and all(block["touch_samples"] == 0 for block in blocks)
            and [block["side_used"] for block in blocks] == expected_sides
            and result["peak_abs_command_after_stop"] == 0
        ):
            raise SystemExit(f"Measured acceptance failed for layout {layout}")


if __name__ == "__main__":
    main()
