"""Measure the Robocar footprint against longitudinal tape in AutoRace 2026."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


SCALE = 500  # pixels per metre
ORIGIN = np.array([-2.65, -2.40])
SIZE = (2400, 2650)
# Local x/y in metres, rounded outwards from the simulated body and wheels.
FOOTPRINT = np.array([[-.220, -.115], [.080, -.115], [.080, .115], [-.220, .115]])
BUMPS = (-.47, .21)
STL_TRIANGLE = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


def pixels(xy):
    return np.rint((xy - ORIGIN) * SCALE).astype(np.int32)


def surface(meshes, number):
    data = (meshes / f"surface-{number:02d}.stl").read_bytes()
    triangles = np.frombuffer(data, dtype=STL_TRIANGLE, offset=84)
    mask = np.zeros(SIZE, dtype=np.uint8)
    for triangle in pixels(triangles["vertices"][:, :, :2]):
        cv2.fillConvexPoly(mask, triangle, 1)
    return mask


def longitudinal_tape(mask, x_at_start):
    _, labels = cv2.connectedComponents(mask)
    x, y = pixels(np.array([x_at_start, 0.]))
    labels_nearby = labels[y - 12:y + 13, x - 28:x + 29]
    counts = np.bincount(labels_nearby.ravel())
    counts[0] = 0
    if not counts.any():
        raise ValueError(f"Longitudinal tape missing near x={x_at_start}")
    return labels == counts.argmax()


def chassis_polygon(x, y, yaw):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return FOOTPRINT @ np.array([[cosine, sine], [-sine, cosine]]) + (x, y)


def clearances(poses, distance):
    values = []
    for _, x, y, _, yaw, _ in poses:
        polygon = pixels(chassis_polygon(x, y, yaw))
        lo = polygon.min(axis=0)
        hi = polygon.max(axis=0) + 1
        canvas = np.zeros(tuple((hi - lo)[::-1]), dtype=np.uint8)
        cv2.fillConvexPoly(canvas, polygon - lo, 1)
        footprint = distance[lo[1]:hi[1], lo[0]:hi[0]][canvas != 0]
        values.append(footprint.min())
    return np.array(values)


def evaluate(run, distance):
    poses = np.array(run["poses"])
    margin = clearances(poses, distance)
    worst = int(np.argmin(margin))
    stats = {
        "label": run["label"],
        "outcome": run["outcome"],
        "poses": len(poses),
        "sample_step_max_s": round(float(np.diff(poses[:, 0]).max()), 4),
        "sample_travel_max_m": round(float(np.linalg.norm(np.diff(poses[:, 1:3], axis=0), axis=1).max()), 4),
        "duration_s": round(run["disabled_t_s"], 3),
        "min_clearance_m": round(float(margin[worst]), 3),
        "worst_pose": poses[worst, :3].tolist(),
        "outside_samples": int((margin <= 0).sum()),
    }
    for index, bump in enumerate(BUMPS, start=1):
        at_bump = abs(poses[:, 2] - bump) < .115
        if at_bump.any():
            crest = poses[at_bump]
            stats[f"bump_{index}"] = {
                "passed": bool(poses[:, 2].max() > bump + .14),
                "max_z_m": round(float(crest[:, 3].max()), 4),
                "max_abs_pitch_deg": round(float(np.rad2deg(abs(crest[:, 5])).max()), 2),
            }
    before_turn = (poses[:, 2] > -.76) & (poses[:, 2] < .65)
    if before_turn.any():
        stats["straight_x_span_m"] = round(float(np.ptp(poses[before_turn, 1])), 4)
    return poses, margin, stats


def plot(road, white, yellow, traces, output):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    map_ax = fig.add_subplot(grid[:, 0])
    margin_ax = fig.add_subplot(grid[0, 1])
    error_ax = fig.add_subplot(grid[1, 1])
    colors = np.full((*SIZE, 3), [230, 232, 235], dtype=np.uint8)
    colors[road != 0] = [79, 89, 96]
    colors[white] = [254, 254, 254]
    colors[yellow] = [243, 204, 55]
    map_ax.imshow(colors, origin="lower", extent=[-2.65, 2.65, -2.40, 2.40])
    for bump in BUMPS:
        map_ax.plot([1.79, 2.41], [bump, bump], c="#ea9236", lw=2, zorder=2)
    for i, (run, poses, margin, _) in enumerate(traces):
        col = ["#338b83", "#2e7cd2", "#8c53ae", "#b97413"][i % 4]
        min_index = np.argmin(margin)
        speed = run['settings']['speed_mps']
        name = f"{speed:.2f} м/с"
        if run["label"] == "baseline":
            name += " (исходный детектор)"
        map_ax.plot(poses[:, 1], poses[:, 2], color=col, lw=1.5, label=name, zorder=3)
        for index in range(0, len(poses), max(1, len(poses) // 20)):
            _, x, y, _, yaw, _ = poses[index]
            outline = chassis_polygon(x, y, yaw)
            map_ax.add_patch(plt.Polygon(outline, fill=False, edgecolor=col, lw=.8, alpha=.55))
        _, x, y, _, yaw, _ = poses[min_index]
        map_ax.add_patch(plt.Polygon(chassis_polygon(x, y, yaw), fill=False, edgecolor=col, lw=2))
        margin_ax.plot(poses[:, 0], 100 * margin, c=col, label=name)
        centers = np.array(run["centers"], dtype=float)
        error_ax.plot(centers[:, 0], centers[:, 2], c=col, label=name, lw=.85)
    map_ax.set(xlim=(-.33, 2.57), ylim=(-1.12, 2.15), xlabel="X, м", ylabel="Y, м",
               title="Траектории и габарит робота")
    map_ax.legend(loc="lower left")
    margin_ax.set(ylabel="Расстояние до ленты, см", title="Запас для всего габарита")
    error_ax.set(xlabel="Время симуляции, с", ylabel="Ошибка 1 − 2x",
                 title="Ошибка контроллера по кадрам")
    for ax in (margin_ax, error_ax):
        ax.axhline(0, c="black", lw=1, linestyle="--")
        ax.grid(alpha=.3)
    margin_ax.legend(loc="best")
    fig.savefig(output, dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--plot", type=Path)
    options = parser.parse_args()
    road = surface(options.meshes, 1)
    white = longitudinal_tape(surface(options.meshes, 2), 2.44)
    yellow = longitudinal_tape(surface(options.meshes, 3), 1.75)
    inside = road & (~(white | yellow)).astype(np.uint8)
    distance = (cv2.distanceTransform(inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                - cv2.distanceTransform(1 - inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)) / SCALE
    traces = []
    for path in options.runs:
        run = json.loads(path.read_text())
        traces.append((run, *evaluate(run, distance)))
    for _, _, _, stats in traces:
        print(json.dumps(stats, ensure_ascii=False))
    if options.plot:
        plot(road, white, yellow, traces, options.plot)


if __name__ == "__main__":
    main()
