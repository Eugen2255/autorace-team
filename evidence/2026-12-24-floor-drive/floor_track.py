"""The way of the robot by the lidar alone against the odometry, step by step: floor_track.py FILE.npz [--every N]

FILE is written by floor_drive.py. Every scan is laid over the first ones, so errors do not add up.
"""
import math
import sys

import cv2
import numpy as np


class Nearest:
    """The nearest of the given points to any place within 9 m, looked up in a map with cells of 1 cm."""

    def __init__(self, points):
        x, y = self.cells(points)
        empty = np.ones((1800, 1800), np.uint8)
        empty[y, x] = 0
        _, self.label = cv2.distanceTransformWithLabels(empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        self.points = np.zeros((self.label.max() + 1, 2))
        self.points[self.label[y, x]] = points

    @staticmethod
    def cells(p):
        return np.clip((p * 100 + 900).round().astype(int), 0, 1799).T

    def __call__(self, places):
        x, y = self.cells(places)
        found = self.points[self.label[y, x]]
        return np.hypot(*(places - found).T), found


def points(ranges_mm, angles, mount):
    """The echoes of one scan in base_link, without the robot itself and the far ones."""
    r = ranges_mm / 1000.
    a = angles[0] + np.arange(len(r)) * angles[1] + mount[2]
    p = np.column_stack((mount[0] + r * np.cos(a), mount[1] + r * np.sin(a)))
    away = np.hypot(*p.T)
    return p[(r > 0) & (away < 7) & (away > .3)]


def match(nearest, new, guess):
    """Pose that lays the points `new` over the first ones, and the share of points that found a partner."""
    x, y, a = guess
    for n in range(30):
        c, s = math.cos(a), math.sin(a)
        moved = new @ np.array([[c, s], [-s, c]]) + (x, y)
        dist, found = nearest(moved)
        keep = dist < (.15 if n < 6 else .06)
        p, q = moved[keep], found[keep]
        pc, qc = p.mean(0), q.mean(0)
        h = (p - pc).T @ (q - qc)
        da = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        c, s = math.cos(da), math.sin(da)
        x, y = c * x - s * y + qc[0] - (c * pc[0] - s * pc[1]), s * x + c * y + qc[1] - (s * pc[0] + c * pc[1])
        a += da
        if abs(da) < 1e-5 and n > 6:
            break
    return (x, y, a), keep.mean()


def track(scans, times, rate_t, turned):
    """Every scan is laid over the first three; the turn since the last scan gives the first guess."""
    nearest = Nearest(np.vstack(scans[:3]))
    way, share = [(0., 0., 0.)], [1.]
    for s, a, b in zip(scans[1:], times, times[1:]):
        x, y, yaw = way[-1]
        step = np.subtract(way[-1], way[-2])[:2] if len(way) > 1 else np.zeros(2)
        guess = x + step[0], y + step[1], yaw + np.interp(b, rate_t, turned) - np.interp(a, rate_t, turned)
        pose, part = match(nearest, s, guess)
        way.append(pose), share.append(part)
    return np.array(way), np.array(share)


def seen_from(a, b):
    """Pose b in the frame of pose a: metres ahead, metres to the left, degrees."""
    dx, dy, c, s = b[0] - a[0], b[1] - a[1], math.cos(a[2]), math.sin(a[2])
    return c * dx + s * dy, -s * dx + c * dy, math.degrees(b[2] - a[2])


def main():
    d = np.load(sys.argv[1])
    poses, t = d["poses"], d["scan_t"]
    marks = {n: m for m, n in zip(d["mark_t"], d["marks"]) if not n.startswith("said")}
    turns = np.unwrap(poses[:, 3])
    lidar = lambda s: np.array([np.interp(s, t, way[:, k]) for k in range(3)])
    odom = lambda s: np.array([np.interp(s, poses[:, 0], v) for v in (poses[:, 1], poses[:, 2], turns)])
    rate = np.concatenate([[0.], np.cumsum((poses[1:, 5] + poses[:-1, 5]) / 2 * np.diff(poses[:, 0]))])
    way, share = track([points(r, a, d["mount"]) for r, a in zip(d["ranges_mm"], d["angles"])], t, poses[:, 0], rate)
    print("scans %d, matched %.0f %% on average, worst %.0f %%" % (len(t), 100 * share.mean(), 100 * share.min()))
    print("%-12s %27s %27s %14s" % ("step", "lidar: ahead left turn", "odometry: ahead left turn", "sum of rates"))
    names = [n[6:] for n in marks if n.startswith("start ")]
    begin = marks["start " + names[0]] - .3
    for name in names + ["whole drive"]:
        a, b = (begin, t[-1] - .2) if name == "whole drive" else (marks["start " + name] - .3, marks["end " + name] + .5)
        g = math.degrees(np.interp(b, poses[:, 0], rate) - np.interp(a, poses[:, 0], rate))
        print("%-12s   %+6.3f m %+6.3f m %+6.1f   %+6.3f m %+6.3f m %+6.1f   %+8.1f" % (name, *seen_from(lidar(a), lidar(b)), *seen_from(odom(a), odom(b)), g))
    if "--every" in sys.argv:
        for s in np.arange(begin, t[-1], float(sys.argv[sys.argv.index("--every") + 1])):
            l, o = seen_from(lidar(begin), lidar(s)), seen_from(odom(begin), odom(s))
            print("  %5.1f s  lidar %+.3f %+.3f %+6.1f   odometry %+.3f %+.3f %+6.1f   apart %+5.1f deg" % (s - begin, *l, *o, o[2] - l[2]))


if __name__ == "__main__":
    main()
