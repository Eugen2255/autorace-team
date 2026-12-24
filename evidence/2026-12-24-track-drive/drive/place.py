"""Where on the track the robot stands, by the tapes in the picture: place.py [--at X Y DEG] [PICTURE ...]. Without pictures it takes
three of the live camera. Only listens. simtrack.npz beside it is the drawing of the track."""
import argparse, math, os, sys, time
from pathlib import Path
import cv2, numpy as np
cv2.setNumThreads(2)
sim = np.load(Path(__file__).resolve().parent / "simtrack.npz"); mm, x0, y1 = float(sim["mm"]), float(sim["x0"]), float(sim["y1"]); h, w = sim["white"].shape
edge = cv2.distanceTransform(1 - ((sim["white"] > 0) | (sim["yellow"] > 0)).astype(np.uint8), cv2.DIST_L2, 5) * mm / 1000
HEIGHT, PITCH, AHEAD, LEFT, F = .0914, .1774, .0619, -.0033, .3776 * 640


def points(b):
    """Tape points of the picture on the floor, in the frame of the wheel axle."""
    V = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[..., 2]; t = cv2.morphologyEx(V, cv2.MORPH_TOPHAT, np.ones((1, 71), np.uint8))
    m = cv2.morphologyEx((t[243:420] > 28).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 3), np.uint8)); v, u = np.nonzero(m)
    if len(u) < 150: return None
    k = np.random.default_rng(1).choice(len(u), min(len(u), 2500), replace=False); u, v = u[k].astype(float), v[k] + 243.
    d = HEIGHT / (math.sin(PITCH) + (v - 240) / F * math.cos(PITCH)); keep = d < 1.2
    return (AHEAD + d * (math.cos(PITCH) - (v - 240) / F * math.sin(PITCH)))[keep], (LEFT - (u - 320) * d / F)[keep]


def off(p, fx, fy):
    c, s = math.cos(p[2]), math.sin(p[2]); a, b = ((p[0] + c * fx - s * fy - x0) * 1000 / mm).astype(int), ((y1 - p[1] - s * fx - c * fy) * 1000 / mm).astype(int)
    ok = (a >= 0) & (a < w) & (b >= 0) & (b < h); d = np.full(len(a), .05); d[ok] = np.minimum(edge[b[ok], a[ok]], .05); return d


def find(b, at, reach=(.24, .08, .10)):
    """(x, y, yaw), share of the tape points within 12 mm of the drawing, and the same share at the best other x."""
    pts = points(b)
    if pts is None: return None
    tries = []
    for dx in np.arange(-reach[0], reach[0] + .001, .04):
        for dy in np.arange(-reach[1], reach[1] + .001, .04):
            for da in (-reach[2], -reach[2] / 2, 0., reach[2] / 2, reach[2]):
                p = np.array(at) + (dx, dy, da); tries.append((off(p, pts[0][::4], pts[1][::4]).mean(), tuple(p)))
    found = []
    for _, p in sorted(tries)[:14]:
        p = np.array(p); c = off(p, *pts).mean(); st = np.array([.02, .02, .02])
        while st[0] > .001:
            mv = False
            for j in range(3):
                for sg in (1, -1):
                    n = p.copy(); n[j] += sg * st[j]; cn = off(n, *pts).mean()
                    if cn < c: p, c, mv = n, cn, True
            if not mv: st = st / 2
        found.append((c, tuple(p)))
    found.sort(); best = found[0][1]; other = [q for q in found if abs(q[1][0] - best[0]) > .04]
    share = lambda q: float((off(np.array(q), *pts) < .012).mean())
    return best, share(best), (other[0][1][0], share(other[0][1])) if other else None


def live(count):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    rclpy.init(); n = rclpy.create_node("place"); got = []; n.create_subscription(Image, "/camera/image_raw", got.append, qos_profile_sensor_data); end = time.time() + 8
    while len(got) < count and time.time() < end: rclpy.spin_once(n, timeout_sec=.2)
    for m in got[:count]:
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :3 * m.width].reshape(m.height, m.width, 3); yield "live", (a[..., ::-1] if m.encoding == "rgb8" else a).copy()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--at", type=float, nargs=3, default=(-1.65, -1.74, 0.)); p.add_argument("--start", action="store_true", help="say how the robot stands on the start"); p.add_argument("pictures", nargs="*"); a = p.parse_args()
    at = (a.at[0], a.at[1], math.radians(a.at[2])); all_ = []
    for name, b in ((f, cv2.imread(f)) for f in a.pictures) if a.pictures else live(3):
        r = find(b, at)
        if r is None: print(name, "no tapes"); continue
        (x, y, yaw), share, other = r; all_.append((x, y, yaw)); print("%s  x %.3f  y %.3f  heading %+.1f deg | on the drawing %.0f %%%s" % (name, x, y, math.degrees(yaw), 100 * share, "" if other is None else ", next best x %.3f with %.0f %%" % (other[0], 100 * other[1])))
    if a.start and all_:
        x, y, yaw = np.median(all_, axis=0); print("PLACE: axle %.0f cm behind the middle of the chequered line (planned 23), nose %.0f cm before its edge, %.1f cm %s of the lane middle, turned %.1f deg %s" % (100 * (-1.42 - x), 100 * (-1.46 - x - .075), 100 * abs(y + 1.74), "left" if y > -1.74 else "right", abs(math.degrees(yaw)), "left" if yaw > 0 else "right"))


main() if __name__ == "__main__" else None
