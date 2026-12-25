"""How long each section of a lap took and how near the robot came to things and tapes: lap_table.py FOLDER

FOLDER is what race.sh has recorded: drive.npz, and pictures/ from bag_pictures.py. The things are seen by the lidar, the
distance is that to the body of the robot. "Off the middle" is by the lane in the pictures of the last six seconds, + is left;
at crossings, in the braking zone and in the cells it means nothing. Source ROS and the workspace first. Moves nothing.
"""
import glob, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import cv2, numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "autorace_lane"), str(R / "evidence/2026-12-24-track-drive/drive")]
from lidar_angle import Drive, compose, between
from autorace_lane import check_colors as CC
from autorace_lane.detector import detect, lane_middle
D = Path(sys.argv[1]).expanduser(); C = R / "autorace_lane/config"; FRONT, BACK, SIDE = .076, -.205, .1105
def part(files):
    cv2.setNumThreads(1); st = CC.read_settings(C / "lane_detector_2026.yaml", C / "robocar_real.yaml"); cfg, width, out = st.detector, None, []
    for f in files:
        b = cv2.imread(f)
        if b is None: continue
        d = detect(b, cfg, 0., width); width = d.half_width_m or width; x, y, n = lane_middle(d, cfg)
        if n: p = replace(cfg.camera, lateral_m=0.).road_point(x, y, .75); out.append((int(Path(f).stem) / 1000, n, d.half_width_m or width or np.nan, *p))
    return out
if __name__ == "__main__":
    d = Drive(D); z = np.load(D / "drive.npz", allow_pickle=True); m = sorted((float(t), str(a)) for a, t in zip(z["marks"], z["mark_t"]))
    go = [t for t, a in m if a == "signal green"][0]; S = [(t, a[6:]) for t, a in m if a.startswith("stage") and t > go]; end = [t for t, a in S if a == "finished"][0]
    box = []
    for k in np.flatnonzero((d.t > go) & (d.t < end)):
        p = d.scan(k); q = np.maximum(np.maximum(BACK - p[:, 0], p[:, 0] - FRONT), 0), np.maximum(abs(p[:, 1]) - SIDE, 0); g = np.hypot(*q); g[(q[0] == 0) & (q[1] == 0)] = 9; i = g.argmin(); box.append((d.t[k], g[i], *p[i]))
    box = np.array(box); F = sorted(glob.glob(str(D / "pictures/*")), key=os.path.basename); F = [f for f in F if go < int(Path(f).stem) / 1000 < end]; M = np.empty((0, 5))
    if F:
        k = len(F) // 6 + 1
        with ProcessPoolExecutor(6) as pool: M = np.array(sum(pool.map(part, [F[i:i + k] for i in range(0, len(F), k)]), []))
    print(len(F), "pictures,", len(M), "with a lane")
    T = np.arange(go, end, .1); P = d.odometry(T); off = np.full(len(T), np.nan)
    if len(M):
        X = compose(d.odometry(M[:, 0]), np.column_stack((M[:, 3:5], 0 * M[:, 0])))[:, :2]
        for i, t in enumerate(T):
            near = np.flatnonzero((M[:, 0] < t) & (M[:, 0] > t - 6)); r = between(np.broadcast_to(P[i], (len(near), 3)), np.column_stack((X[near], 0 * near))); w = abs(r[:, 0]) < .14 if len(near) else []
            if np.count_nonzero(w) >= 2: off[i] = -np.median(r[w, 1])  # + : the robot is left of the middle
        print("half width of the lane by both tapes: %.3f m" % np.nanmedian(M[M[:, 1] > 1, 2]))
    v = np.hypot(np.gradient(P[:, 0], T), np.gradient(P[:, 1], T)); st = np.convolve(v, np.ones(5) / 5, "same") < .02
    for (a, name), (b, _) in zip(S, S[1:] + [(end, "")]):
        w = (T >= a) & (T < b); c = box[(box[:, 0] >= a) & (box[:, 0] < b)]
        if not len(c) or not w.any(): continue
        i = c[:, 1].argmin(); o = off[w]; o = o[np.isfinite(o)]; print("%6.1f %5.1f s  %-22s top speed %.2f  stands %4.1f s  nearest thing %5.1f cm at (%+.2f, %+.2f), %5.1f s%s" % (a - go, b - a, name, v[w].max(), .1 * st[w].sum(), 100 * c[i, 1], *c[i, 2:], c[i, 0] - go, "  off the middle %+.1f..%+.1f cm" % (100 * o.min(), 100 * o.max()) if len(o) else ""))
