"""How near the robot came to the tapes and the blocks, by the recording of a drive: after_lap.py FOLDER. Uses the camera of the moment, not the map."""
import csv, glob, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import cv2, numpy as np
from autorace_lane import check_colors as CC
from autorace_lane.detector import detect, lane_middle
D = Path(sys.argv[1]).expanduser(); C = Path.home() / "autorace_ws/src/autorace-team/autorace_lane/config"
o = np.array([[float(q) for q in r] for r in list(csv.reader(open(D / "odom.csv")))[1:]]); T = o[:, 0] / 1000; o[:, 3] = np.unwrap(o[:, 3])
at = lambda t: np.array([np.interp(t, T, o[:, k]) for k in (1, 2, 3)])
F = sorted(glob.glob(str(D / "pictures/*.png")), key=os.path.basename); BODY = (-.205, .076, .1105)
def part(files):
    cv2.setNumThreads(1); st = CC.read_settings(C / "lane_detector_2026.yaml", C / "robocar_real.yaml"); cfg, width, out = st.detector, None, []
    for f in files:
        b = cv2.imread(f)
        if b is None: continue
        d = detect(b, cfg, 0., width); width = d.half_width_m or width; x, y, n = lane_middle(d, cfg)
        if n: p = replace(cfg.camera, lateral_m=0.).road_point(x, y, .75); out.append((int(os.path.basename(f)[:-4]) / 1000, n, *p))
    return out
if __name__ == "__main__":
    F = F[::2]; k = len(F) // 6 + 1
    with ProcessPoolExecutor(6) as pool: M = np.array(sum(pool.map(part, [F[i:i + k] for i in range(0, len(F), k)]), []))
    P = np.array([at(t) for t in M[:, 0]]); X = np.column_stack((P[:, 0] + np.cos(P[:, 2]) * M[:, 2] - np.sin(P[:, 2]) * M[:, 3], P[:, 1] + np.sin(P[:, 2]) * M[:, 2] + np.cos(P[:, 2]) * M[:, 3]))
    np.savez(D / "lane.npz", middles=np.column_stack((M, X)), odom=o)
    print(len(F), "pictures,", len(M), "with a lane,", int((M[:, 1] > 1).sum()), "by both tapes")
