"""Clearances of a lap in the world with the blocks of the real track: score_real.py run.json..."""
import json, runpy, sys
import cv2, numpy as np
from pathlib import Path
E = Path("/home/ubuntu/robotics/autorace_ws/src/autorace-team/evidence"); sys.path.insert(0, str(E / "2026-12-03-full-lap")); import score_lap as S
G = runpy.run_path(str(E / "2026-12-02-pr13-course/score_course.py")); M = Path("/home/ubuntu/robotics/autorace_ws/src/my_robot/robot_bringup/worlds/autorace_2026/meshes")
import re, xml.etree.ElementTree as ET
def blocks(world):
    out = []
    for m in ET.parse(world).iter("model"):
        if re.fullmatch("work_block_[123]", m.get("name", "")): x, y = (float(k) for k in m.find("pose").text.split()[:2]); a, b = (float(k) / 2 for k in m.find(".//box/size").text.split()[:2]); out.append((x, y, a, b))
    return out
pix = G["pixels"]; sf = G["surface"]
road = sf(M, 1); white = G["longitudinal_tape"](sf(M, 2), 2.44); yellow = G["longitudinal_tape"](sf(M, 3), 1.75); st = (road | sf(M, 7) | sf(M, 9) | sf(M, 14)) & (~(white | yellow)).astype(np.uint8); lo, hi = pix(np.array([[-.96, .48], [-.94, 1.17]])); cv2.rectangle(st, tuple(lo), tuple(hi), 0, -1)
for f in sys.argv[1:]:
    run = json.loads(Path(f).read_text()); P = np.array(run["poses"]); stage = [(t, s) for t, s in run["stage"]]; free = np.ones_like(road); B = blocks(str(Path(f).parent) + ".sdf"); print(B)
    for x, y, a, b in B + [(-1.22 if run["occupied"] == "left" else -.68, .85, .06, .09)]: lo, hi = pix(np.array([[x - a, y - b], [x + a, y + b]])); cv2.rectangle(free, tuple(lo), tuple(hi), 0, -1)
    lane, block = G["clearances"](P, S.signed(st, G["SCALE"])), G["clearances"](P, S.signed(free, G["SCALE"])); print(f, run["outcome"], "finished %.1f s" % stage[-1][0], "| whole lap: to the tape %.1f cm, to the obstacles %.1f cm" % (100 * lane.min(), 100 * block.min()))
    for (t0, s), (t1, _) in zip(stage, stage[1:] + [(P[-1, 0], "")]):
        m = (P[:, 0] >= t0) & (P[:, 0] < t1)
        if m.sum() > 5: k = np.flatnonzero(m)[lane[m].argmin()]; print("   %-24s %6.1f s  tape %5.1f cm at (%.2f, %.2f)  obstacles %5.1f cm" % (s, t1 - t0, 100 * lane[m].min(), P[k, 1], P[k, 2], 100 * block[m].min()))
    st_ = [(round(t, 1), s) for t, s in run["status"] if s in ("backing_up", "off_route", "waiting_first_block")]; print("   events:", st_[:12], "first block:", run["first_block"], "cell:", run["free_cell"])
