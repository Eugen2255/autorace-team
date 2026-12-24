"""Speed of each wheel in every period when the motors got throttle. The left wheel is on AUX5/6, the right one on AUX3/4."""
import csv
import datetime as dt
import sys

tz = dt.timezone(dt.timedelta(hours=7))
begin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.
R = [r for r in csv.DictReader(open(sys.argv[1])) if r["left_m"] and float(r["time"]) >= begin]
t = [float(r["time"]) for r in R]
left, right = [float(r["left_m"]) for r in R], [float(r["right_m"]) for r in R]
steps, cur = [], None
for i, r in enumerate(R):
    if int(r["servo1"]) > 1000 or int(r["servo3"]) > 1000:
        if cur is None or t[i] - t[cur[1]] > .35:
            cur = [i, i]
            steps.append(cur)
        cur[1] = i
print("samples", len(R), "periods with throttle", len(steps))
for a, b in steps:
    if t[b] - t[a] < .6:
        continue
    k = next(i for i in range(a, b + 1) if t[i] >= t[b] - min(3., (t[b] - t[a]) / 2))
    out = []
    for name, v in (("LEFT", left), ("RIGHT", right)):
        moving = [t[i] - t[i - 1] for i in range(a + 1, b + 1) if abs(v[i] - v[i - 1]) > .0003]
        out.append(f"{name} {v[b] - v[a]:+.3f} m, last part {(v[b] - v[k]) / (t[b] - t[k]):+.3f} m/s, moving {100 * sum(moving) / (t[b] - t[a]):.0f} % of the time")
    print(f"{dt.datetime.fromtimestamp(t[a], tz):%H:%M:%S} {t[b] - t[a]:4.1f} s  MAIN1 up to {max(int(r['servo1']) for r in R[a:b + 1])} MAIN3 up to {max(int(r['servo3']) for r in R[a:b + 1])} | " + " | ".join(out))
