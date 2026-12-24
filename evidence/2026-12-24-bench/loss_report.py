"""How each physical wheel stopped after a failure: loss_report.py CSV NAME=UNIX_TIME ... (clock of this computer)."""
import csv
import datetime as dt
import sys

tz = dt.timezone(dt.timedelta(hours=7))
R = [r for r in csv.DictReader(open(sys.argv[1])) if r["left_m"]]
t, L, Q = ([float(r[k]) for r in R] for k in ("time", "left_m", "right_m"))
for arg in sys.argv[2:]:
    name, at = arg.split("=")
    at = float(at)
    i = next(k for k in range(len(t)) if t[k] >= at)
    j = next((k for k in range(i, len(t)) if t[k] >= at + 5.4), len(t) - 1)
    print("%s, failure at %s" % (name, dt.datetime.fromtimestamp(at, tz).strftime("%H:%M:%S.%f")[:-4]))
    for wheel, v in (("LEFT ", L), ("RIGHT", Q)):
        moving = [k for k in range(i, j) if abs(v[k] - v[k - 1]) / (t[k] - t[k - 1]) > .006]
        last = moving[-1] if moving else i
        jump = [k for k in moving if t[k] - t[k - 1] < .3 and k - 1 not in moving and k - 2 not in moving and k > i + 3]
        print("   %s before %+.3f m/s, stood still %.2f s after the failure, went %+.1f cm%s" % (
            wheel, (v[i] - v[i - 15]) / (t[i] - t[i - 15]), t[last] - at, 100 * (v[last] - v[i]), ", moved again at +%.1f s" % (t[jump[0]] - at) if jump else ""))
    line = []
    for k in range(i, j, 2):
        line.append("%.1f: %2.0f/%2.0f %+.2f/%+.2f m%s" % (t[k] - at, (int(R[k]["servo1"]) - 1000) / 9, (int(R[k]["servo3"]) - 1000) / 9, (L[k] - L[k - 2]) / (t[k] - t[k - 2]), (Q[k] - Q[k - 2]) / (t[k] - t[k - 2]), R[k]["mode"]))
    for k in range(0, len(line), 7):
        print("     " + "  ".join(line[k:k + 7]))
