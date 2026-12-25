"""Helps to put the robot on the start: says what to move until it stands right, sees the red light and has stood still. Only listens."""
import math, sys, time
import cv2, numpy as np, rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
import place
from autorace_lane.start_brake import signal_color
X, Y, STILL = -1.65, -1.74, float(sys.argv[1]) if len(sys.argv) > 1 else 20.
rclpy.init(); n = rclpy.create_node("stand"); last, odom = [None], []
n.create_subscription(Image, "/camera/image_raw", lambda m: last.__setitem__(0, m), qos_profile_sensor_data)
def on_odom(m): p, q = m.pose.pose.position, m.pose.pose.orientation; odom.append((time.monotonic(), p.x, p.y, math.degrees(2 * math.atan2(q.z, q.w)))); del odom[:-400]
n.create_subscription(Odometry, "/odom", on_odom, qos_profile_sensor_data)
say = lambda t: print("SAY " + t, flush=True); said, spoke, good, end = "", 0., None, time.monotonic() + 420
while time.monotonic() < end:
    t = time.monotonic() + .5
    while time.monotonic() < t: rclpy.spin_once(n, timeout_sec=.05)
    m = last[0]
    if m is None: continue
    b = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :3 * m.width].reshape(m.height, m.width, 3); b = (b[..., ::-1] if m.encoding == "rgb8" else b).copy()
    r = place.find(b, (X, Y, 0.), (.28, .12, .32)); light = signal_color(b); now = time.monotonic(); move = [o for o in odom if now - o[0] < STILL]
    # Once the line is found, a picture that fits a little worse does not start the count again.
    if r is None or r[1] < (.72 if good is None else .62): text = "Не вижу клетчатую линию. Поставьте робота на старт, носом вперёд."; info = "share %.2f" % (0 if r is None else r[1])
    else:
        (x, y, a), share, _ = r; deg = math.degrees(a); ahead, left = 100 * (X - x), 100 * (Y - y); info = "x %.3f y %.3f %+.1f deg, share %.2f, light %s" % (x, y, deg, share, light)
        if abs(deg) > 6: text = "Поверните робота на %d градусов %s." % (round(abs(deg)), "вправо" if deg > 0 else "влево")
        elif abs(left) > 5: text = "Подвиньте робота на %d сантиметров %s." % (round(abs(left)), "влево" if left > 0 else "вправо")
        elif ahead > 6 or ahead < -6: text = "Подвиньте робота на %d сантиметров %s." % (round(abs(ahead)), "вперёд" if ahead > 0 else "назад")
        elif light != "red": text = "Место верное. Включите на светофоре красный."
        else: text = ""
    if text:
        good = None
        if text != said and now - spoke > 5 or now - spoke > 14: said, spoke = text, now; print(info); say(text)
        continue
    if good is None: good = now; print(info); say("Место верное, красный вижу. Не трогайте робота %d секунд." % STILL); said = "ok"; spoke = now
    if now - good > STILL and move and now - move[0][0] > STILL - 2:
        shift, turn = 1000 * math.hypot(move[-1][1] - move[0][1], move[-1][2] - move[0][2]), move[-1][3] - move[0][3]
        print("stood: moved %.1f mm, turned %.2f deg in %.0f s" % (shift, turn, STILL), flush=True)
        if shift < 8 and abs(turn) < .4: say("Стоит ровно. Начинаем."); print("end: ready", flush=True); sys.exit(0)
        say(("Робот сдвинулся." if shift >= 8 else "Курс ещё не успокоился.") + " Не трогайте робота ещё %d секунд." % STILL); good = now
print("end: not ready", flush=True); sys.exit(1)
