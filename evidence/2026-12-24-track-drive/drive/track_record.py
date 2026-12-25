"""Record what the robot sees while people move it by hand: track_record.py FOLDER HZ SECONDS. Only listens.

Pictures go to FOLDER/pictures (PNG, name = stamp in ms; none with HZ 0), odometry to odom.csv, scans to scans-NNN.npz every
100 scans, so that little is lost if the power goes. The file FOLDER/stop ends the recording, and so do Ctrl+C and a closed
window. drive.sh runs it in the background, where Ctrl+C is ignored: there it records until the robot has stopped.
A folder that holds a recording already is refused: a recording is never written over.
"""
import csv, math, signal, sys, time
from pathlib import Path
import cv2, numpy as np, rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image, LaserScan
folder, hz, seconds = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
folder.mkdir(parents=True, exist_ok=True)
try: odom = open(folder / "odom.csv", "x", buffering=1)
except FileExistsError: sys.exit(f"{folder} holds a recording already, choose another name")
if hz: (folder / "pictures").mkdir(exist_ok=True)
rclpy.init(signal_handler_options=SignalHandlerOptions.NO); node = rclpy.create_node("track_record"); ended = []
for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    if signal.getsignal(s) != signal.SIG_IGN: signal.signal(s, lambda *_: ended.append(1))
ms = lambda m: m.header.stamp.sec * 1000 + m.header.stamp.nanosec // 1000000
last, pictures, scans, parts = 0, 0, [], 0
rows = csv.writer(odom); rows.writerow(["ms", "x", "y", "yaw", "v", "w"])
def on_image(m):
    global last, pictures
    t = ms(m)
    if t - last < 1000 / hz - 5: return
    last = t; a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :3 * m.width].reshape(m.height, m.width, 3)
    cv2.imwrite(str(folder / "pictures" / f"{t}.png"), a[..., ::-1] if m.encoding == "rgb8" else a, [cv2.IMWRITE_PNG_COMPRESSION, 1]); pictures += 1
def save():
    global parts
    if not scans: return
    n = max(len(s.ranges) for s in scans); r = np.full((len(scans), n), np.nan, np.float32)
    for i, s in enumerate(scans): r[i, :len(s.ranges)] = s.ranges
    np.savez_compressed(folder / f"scans-{parts:03d}.npz", ms=[ms(s) for s in scans], ranges=r, geometry=[(s.angle_min, s.angle_increment, s.scan_time, len(s.ranges), s.range_min, s.range_max) for s in scans])
    parts += 1; scans.clear()
def on_scan(m):
    scans.append(m)
    if len(scans) >= 100: save()
def on_odom(m):
    q = m.pose.pose.orientation; p = m.pose.pose.position; v = m.twist.twist
    rows.writerow([ms(m), round(p.x, 4), round(p.y, 4), round(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)), 5), round(v.linear.x, 4), round(v.angular.z, 4)])
if hz: node.create_subscription(Image, "/camera/image_raw", on_image, qos_profile_sensor_data)
node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
node.create_subscription(Odometry, "/odom", on_odom, qos_profile_sensor_data)
end, said = time.time() + seconds, 0
while time.time() < end and not ended and not (folder / "stop").exists():
    rclpy.spin_once(node, timeout_sec=.1)
    if time.time() - said > 5: said = time.time(); (folder / "status.txt").write_text(f"{pictures} pictures, {parts * 100 + len(scans)} scans\n")
save(); odom.close(); (folder / "status.txt").write_text(f"finished: {pictures} pictures, {parts} files of scans\n")
