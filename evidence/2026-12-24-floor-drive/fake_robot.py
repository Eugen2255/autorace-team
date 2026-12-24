"""A robot that does not exist: tests floor_drive.py without the real one. Never runs in domain 83.

fake_robot.py SCENARIO       plays the Pixhawk, robocar_runtime, the lidar and the person at Safety, starts
                             floor_drive.py against them, reacts to what it says and checks what it did
"""
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np

if os.environ.get("ROS_DOMAIN_ID") in (None, "", "0", "23", "83"):
    raise SystemExit("run this in a domain of its own")

import rclpy
from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ArmMotors, ModeSwitch
from geometry_msgs.msg import TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_srvs.srv import SetBool, Trigger
from tf2_ros import StaticTransformBroadcaster

ROOM = 6., 5.
LIDAR_TURNED = .037  # to the left, as on the real robot


class Fake(Node):
    def __init__(self, safety_off, lidar_turned):
        super().__init__("fake_robot")
        self.armed, self.mode, self.safety_off, self.enabled = False, 4, safety_off, False
        self.x, self.y, self.yaw, self.v, self.w, self.cmd, self.cmd_at = 2., 2.5, 0., 0., 0., (0., 0.), 0.
        self.things, self.scans_on, self.path, self.was_armed, self.n = [], True, [], False, 0
        self.covered, self.refusals, self.cut, self.asked = 0., 0, False, 0  # half of the covered angle ahead; of Disarm; the link
        self.status = self.create_publisher(Status, "/ap/status", qos_profile_sensor_data)
        self.odom = self.create_publisher(Odometry, "/odom", 10)
        self.scan = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.create_subscription(TwistStamped, "/cmd_vel", self.on_command, 1)
        self.pixhawk = [self.create_service(ArmMotors, "/ap/arm_motors", self.on_arm),
                        self.create_service(ModeSwitch, "/ap/mode_switch", self.on_mode)]
        self.create_service(SetBool, "/robocar/enable_control", self.on_enable)
        self.create_service(Trigger, "/ap/prearm_check", lambda _, r: (setattr(r, "success", True), setattr(r, "message", "Vehicle is Armable"), r)[2])
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "base_link", "laser_frame"
        t.transform.translation.x, t.transform.translation.z = -.13, .1135
        t.transform.rotation.z, t.transform.rotation.w = math.sin(lidar_turned / 2), math.cos(lidar_turned / 2)
        self.tf = StaticTransformBroadcaster(self)
        self.tf.sendTransform(t)
        self.create_timer(.05, self.step)

    def on_command(self, m):
        self.cmd, self.cmd_at = (m.twist.linear.x, m.twist.angular.z), time.monotonic()

    def on_arm(self, q, r):
        self.asked += not q.arm
        r.result = q.arm or self.asked > self.refusals
        if r.result:
            self.armed = q.arm
        self.was_armed |= q.arm
        return r

    def on_mode(self, q, r):
        self.mode, r.status, r.curr_mode = q.mode, True, q.mode
        self.enabled &= q.mode == 15
        return r

    def on_enable(self, q, r):
        r.success = self.enabled = q.data and self.armed and self.mode == 15
        self.cmd_at = time.monotonic() + .5
        return r

    def step(self):
        if self.enabled and (time.monotonic() - self.cmd_at > .3 or not self.armed):
            self.enabled, self.mode = False, 4
        self.v, self.w = self.cmd if self.enabled and self.armed and self.safety_off else (0., 0.)
        self.yaw += self.w * .05
        self.x += self.v * math.cos(self.yaw) * .05
        self.y += self.v * math.sin(self.yaw) * .05
        self.path.append((time.monotonic(), self.x, self.y, self.yaw))
        self.n += 1
        if self.n % 2:
            return
        while self.cut and self.pixhawk:
            self.destroy_service(self.pixhawk.pop())
        if not self.cut:
            self.status.publish(Status(armed=self.armed, mode=self.mode, flying=self.armed and self.safety_off))
        o = Odometry()
        o.pose.pose.position.x, o.pose.pose.position.y = self.x - 2., self.y - 2.5
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        o.twist.twist.linear.x, o.twist.twist.angular.z = self.v, self.w
        self.odom.publish(o)
        if self.scans_on:
            self.scan.publish(self.look())

    def look(self):
        count = 440 + self.n % 17  # the real driver sends scans of changing length too
        m = LaserScan(angle_min=0., angle_max=2 * math.pi, angle_increment=2 * math.pi / count, range_min=.02, range_max=12.)
        m.header.frame_id = "laser_frame"
        a = self.yaw + LIDAR_TURNED + np.arange(count) * m.angle_increment
        c, s = np.cos(a), np.sin(a)
        x, y = self.x - .13 * math.cos(self.yaw), self.y - .13 * math.sin(self.yaw)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.minimum(np.where(c > 0, (ROOM[0] - x) / c, -x / c), np.where(s > 0, (ROOM[1] - y) / s, -y / s))
        for ox, oy, size in self.things:
            along, across = (ox - x) * c + (oy - y) * s, (oy - y) * c - (ox - x) * s
            hit = (along > 0) & (abs(across) < size)
            r[hit] = np.minimum(r[hit], along[hit] - np.sqrt(size ** 2 - across[hit] ** 2))
        r[np.cos(a - self.yaw) > math.cos(self.covered)] = np.nan
        m.ranges = [float(v) for v in r]
        return m

    def put(self, ahead, left, size=.05):
        """A thing in the frame of the robot, as it stands now."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.things.append((self.x + ahead * c - left * s, self.y + ahead * s + left * c, size))


def run(name):
    safety_off = name in ("released", "pressed")
    robot = Fake(safety_off, math.pi if name == "turned" else LIDAR_TURNED)
    if name == "ahead":
        robot.put(-.22 - .45, 0.)   # stands behind and must not stop the way forward
    if name == "busy":
        robot.put(.07 + .80 + .05, .05)
    if name == "covered":
        robot.covered = math.radians(40)
    if name == "refused":
        robot.refusals = 2
    command = [sys.executable, "-u", "floor_drive.py", "--go", "--fake", "--wait", "40", "--seconds-factor", ".35", "--out", f"/tmp/fake-{name}.npz"]
    program = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    lines, event = [], {}
    later = lambda seconds, do: threading.Timer(seconds, do).start()

    def hear(line):
        if "пока она не замигает" in line:
            event["asked to block"] = len(robot.path)
            later(2., lambda: setattr(robot, "safety_off", False))
        if "до ровного света" in line:
            event["asked to release"] = len(robot.path)
            later(2., lambda: (setattr(robot, "safety_off", True), event.setdefault("released", len(robot.path))))
        if "Жду, пока освободится" in line and name in ("busy", "steps in"):
            later(3., robot.things.clear)
        if "Лидар не видит" in line and name == "covered":
            later(3., lambda: setattr(robot, "covered", 0.))
        if "Еду вперёд" in line and name == "steps in" and "announced" not in event:
            event["announced"] = len(robot.path)
            later(1., lambda: (robot.put(.07 + .60 + .05, 0.), event.setdefault("put", len(robot.path))))
        if "Моторы не выключились" in line:
            event.setdefault("alarm", len(robot.path))
        if line.startswith("forward: command"):
            event["drives"] = len(robot.path)
            if name == "ahead":
                later(1.5, lambda: (robot.put(.07 + .30 + .05, .03), event.setdefault("put", len(robot.path))))
            if name == "pressed":
                later(1.5, lambda: (setattr(robot, "safety_off", False), event.setdefault("put", len(robot.path))))
            if name == "silent":
                later(1.5, lambda: (setattr(robot, "scans_on", False), event.setdefault("put", len(robot.path))))
            if name == "blinded":
                later(1.5, lambda: (setattr(robot, "covered", math.radians(40)), event.setdefault("put", len(robot.path))))
            if name == "cut off":
                later(1.5, lambda: (setattr(robot, "cut", True), event.setdefault("put", len(robot.path))))
        if line.startswith("back: command") and name == "behind":
            later(1.5, lambda: (robot.put(-.22 - .30 - .05, 0.), event.setdefault("put", len(robot.path))))
        if line.startswith("turn left: command") and name == "beside":
            later(.4, lambda: (robot.put(0., .34), event.setdefault("put", len(robot.path))))

    def read():
        for line in program.stdout:
            lines.append(line.rstrip())
            hear(line)
    reader = threading.Thread(target=read)
    reader.start()
    end = time.monotonic() + 100
    while program.poll() is None and time.monotonic() < end:
        rclpy.spin_once(robot, timeout_sec=.05)
    if program.poll() is None:
        program.kill()
        lines.append("KILLED after 100 s")
    reader.join()
    path = np.array(robot.path)
    log = "\n".join(lines)
    said = "\n".join(l for l in lines if l.startswith("SAY"))
    after = path[event["put"]:] if "put" in event else path[-1:]
    slid = float(np.hypot(*(after[-1, 1:3] - after[0, 1:3])))
    turned = abs(math.degrees(after[-1, 3] - after[0, 3]))
    began = event.get("released", len(path) - 1)
    checks = {"disarmed at the end": not robot.armed, "stands at the end": robot.v == 0 == robot.w,
              "did not move before the button": bool(np.ptp(path[:began + 1, 1:], axis=0).max() < 1e-9)}
    if name in ("blocked", "released", "busy", "covered", "steps in", "refused"):
        checks |= {"all steps": "ALL STEPS DONE" in log, "back at the start": abs(path[-1, 1] - 2.) < .05 and abs(path[-1, 3]) < .1,
                   "reached the far point": path[:, 1].max() - 2. > .3, "asks to press at the end": "Проезд закончен. Моторы выключены. Удержите" in said}
    if name == "released":
        checks |= {"asked to block first": event.get("asked to block", 9e9) < event.get("asked to release", 0)}
    if name == "blocked":
        checks |= {"did not ask to block": "asked to block" not in event}
    if name == "busy":
        checks |= {"named the thing": "Впереди предмет, до него 80 сантиметров. Жду" in said}
    if name == "ahead":
        checks |= {"stopped for it": "(forward" in log and "SAY! Стою. Впереди предмет" in said, "within 15 cm": slid < .15}
    if name == "behind":
        checks |= {"stopped for it": "(back" in log and "SAY! Стою. Сзади предмет" in said, "within 15 cm": slid < .15}
    if name == "beside":
        checks |= {"stopped for it": "(turn, слева" in log and "Близко предмет" in said, "within 15 deg": turned < 15}
    if name == "pressed":
        checks |= {"stopped": "SAY! Кнопка сработала" in said and slid < .1, "does not ask to press again": "больше не нажимайте" in said and "чтобы она замигала" not in said}
    if name == "covered":
        checks |= {"says so": "SAY Лидар не видит, что впереди. Жду." in said}
    if name == "steps in":
        checks |= {"named the thing": "Впереди предмет, до него 60 сантиметров. Жду" in said, "announced it twice": said.count("Еду вперёд на метр") == 2,
                   "did not move meanwhile": bool(np.ptp(path[:event["drives"], 1:], axis=0).max() < 1e-9)}
    if name == "blinded":
        checks |= {"stopped for it": "does not see the way (forward)" in log and "SAY! Стою. Лидар не видит, что впереди." in said, "within 15 cm": slid < .15}
    if name == "refused":
        checks |= {"asked for the button": "alarm" in event, "asked again": robot.asked == 3,
                   "done only then": log.index("Моторы не выключились") < log.index("Моторы выключены") < log.index("ALL STEPS DONE")}
    if name == "cut off":
        checks |= {"asked for the button": "alarm" in event and said.count("Моторы не выключились") > 1, "within 20 cm": slid < .2,
                   "does not say that all is well": "ALL STEPS DONE" not in log and "Моторы выключены" not in said and "MAY STILL BE ON" in log}
        checks.pop("disarmed at the end")
    done = name in ("blocked", "released", "busy", "covered", "steps in", "refused")
    checks |= {"exit code": program.returncode == (0 if done else 1)}
    if name == "silent":
        checks |= {"stopped": "SAY! Стою. Нет данных лидара" in said, "within 20 cm": slid < .2}
    if name == "turned":
        checks = {"never armed": not robot.was_armed, "says so": "the model has the lidar turned" in log and "Проезд не начат" in said}
    bad = [k for k, ok in checks.items() if not ok]
    print(f"{'PASS' if not bad else 'FAIL'} {name}: {len(checks)} checks, slid {slid * 100:.0f} cm, turned {turned:.0f} deg after the event" + (f"; WRONG: {bad}" if bad else ""))
    open(f"fake-{name}.log".replace(" ", "-"), "w", encoding="utf-8").write(log + "\n")
    return not bad


if __name__ == "__main__":
    rclpy.init()
    sys.exit(0 if run(sys.argv[1]) else 1)
