"""Drive on the floor with spoken prompts: 1 m forward, 1 m back, a turn of about 70 degrees to the left and one to the right.

The lidar watches the way, a person stands at Safety. Nothing moves before that person has held the button.
Lines that begin with SAY are read aloud by speak.py on the Mac; "SAY!" cuts off what is being said.
Without --go nothing is armed or moved: the commands go to a topic that nobody reads.
"""
import argparse
import math
import os
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

from wheels import ArmMotors, HOLD, ModeSwitch, Stop, Trigger, Wheels

FRONT, BACK, HALF, SWEEP = .07, -.22, .11, .25  # of the body, metres from the middle of the axle
ROOM = {"forward": .35, "back": .35, "turn": .07}  # the robot stops when less is left
START = {"forward": 1.4, "back": 1.4, "turn": .15}  # and does not begin a step with less
STEPS = (("forward", .10, 0., 10., "Еду вперёд на метр."), ("back", -.10, 0., 10., "Теперь назад на метр."),
         ("turn left", 0., .30, 4., "Поворачиваю налево."), ("turn right", 0., -.30, 4., "Поворачиваю направо."))
SIDES = ("спереди", "спереди слева", "слева", "сзади слева", "сзади", "сзади справа", "справа", "спереди справа")
ROBOT_DOMAIN = "83"


def base_points(ranges, angle_min, step, mount):
    """Points of a scan in base_link; mount is x, y and the turn of the lidar there."""
    r = np.array(ranges, float)
    r[~np.isfinite(r) | (r < .03) | (r > 8.)] = np.nan
    a = angle_min + np.arange(len(r)) * step + mount[2]
    return mount[0] + r * np.cos(a), mount[1] + r * np.sin(a)


def free_way(x, y):
    """Metres left ahead of the body, behind it and around it when it turns, and the side of the nearest thing around."""
    near = lambda pick, value: float(np.min(value[pick])) if pick.any() else 9.
    seen = np.isfinite(x)
    around = seen & ~((x > BACK - .01) & (x < FRONT + .01) & (abs(y) < HALF + .01))
    away = np.hypot(x, y)
    gaps = {"forward": near(seen & (x > FRONT) & (abs(y) < HALF + .06), x) - FRONT,
            "back": near(seen & (x < BACK) & (abs(y) < HALF + .06), -x) + BACK,
            "turn": near(around, away) - SWEEP}
    k = int(np.argmin(np.where(around, away, 99.)))
    return gaps, SIDES[int(round(math.degrees(math.atan2(y[k], x[k])) / 45)) % 8] if around.any() else ""


def centimetres(metres):
    return f"{max(5, round(metres * 20) * 5)} сантиметров"


class FloorDrive(Wheels):
    def __init__(self, go):
        self.kind, self.blocked, self.scan_at, self.gaps, self.side = None, 0, 0., {}, ""
        self.mount, self.scans, self.poses, self.marks, self.prompted = None, [], [], [], -99.
        super().__init__(go)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_pose, 10)

    def say(self, text, at_once=False):
        self.marks.append((time.time(), "said " + text))
        print(f"{'SAY!' if at_once else 'SAY'} {text}", flush=True)

    def on_pose(self, m):
        q, p, t = m.pose.pose.orientation, m.pose.pose.position, m.twist.twist
        self.poses.append((time.time(), p.x, p.y, 2 * math.atan2(q.z, q.w), t.linear.x, t.angular.z))

    def on_scan(self, m):
        if self.mount is None:
            if not self.tf.can_transform("base_link", m.header.frame_id, Time()):
                return
            t = self.tf.lookup_transform("base_link", m.header.frame_id, Time()).transform
            self.mount = t.translation.x, t.translation.y, 2 * math.atan2(t.rotation.z, t.rotation.w)
        x, y = base_points(m.ranges, m.angle_min, m.angle_increment, self.mount)
        self.scans.append((time.time(), m.angle_min, m.angle_increment, np.nan_to_num(np.array(m.ranges), posinf=0.)))
        self.scan_at = time.monotonic()
        self.gaps, self.side = free_way(x, y)
        self.blocked = self.blocked + 1 if self.kind and self.gaps[self.kind] < ROOM[self.kind] else 0

    def outside_stop(self):
        why = super().outside_stop()
        if why is None and time.monotonic() - self.scan_at > .7:
            why = "no scans from the lidar"
        if why is None and self.blocked >= 2:
            why = f"obstacle {self.gaps[self.kind]:.2f} m away ({self.kind}, {self.side})"
        return why

    def obstacle(self, kind):
        if kind == "turn":
            return f"Близко предмет {self.side}, до него {centimetres(self.gaps[kind])}."
        return f"{'Впереди' if kind == 'forward' else 'Сзади'} предмет, до него {centimetres(self.gaps[kind])}."

    def wait_for_room(self, kind, armed=True, seconds=120.):
        """Go on once the way has been free for a second; until then say what is in the way, without hurry."""
        end, free_since, told = time.monotonic() + seconds, None, -99.
        while time.monotonic() < end:
            self.spin(.1)
            if time.monotonic() - self.scan_at > .7:
                raise Stop("no scans from the lidar")
            if self.status.armed != armed:
                raise Stop("armed or disarmed from outside")
            if armed and not self.status.flying:
                raise Stop("Safety was pressed, safety_off=False")
            if self.gaps[kind] >= START[kind]:
                free_since = free_since or time.monotonic()
                if time.monotonic() - free_since >= 1.:
                    return
            else:
                free_since = None
                if time.monotonic() - told > 12.:
                    told = time.monotonic()
                    self.say(self.obstacle(kind) + " Жду, пока освободится место.")
        raise Stop(f"the way is not free ({kind})")

    def wait_for_button(self, released, text, seconds):
        """Repeat the prompt until the person has brought Safety to the wanted state."""
        end, told = time.monotonic() + seconds, -99.
        while time.monotonic() < end:
            self.spin(.1)
            if not self.status.armed:
                raise Stop("disarmed from outside")
            if self.status.flying == released:
                return
            if time.monotonic() - told > 15.:
                told = time.monotonic()
                self.say(text)
        raise Stop("Safety was not pressed in time")

    def drive(self, name, v, w, seconds):
        self.kind, self.blocked = ("forward" if v > 0 else "back" if v < 0 else "turn"), 0
        self.marks.append((time.time(), "start " + name))
        try:
            super().drive(name, v, w, seconds)
        finally:
            self.kind = None
            self.marks.append((time.time(), "end " + name))

    def show_gaps(self):
        print("free way: forward %.2f m, back %.2f m, around when turning %.2f m (%s)" % (
            *(self.gaps[k] for k in ("forward", "back", "turn")), self.side), flush=True)

    def save(self, path):
        """Scans as the lidar sent them, in millimetres, 0 where no echo came back."""
        ranges = np.zeros((len(self.scans), max(len(s[3]) for s in self.scans)), np.uint16)
        for row, s in zip(ranges, self.scans):
            row[:len(s[3])] = np.clip(s[3] * 1000, 0, 65535).round()
        np.savez_compressed(path, scan_t=np.array([s[0] for s in self.scans]), ranges_mm=ranges, mount=np.array(self.mount),
                            angles=np.array([s[1:3] for s in self.scans]), poses=np.array(self.poses),
                            mark_t=np.array([t for t, _ in self.marks]), marks=np.array([n for _, n in self.marks]))


def spoken(node, reason, armed):
    """What to say about a stop, short."""
    text = str(reason)
    if "obstacle" in text:
        kind = text.split("(")[1].split(",")[0]
        return "Стою. " + node.obstacle(kind)
    if "safety_off=False" in text:
        return "Кнопка сработала, стою."
    if "no scans" in text:
        return "Стою. Нет данных лидара."
    return "Стою. Проезд остановлен, причина на экране." if armed else "Проезд не начат, причина на экране."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--fake", action="store_true", help="talk to fake_robot.py, never in the domain of the robot")
    parser.add_argument("--wait", type=float, default=240., help="seconds given to the person at Safety")
    parser.add_argument("--out", default="floor.npz")
    parser.add_argument("--seconds-factor", type=float, default=1., help="shorter steps for the tests")
    args = parser.parse_args()
    if args.fake == (os.environ.get("ROS_DOMAIN_ID") == ROBOT_DOMAIN):
        raise SystemExit("--fake belongs to a domain of its own, the robot to domain " + ROBOT_DOMAIN)
    rclpy.init()
    node, ours, clean = FloorDrive(args.go), False, False
    try:
        if not node.wait(lambda: node.gaps and node.poses, 8.):
            raise Stop("no status, scans, lidar mount or odometry")
        node.spin(1.5)
        turned = math.degrees(math.atan2(math.sin(node.mount[2]), math.cos(node.mount[2])))
        print("lidar in base_link: x %.3f y %.3f turned by %.1f deg" % (*node.mount[:2], turned), flush=True)
        if abs(turned) > 5.:  # ours is turned by 2
            raise Stop("the model has the lidar turned, start robocar_runtime with laser_rpy:='0 0 0.037'")
        node.show_gaps()
        if node.status.armed:
            raise Stop("the robot is armed already, somebody else controls it")
        if node.count_publishers("/ap/status") != 1 or node.count_publishers("/cmd_vel") != (1 if args.go else 0):
            raise Stop("another robot or another source of commands is in the domain")
        for client in (node.arm, node.mode, node.enable):
            if not client.wait_for_service(timeout_sec=3.):
                raise Stop(f"{client.srv_name} is not available")
        print("before arming:", node.call(node.prearm, Trigger.Request()).message, "| mode", node.status.mode, flush=True)
        if args.go:
            for kind in ("forward", "turn"):
                node.wait_for_room(kind, armed=False)
            if node.status.mode != HOLD:
                node.set_mode(HOLD)
            ours = True
            if not node.call(node.arm, ArmMotors.Request(arm=True)).result or not node.wait(lambda: node.status.armed, 2.):
                raise Stop("the Pixhawk refused to arm")
            print("ARMED in Hold", flush=True)
            node.spin(1.5)
            if node.status.flying:  # released earlier; the start has to be the decision of the person at the robot
                node.wait_for_button(False, "Место есть. Удержите кнопку, пока она не замигает.", args.wait)
                node.say("Замигала, отпустите.")
                node.spin(3.)
            node.wait_for_button(True, "Когда все готовы, удержите кнопку до ровного света. После этого робот поедет.", args.wait)
            print("Safety is released, starting in 8 s", flush=True)
            node.say("Хорошо. Отойдите от робота, он поедет через восемь секунд.")
            node.spin(8.)
            node.wait_for_room("turn")
        else:
            node.say("Проверка голоса. Робот никуда не поедет.")
            node.spin(3.5)
        for name, v, w, seconds, text in STEPS:
            kind = "forward" if v > 0 else "back" if v < 0 else "turn"
            if args.go:
                node.wait_for_room(kind)
            node.show_gaps()
            node.say(text)
            node.spin(2.5)
            node.drive(name, v, w, seconds * args.seconds_factor)
            node.spin(1.)
        clean = True
        print("ALL STEPS DONE", flush=True)
    except (Stop, KeyboardInterrupt) as reason:
        for _ in range(3 if ours else 0):  # first stop, then talk
            node.send(0., 0.)
        print("STOP:", reason, flush=True)
        if args.go or args.fake:
            node.say(spoken(node, reason, ours), at_once=True)
    finally:
        if ours:
            for _ in range(3):
                node.send(0., 0.)
                node.spin(.05)
            released = node.status.flying  # once disarmed the Pixhawk does not tell it any more
            for name, client, request in (("DISARM", node.arm, ArmMotors.Request(arm=False)),
                                          ("Hold", node.mode, ModeSwitch.Request(mode=HOLD))):
                try:
                    node.call(client, request)
                except BaseException as error:
                    print(f"{name} FAILED, press Safety: {error}", flush=True)
                    node.say("Моторы не выключились. Удержите кнопку, пока она не замигает.", at_once=True)
            node.spin(1.)
            if not node.status.armed:
                node.say(("Проезд закончен. " if clean else "") + "Моторы выключены. " + (
                    "Удержите кнопку, чтобы она замигала." if released else "Кнопка мигает, больше не нажимайте."))
        elif clean:
            node.say("Проверка закончена.")
        if node.scans:
            node.save(args.out)
        if node.status is not None:
            print(f"end: armed={node.status.armed} mode={node.status.mode}", flush=True)
        else:
            print("end: no status", flush=True)


if __name__ == "__main__":
    main()
