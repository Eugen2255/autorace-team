"""Wheel test on a stand: forward, back, left, right at 0.10 m/s or at --speed, then disarm.

Without --go nothing is armed or moved: the commands go to a topic that nobody reads.
"""
import argparse
import signal
import time

from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ArmMotors, ModeSwitch
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from std_srvs.srv import SetBool, Trigger

HOLD, GUIDED = 4, 15
SPEED = .10  # m/s
ALARM = "Моторы не выключились. Удержите кнопку, пока она не замигает."
STEPS = (("forward", 1, 0., 10.), ("back", -1, 0., 10.), ("turn left", 0, .30, 4.), ("turn right", 0, -.30, 4.))


SIGNALS = signal.SIGINT, signal.SIGTERM, signal.SIGHUP
caught = []


class Stop(Exception):
    pass


def init():
    """rclpy.init() for a program that switches the motors on.

    By default Ctrl+C, kill and a closed window shut ROS down at once, and nothing can switch the motors off any more.
    Here they raise KeyboardInterrupt in spin() and wait(), where no message is half read.
    """
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for number in SIGNALS:
        if signal.getsignal(number) != signal.SIG_IGN:  # set by nohup
            signal.signal(number, lambda n, _: caught.append(signal.Signals(n).name))


def ignore_signals():
    """Nothing may interrupt the switching off."""
    for number in SIGNALS:
        signal.signal(number, signal.SIG_IGN)
    caught.clear()


class Wheels(Node):
    def __init__(self, go):
        super().__init__("wheel_test")
        self.go, self.status, self.status_at, self.odom = go, None, 0., []
        self.released = False  # Safety; a disarmed Pixhawk does not tell it, so this is what it told last
        self.too_fast = .25  # m/s
        self.out = self.create_publisher(TwistStamped, "/cmd_vel" if go else "/wheel_test_rehearsal", 1)
        self.create_subscription(Status, "/ap/status", self.on_status, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", lambda m: self.odom.append(m.twist.twist), 1)
        self.arm = self.create_client(ArmMotors, "/ap/arm_motors")
        self.mode = self.create_client(ModeSwitch, "/ap/mode_switch")
        self.enable = self.create_client(SetBool, "/robocar/enable_control")
        self.prearm = self.create_client(Trigger, "/ap/prearm_check")

    def on_status(self, msg):
        self.status, self.status_at = msg, time.monotonic()
        if msg.armed:
            self.released = msg.flying

    def say(self, text, at_once=False):
        """A line that speak.py reads aloud on the Mac; at_once cuts off what is being said."""
        print(f"{'SAY!' if at_once else 'SAY'} {text}", flush=True)

    def spin_once(self, seconds):
        rclpy.spin_once(self, timeout_sec=min(seconds, .1))
        if caught:
            raise KeyboardInterrupt(caught[0])

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self.spin_once(left)

    def wait(self, test, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.status is not None and test():
                return True
            self.spin_once(.05)
        return False

    def call(self, client, request, seconds=3.):
        if not client.wait_for_service(timeout_sec=seconds):
            raise Stop(f"{client.srv_name} is not available")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=seconds)
        if not future.done():
            raise Stop(f"{client.srv_name} did not answer")
        return future.result()

    def set_mode(self, mode):
        if not self.call(self.mode, ModeSwitch.Request(mode=mode)).status or not self.wait(lambda: self.status.mode == mode, 2.):
            raise Stop(f"mode {mode} was not reached, the mode is {self.status.mode}")

    def switch_off(self, seconds=20.):
        """Disarm and return True once the Pixhawk itself has reported that the motors are off.

        Its answer to the request proves nothing: it may be a refusal, or get lost. Until the report comes, the person at
        Safety is asked to stop the motors, and the request is repeated.
        """
        def attempt(name, act):
            try:
                return act()
            except Exception as error:  # a broken callback must not keep the motors on either
                print(f"{name} FAILED: {error}", flush=True)

        end, alarm_at = time.monotonic() + seconds, 0.
        while True:
            for _ in range(3):
                attempt("the zero command", lambda: (self.send(0., 0.), self.spin(.05)))
            asked = time.monotonic()
            attempt("DISARM", lambda: self.call(self.arm, ArmMotors.Request(arm=False), 1.5))
            off = attempt("the report of the Pixhawk", lambda: self.wait(
                lambda: self.status_at > asked and not self.status.armed, 1.5))
            if not off and time.monotonic() > alarm_at:
                alarm_at = time.monotonic() + 8.
                self.say(ALARM, at_once=True)
            attempt("Hold", lambda: self.set_mode(HOLD))
            if off or time.monotonic() > end:
                return bool(off)

    def end_line(self, off=True):
        """The last line of every program; report.py and speak.py look for it."""
        state = "no status" if self.status is None else f"armed={self.status.armed} mode={self.status.mode}"
        return f"end: {state}" + ("" if off else ", THE MOTORS MAY STILL BE ON")

    def send(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x, msg.twist.angular.z = v, w
        self.out.publish(msg)

    def outside_stop(self):
        s = self.status
        if time.monotonic() - self.status_at > 1.5:
            return "no news from the Pixhawk"
        return None if s.armed and s.flying and s.mode == GUIDED else f"armed={s.armed} safety_off={s.flying} mode={s.mode}"

    def drive(self, name, v, w, seconds):
        if self.go:
            self.set_mode(GUIDED)
            answer = self.call(self.enable, SetBool.Request(data=True))
            if not answer.success:
                raise Stop("control was refused: " + answer.message)
        print(f"{name}: command {v:+.2f} m/s {w:+.2f} rad/s", flush=True)
        self.odom.clear()
        said = time.monotonic()
        end = said + (seconds if self.go else .5)
        while time.monotonic() < end:
            self.send(v, w)
            self.spin(.05)
            if self.go and (why := self.outside_stop()):
                raise Stop(f"stopped from outside during '{name}': {why}")
            if self.odom and (abs(self.odom[-1].linear.x) > self.too_fast or abs(self.odom[-1].angular.z) > 1.):
                raise Stop(f"too fast during '{name}': {self.odom[-1].linear.x:+.2f} m/s {self.odom[-1].angular.z:+.2f} rad/s")
            if self.odom and time.monotonic() - said >= 2.:
                said = time.monotonic()
                print(f"    {self.odom[-1].linear.x:+.3f} m/s {self.odom[-1].angular.z:+.3f} rad/s", flush=True)
        last = self.odom[-10:]
        self.send(0., 0.)
        if last:
            print(f"    measured in the last second: {sum(t.linear.x for t in last)/len(last):+.3f} m/s, "
                  f"{sum(t.angular.z for t in last)/len(last):+.3f} rad/s", flush=True)
        if self.go and not self.wait(lambda: self.status.mode == HOLD, 2.):
            self.set_mode(HOLD)
        self.spin(1.2 if self.go else .1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--wait", type=float, default=40., help="seconds given to the person at Safety")
    parser.add_argument("--speed", type=float, default=SPEED, help="m/s, at most 0.30")
    args = parser.parse_args()
    if not 0 < args.speed <= .30:
        parser.error("the speed must be above 0 and at most 0.30 m/s")
    go = args.go
    init()
    node = Wheels(go)
    node.too_fast = max(node.too_fast, args.speed + .10)
    ours, clean, off = False, False, True  # only what this script armed is disarmed by it
    try:
        if not node.wait(lambda: True, 5.):
            raise Stop("no /ap/status")
        node.spin(1.5)
        if node.status.armed:
            raise Stop("the robot is armed already, somebody else controls it")
        if node.count_publishers("/ap/status") != 1 or node.count_publishers("/cmd_vel") != (1 if go else 0):
            raise Stop("another robot or another source of commands is in the domain")
        for client in (node.arm, node.mode, node.enable):
            if not client.wait_for_service(timeout_sec=3.):
                raise Stop(f"{client.srv_name} is not available")
        print("before arming:", node.call(node.prearm, Trigger.Request()).message, "| mode", node.status.mode, flush=True)
        if go:
            if node.status.mode != HOLD:
                node.set_mode(HOLD)
            ours = True
            if not node.call(node.arm, ArmMotors.Request(arm=True)).result or not node.wait(lambda: node.status.armed, 2.):
                raise Stop("the Pixhawk refused to arm")
            print("ARMED in Hold", flush=True)
            if not node.wait(lambda: node.status.flying, 1.):
                print("WAITING FOR SAFETY: hold the button until its light is steady", flush=True)
                if not node.wait(lambda: node.status.flying or not node.status.armed, args.wait):
                    raise Stop(f"Safety was not released in {args.wait:.0f} s")
                if not node.status.armed:
                    raise Stop("disarmed from outside while waiting for Safety")
            print("Safety is released, starting in 8 s", flush=True)
            node.spin(8.)
        for name, way, w, seconds in STEPS:
            node.drive(name, way * args.speed, w, seconds)
        clean = True
    except (Stop, KeyboardInterrupt) as reason:
        print("STOP:", reason, flush=True)
    finally:
        ignore_signals()
        if ours:
            off = node.switch_off()
        if clean and off:
            print("ALL STEPS DONE", flush=True)
        print(node.end_line(off), flush=True)
    return 0 if clean and off else 1


if __name__ == "__main__":
    raise SystemExit(main())
