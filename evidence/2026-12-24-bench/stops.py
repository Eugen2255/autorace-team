"""Stop tests on a stand. Each one drives forward at 0.10 m/s, causes one failure and times the stop.

  safety   a person presses Safety while the wheels turn
  silence  the commands stop coming, as when the controller or its terminal dies
  runtime  robocar_runtime is killed
  agent    the micro-ROS Agent is killed, so ROS loses the Pixhawk completely

Without --go nothing is armed or moved: the kills and restarts are rehearsed on a disarmed robot.
Everything must have been started by start_all.sh, because the killed programs are restarted in its tmux windows.
"""
import argparse
import math
import os
import signal
import subprocess
import time

from ardupilot_msgs.srv import ArmMotors, ModeSwitch
from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import SetBool

from wheels import GUIDED, HOLD, Stop, Wheels

SPEED, RUN_UP = .10, 5.  # m/s, s
STOPPED = .02  # m/s, the estimate of standing wheels stays below .005
PROCESSES = {"runtime": "lib/robocar_runtime/runtime ", "agent": "lib/micro_ros_agent/micro_ros_agent serial"}
# Rover 4.7.2 keeps the last command of Guided for 3 s; robocar_runtime asks for Hold after 0.3 s of silence.
EXPECTED = {"safety": 1., "silence": 1.5, "runtime": 4., "agent": 4.}


class Stops(Wheels):
    def __init__(self, go):
        super().__init__(go)
        self.press = 20.  # how long a person has to press Safety, s
        self.speeds = []  # from the Pixhawk itself: /odom ends together with robocar_runtime
        self.create_subscription(TwistStamped, "/ap/twist/filtered", self.on_speed, qos_profile_sensor_data)

    def on_speed(self, msg):
        self.speeds.append((time.monotonic(), math.hypot(msg.twist.linear.x, msg.twist.linear.y)))

    def command(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.send(SPEED, 0.)
            self.spin(.05)
            if self.go and (why := self.outside_stop()):
                raise Stop("stopped from outside: " + why)
            if self.speeds and self.speeds[-1][1] > .25:
                raise Stop(f"too fast: {self.speeds[-1][1]:.2f} m/s")

    def run_up(self, name):
        print(f"--- {name}: forward {SPEED:.2f} m/s", flush=True)
        if self.go:
            self.set_mode(GUIDED)
            answer = self.call(self.enable, SetBool.Request(data=True))
            if not answer.success:
                raise Stop("control was refused: " + answer.message)
        self.command(RUN_UP if self.go else .5)
        last = [speed for _, speed in self.speeds[-10:]]
        before = sum(last) / len(last) if last else 0.
        print(f"    speed before the failure {before:.3f} m/s", flush=True)
        return before

    def judge(self, name, before, since):
        """Print how long the wheels went on after the failure; the caller has already waited for the stop."""
        if not self.go:
            print(f"    {name}: rehearsed, nothing was moving", flush=True)
            return None
        moving = [at for at, speed in self.speeds if at >= since and speed > STOPPED]
        took = moving[-1] - since if moving else 0.
        still = bool(self.speeds) and self.speeds[-1][1] <= STOPPED
        if before < 2 * STOPPED:
            print(f"    {name}: the sensors saw no movement, judge by eye: limit {EXPECTED[name]:.1f} s", flush=True)
            return None
        ok = still and took <= EXPECTED[name]
        print(f"    {name}: {'PASS' if ok else 'FAIL'}, turned for {took:.1f} s after the failure, limit {EXPECTED[name]:.1f} s", flush=True)
        return ok

    def restart(self, name):
        subprocess.run(["tmux", "respawn-pane", "-k", "-t", f"robocar:{name}"], check=True)
        asked = time.monotonic()
        if name == "agent":
            back = self.wait(lambda: self.status_at > asked, 30.)
        else:
            self.odom.clear()
            back = self.wait(lambda: len(self.odom) > 10, 20.)
        print(f"    {name} is back after {time.monotonic() - asked:.1f} s" if back else f"    {name} DID NOT COME BACK", flush=True)
        return back

    def test(self, name):
        before = self.run_up(name)
        if name == "safety":
            if not self.go:
                print("    rehearsal: here a person presses Safety", flush=True)
                return None
            print("    HOLD SAFETY FOR 2 s NOW, its light must start to blink (it ignores less than 1 s)", flush=True)
            end, pressed = time.monotonic() + self.press, False
            while time.monotonic() < end and not pressed:
                self.send(SPEED, 0.)
                self.spin(.05)
                pressed = not self.status.flying
            if not pressed:
                raise Stop(f"Safety was not pressed in {self.press:.0f} s, or it does not work")
            since = time.monotonic()
            self.spin(2.)
            ok = self.judge(name, before, since)
            print(f"    after Safety: armed={self.status.armed} mode={self.status.mode}", flush=True)
            print("    HOLD SAFETY AGAIN until its light is steady", flush=True)
            if not self.wait(lambda: self.status.flying, 40.):
                raise Stop("Safety was not released in 40 s")
            self.spin(4.)
            return ok
        since = time.monotonic()
        if name != "silence":
            pids = subprocess.run(["pgrep", "-f", PROCESSES[name]], capture_output=True, text=True).stdout.split()
            if len(pids) != 1:
                raise Stop(f"expected one process of {name}, found {len(pids)}")
            os.kill(int(pids[0]), signal.SIGKILL)
            print(f"    {name} is killed" + (", WATCH THE WHEELS: they must stop within 4 s" if name == "agent" and self.go else ""), flush=True)
        print(f"    failure at {time.time():.3f}", flush=True)
        self.spin(5.5 if self.go else 1.5)
        if name == "agent":
            if not self.restart(name):
                raise Stop("no link to the Pixhawk: PRESS SAFETY and turn the key next to the lidar to I")
            if self.go:
                self.call(self.arm, ArmMotors.Request(arm=False))
            print(f"    agent: after the link came back armed={self.status.armed} mode={self.status.mode}, judge the stop by eye", flush=True)
            return None
        ok = self.judge(name, before, since)
        print(f"    after the stop: armed={self.status.armed} mode={self.status.mode}", flush=True)
        if self.go and self.status.mode != HOLD:
            self.set_mode(HOLD)
        if name == "runtime" and not self.restart(name):
            raise Stop("robocar_runtime did not start again")
        return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--go", action="store_true", help="arm and turn the wheels")
    parser.add_argument("--wait", type=float, default=40., help="how long to wait for a person at Safety, s")
    parser.add_argument("--press", type=float, default=20., help="how long the wheels turn while a person presses Safety, s")
    parser.add_argument("tests", nargs="*", help="default: safety silence runtime agent")
    args = parser.parse_args()
    tests = args.tests or list(EXPECTED)
    if set(tests) - set(EXPECTED):
        parser.error(f"unknown test, choose from {', '.join(EXPECTED)}")
    tests.sort(key=list(EXPECTED).index)  # the Agent is the last one: after it the robot is disarmed
    rclpy.init()
    node = Stops(args.go)
    node.press = args.press
    ours, results = False, {}
    try:
        windows = subprocess.run(["tmux", "list-windows", "-t", "robocar", "-F", "#{window_name}"], capture_output=True, text=True).stdout.split()
        if not {"agent", "runtime"} <= set(windows):
            raise Stop("start everything with start_all.sh first")
        if not node.wait(lambda: True, 5.):
            raise Stop("no /ap/status")
        node.spin(1.5)
        if node.status.armed:
            raise Stop("the robot is armed already, somebody else controls it")
        if node.count_publishers("/ap/status") != 1 or node.count_publishers("/cmd_vel") != (1 if args.go else 0):
            raise Stop("another robot or another source of commands is in the domain")
        if args.go:
            if node.status.mode != HOLD:
                node.set_mode(HOLD)
            ours = True
            if not node.call(node.arm, ArmMotors.Request(arm=True)).result or not node.wait(lambda: node.status.armed, 2.):
                raise Stop("the Pixhawk refused to arm")
            print("ARMED in Hold", flush=True)
            if not node.wait(lambda: node.status.flying, 1.):
                print("WAITING FOR SAFETY: hold the button until its light is steady", flush=True)
                if not node.wait(lambda: node.status.flying, args.wait):
                    raise Stop("Safety was not released in time")
            print("Safety is released, starting in 8 s", flush=True)
            node.spin(8.)
        for name in tests:
            results[name] = node.test(name)
        print("ALL TESTS DONE", flush=True)
    except (Stop, KeyboardInterrupt) as reason:
        print("STOP:", reason, flush=True)
    finally:
        if ours:
            for name, client, request in (("DISARM", node.arm, ArmMotors.Request(arm=False)),
                                          ("Hold", node.mode, ModeSwitch.Request(mode=HOLD))):
                try:
                    node.call(client, request)
                except BaseException as error:
                    print(f"{name} FAILED, press Safety: {error}", flush=True)
            node.spin(1.)
        words = {True: "PASS", False: "FAIL", None: "by eye" if args.go else "rehearsed"}
        print("results:", {name: words[ok] for name, ok in results.items()}, flush=True)
        if node.status is not None:
            print(f"end: armed={node.status.armed} mode={node.status.mode}", flush=True)


main()
