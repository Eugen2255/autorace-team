"""Write a readable text log of a run next to its MCAP recording.

The node only listens: it publishes nothing the robot drives by, and the run goes on if it
fails. Every line reaches the disk at once, so the log survives a sudden power cut.

    ros2 run autorace_lane run_log --ros-args -p run:=~/autorace_bags/run-1   # writes run-1.log

The log answers why the robot stood still: the stop reasons of the controller, the warnings of
every node including robocar_runtime, the autopilot's mode, and the case that no node reports by
itself, when the controller asks for motion and the robot does not move.
"""

from collections import Counter
from datetime import datetime
import math
import os
from pathlib import Path
import re
import signal
import subprocess

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log, ParameterDescriptor
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String


IDLE = {"disabled", "waiting_for_command"}
MOVING = {"forwarding", "parking", "backing_up"}
MODES = {4: "Hold", 15: "Guided"}
INFO, WARNING = 20, 30
LEVELS = {30: "WARN", 40: "ERROR", 50: "FATAL"}
TALKATIVE = {"cmd_session", "robocar_runtime"}  # their INFO lines tell about the control session
REPEAT_S = 5.  # the same message is written at most this often
STUCK_S = 2.  # Guided and enable_control take up to about 1 s after a normal stop
STEP_M, STEP_RAD = .01, .03  # smaller changes of /odom do not count as motion
SILENT_S = 1.
SAME_TICK_S = .2  # the controller publishes its stage and its status together


class RunLog:
    """What to write, without ROS. Times are seconds of a clock that never jumps."""

    def __init__(self, write):
        self.write = write
        self.state = "idle"  # idle, running or done (finished, but not disabled yet)
        self.attempt = 0
        self.stage = self.status = self.correction = self.mode = None
        self.repeats = {}
        self.place = None
        self.asking_since = self.command_at = self.progress_at = self.ticked = None
        self.silent = False
        self.reset(0.)

    def reset(self, now):
        self.began = self.status_since = now
        self.stops, self.stop_s = Counter(), Counter()
        self.metres = self.stuck_s = self.stuck_total_s = 0.
        self.stuck = False
        self.stuck_times = 0
        self.correction = None

    def line(self, text, now):
        self.write(f"{now - self.began:+8.2f}  {text}" if self.state != "idle" else f"{'':8}  {text}")

    def on_status(self, value, now):
        if value == self.status:
            return
        self.count_stop(now)
        before, self.status, self.status_since = self.status, value, now
        if value in IDLE:
            if self.state == "running":
                self.end(value, now)
            self.state = "idle"
        elif self.state == "idle":
            self.begin(now)
        after = "" if before is None or before in IDLE else f" (after {before})"
        self.line(f"status      {value}{after}", now)
        if value == "finished" and self.state == "running":
            self.end(value, now)
            self.state = "done"

    def begin(self, now):
        self.reset(now)
        self.state = "running"
        self.attempt += 1
        self.line(f"=== Attempt {self.attempt} begins, stage {self.stage}", now)

    def count_stop(self, now):
        if self.state == "running" and self.status not in MOVING:
            self.stops[self.status] += 1
            self.stop_s[self.status] += now - self.status_since

    def on_stage(self, value, now):
        if value == self.stage:
            return
        self.stage = value
        if self.state == "done" and value.startswith("start/"):
            # enabled:=true after the finish begins a new lap without "disabled" in between. The
            # status of the new lap comes after the stage or just before it.
            self.state = "idle"
            if (self.status not in IDLE | {"finished"}
                    and now - self.status_since < SAME_TICK_S):
                self.begin(now)
        place = "" if self.correction is None else f"  | correction {self.correction}"
        self.line(f"stage       {value}  | {self.metres:.2f} m driven{place}", now)

    def on_fact(self, name, value, now):
        if name == "correction":
            self.correction = value  # changes with every scan: goes to the stage lines
        else:
            self.line(f"{name:<11} {value}", now)

    def on_mode(self, mode, armed, now):
        if (mode, armed) == self.mode:
            return
        self.mode = mode, armed
        self.line(f"autopilot   mode {mode} ({MODES.get(mode, 'other')}), "
                  f"{'armed' if armed else 'DISARMED'}", now)

    def on_message(self, level, node, text, now):
        if level < WARNING and not (level >= INFO and node in TALKATIVE):
            return
        # Messages that differ only in their numbers are the same message.
        key = node, re.sub(r"\d+(\.\d+)?", "#", text)
        written, skipped, total = self.repeats.get(key, (-math.inf, 0, 0))
        if now - written < REPEAT_S:
            self.repeats[key] = written, skipped + 1, total + 1
            return
        self.repeats[key] = now, 0, total + 1
        more = f"  (and {skipped} more like this)" if skipped else ""
        self.line(f"{LEVELS.get(level, 'INFO'):<11} {node}: {text}{more}", now)

    def on_command(self, linear, angular, now):
        if self.silent:
            self.line("commands    are back", now)
        self.command_at, self.silent = now, False
        if not (linear or angular):
            self.asking_since = None
        elif self.asking_since is None:
            self.asking_since = now

    def on_place(self, x, y, yaw, now):
        if self.place is not None:
            step = math.hypot(x - self.place[0], y - self.place[1])
            if step < STEP_M and abs(math.remainder(yaw - self.place[2], math.tau)) < STEP_RAD:
                return
            if step < .5:  # a longer step is a restarted /odom, not travel
                self.metres += step
            if self.stuck:
                self.line(f"MOVES AGAIN after standing for {self.stuck_s:.1f} s", now)
                self.stuck = False
        self.place, self.progress_at = (x, y, yaw), now

    def on_tick(self, now):
        passed = 0. if self.ticked is None else now - self.ticked
        self.ticked = now
        if self.command_at is not None and not self.silent and now - self.command_at > SILENT_S:
            self.silent, self.asking_since = True, None
            self.line(f"commands    none from the controller for {SILENT_S:.0f} s", now)
        if self.asking_since is None or self.progress_at is None or self.state != "running":
            return
        if self.stuck:
            self.stuck_s += passed
            self.stuck_total_s += passed
        elif now - max(self.asking_since, self.progress_at) > STUCK_S:
            self.stuck, self.stuck_s = True, STUCK_S
            self.stuck_total_s += STUCK_S
            self.stuck_times += 1
            mode = "unknown" if self.mode is None else self.mode[0]
            self.line(f"STANDS although the controller asks for motion: {STUCK_S:.0f} s without "
                      f"progress, stage {self.stage}, autopilot mode {mode}", now)

    def end(self, why, now):
        self.line(f"=== Attempt {self.attempt} ended: {why}, stage {self.stage}, "
                  f"{now - self.began:.1f} s, {self.metres:.2f} m driven", now)
        for reason, seconds in self.stop_s.most_common():
            self.line(f"    {reason}: {self.stops[reason]} x, {seconds:.1f} s in all", now)
        if self.stuck_times:
            self.line(f"    STOOD although asked to drive: {self.stuck_times} x, "
                      f"{self.stuck_total_s:.1f} s in all", now)
        if self.correction is not None:
            self.line(f"    last correction: {self.correction}", now)

    def close(self, now):
        if self.state == "running":
            self.count_stop(now)
            self.end("the log was closed", now)
        for (node, text), (_, _, total) in self.repeats.items():
            if total > 1:
                self.line(f"    {total} x {node}: {text}", now)


def code_version():
    """Commit of the code that runs, or "unknown" when the package was copied at build time."""
    here = Path(__file__).resolve().parent
    if not (here.parent / "package.xml").is_file():
        return "unknown"
    try:
        return subprocess.run(
            ["git", "-C", str(here), "describe", "--always", "--dirty", "--exclude=*"],
            capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def log_path(run):
    run = Path(run).expanduser()  # drops a trailing slash too
    return run.parent / (run.name + ".log")


class RunLogNode(Node):
    def __init__(self):
        super().__init__("run_log")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        # The recording's directory: rosbag2 creates it itself and refuses an existing one,
        # so the log lies beside it.
        run = self.declare_parameter("run", f"~/autorace_bags/run-{stamp}",
                                     descriptor=ParameterDescriptor(read_only=True)).value
        path = log_path(run)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.write(f"AutoRace run log, {datetime.now():%Y-%m-%d}, code {code_version()}, "
                   f"ROS {os.environ.get('ROS_DISTRO')}, domain {os.environ.get('ROS_DOMAIN_ID', 0)}")
        self.log = RunLog(self.write)
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for topic, handler in (("/autorace_lap/status", self.log.on_status),
                               ("/lane_guard/status", self.log.on_status),
                               ("/autorace_lap/stage", self.log.on_stage)):
            self.create_subscription(
                String, topic, lambda msg, handler=handler: handler(msg.data, self.now()), latched)
        for name in ("signal", "first_block", "free_cell", "barrier", "correction"):
            self.create_subscription(
                String, "/autorace_lap/" + name,
                lambda msg, name=name: self.log.on_fact(name, msg.data, self.now()), latched)
        self.create_subscription(
            Log, "/rosout", self.on_message,
            QoSProfile(depth=1000, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # The controller's commands; robocar_real.launch.py remaps them to /cmd_vel_request.
        self.create_subscription(TwistStamped, "/cmd_vel", self.on_command, 10)
        self.create_subscription(Odometry, "/odom", self.on_odometry, qos_profile_sensor_data)
        try:
            from ardupilot_msgs.msg import Status
        except ImportError:
            self.write("ardupilot_msgs is missing: the autopilot's mode is not logged")
        else:
            self.create_subscription(
                Status, "/ap/status",
                lambda msg: self.log.on_mode(msg.mode, bool(msg.armed), self.now()),
                qos_profile_sensor_data)
        self.create_timer(.1, lambda: self.log.on_tick(self.now()), clock=self.steady)
        self.get_logger().info(f"Writing the run log to {path}")

    def now(self):
        return self.steady.now().nanoseconds / 1e9

    def write(self, text):
        if self.file is None:
            return
        try:
            self.file.write(f"{datetime.now():%H:%M:%S.%f}"[:-3] + f"  {text}\n")
            self.file.flush()
            os.fsync(self.file.fileno())
        except OSError as error:
            self.file = None
            self.get_logger().error(f"The run log stops here: {error}")

    def on_message(self, msg):
        if msg.name != self.get_name():
            self.log.on_message(msg.level, msg.name, msg.msg, self.now())

    def on_command(self, msg):
        self.log.on_command(msg.twist.linear.x, msg.twist.angular.z, self.now())

    def on_odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.log.on_place(p.x, p.y, yaw, self.now())

    def close(self):
        self.log.close(self.now())


def main():
    rclpy.init()
    node = None
    try:
        node = RunLogNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl-C comes twice, from the terminal and from ros2 launch: finish the summary first.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
