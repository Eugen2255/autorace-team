"""Does the robot drive on after a short stop, and does it stand after a gap in /ap/status?

After a gap longer than 1.35 s it has to stand until the controller itself has stopped: nobody
knows whether Safety was pressed meanwhile. One lost message must not stop it.

cmd_session and the course's robocar_runtime are the real ones. This script takes the place
of the Pixhawk, the lidar and the lap controller. It reports the mode as Rover 4.7.2 does
(AP_DDS_Client.cpp): compared every 100 ms, published on a change, otherwise twice a second.

It publishes /ap/* and /scan: never run it in the ROS domain of a switched-on robot.
"""

import argparse
import math
import os
import random
import threading
import time

from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ModeSwitch
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TwistStamped
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


HOLD, GUIDED = 4, 15
TICK_S = .05  # the lap controller publishes at 20 Hz
GIVE_UP_S = 4.


class RobotStandIn(Node):
    def __init__(self, latency_s):
        super().__init__("robot_stand_in")
        self.latency_s = latency_s
        self.boot_ns = time.monotonic_ns() - 100 * 10**9  # the autopilot counts from its boot
        self.mode = HOLD
        self.reported = (None, 0)  # mode and time of the last /ap/status
        self.muted_until_ns = self.moved_ns = 0
        parallel, serial_link = ReentrantCallbackGroup(), MutuallyExclusiveCallbackGroup()
        sensor = qos_profile_sensor_data
        self.time_pub = self.create_publisher(Time, "/ap/time", sensor)
        self.pose_pub = self.create_publisher(PoseStamped, "/ap/pose/filtered", sensor)
        self.twist_pub = self.create_publisher(TwistStamped, "/ap/twist/filtered", sensor)
        self.status_pub = self.create_publisher(Status, "/ap/status", sensor)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", sensor)
        self.request_pub = self.create_publisher(TwistStamped, "/cmd_vel_request", 1)
        self.create_service(
            ModeSwitch, "/ap/mode_switch", self.on_mode_switch, callback_group=serial_link)
        self.create_subscription(
            TwistStamped, "/ap/cmd_vel", self.on_command, sensor, callback_group=parallel)
        for period, publish in ((.02, self.publish_time), (.033, self.publish_pose),
                                (.1, self.publish_scan), (.101, self.publish_status)):
            self.create_timer(period, publish, callback_group=parallel)

    def boot_time(self):
        elapsed = time.monotonic_ns() - self.boot_ns
        return Time(sec=elapsed // 10**9, nanosec=elapsed % 10**9)

    def on_mode_switch(self, request, response):
        time.sleep(self.latency_s / 2)
        self.mode = request.mode
        time.sleep(self.latency_s / 2)
        response.status, response.curr_mode = True, self.mode
        return response

    def on_command(self, msg):
        if self.mode == GUIDED and abs(msg.twist.linear.x) > .005:
            self.moved_ns = time.monotonic_ns()

    def publish_time(self):
        self.time_pub.publish(self.boot_time())

    def publish_pose(self):
        pose, twist = PoseStamped(), TwistStamped()
        pose.header.stamp = twist.header.stamp = self.boot_time()
        pose.header.frame_id = twist.header.frame_id = "base_link"
        pose.pose.orientation.w = 1.
        self.pose_pub.publish(pose)
        self.twist_pub.publish(twist)

    def publish_scan(self):
        scan = LaserScan(angle_max=2 * math.pi, angle_increment=2 * math.pi / 360,
                         range_min=.03, range_max=12., ranges=[2.] * 360)
        scan.header.stamp = self.get_clock().now().to_msg()
        scan.header.frame_id = "laser_frame"
        self.scan_pub.publish(scan)

    def publish_status(self):
        now, (mode, sent_ns) = time.monotonic_ns(), self.reported
        if now < self.muted_until_ns or (self.mode == mode and now - sent_ns <= 500_000_000):
            return
        self.reported = (self.mode, now)
        status = Status(vehicle_type=1, armed=True, mode=self.mode, flying=True)
        status.header.stamp = self.boot_time()
        self.status_pub.publish(status)

    def request(self, speed):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x = speed
        self.request_pub.publish(msg)
        time.sleep(TICK_S)

    def seconds_to_motion(self, limit_s):
        """Keep asking for motion; None if the autopilot gets no command within the limit."""
        begin, self.moved_ns = time.monotonic_ns(), 0
        while time.monotonic_ns() - begin < limit_s * 1e9:
            self.request(.1)
            if self.moved_ns:
                return (self.moved_ns - begin) / 1e9
        return None


def try_stops(robot, ticks, trials):
    waits = []
    for _ in range(trials):
        for _ in range(20 + random.randrange(4)):
            robot.request(.1)
        time.sleep(random.random() * .1)
        for _ in range(ticks):
            robot.request(0.)
        waits.append(robot.seconds_to_motion(GIVE_UP_S))
        if waits[-1] is None:  # an operator's way out: Hold by hand while the controller stops
            robot.mode = HOLD
            for _ in range(16):
                robot.request(0.)
            if robot.seconds_to_motion(8.) is None:
                raise RuntimeError("the robot did not recover")
    moved = sorted(wait for wait in waits if wait is not None)
    print(f"stop of {ticks * TICK_S:.2f} s, mode change takes {robot.latency_s:.2f} s: "
          f"the robot stayed put {waits.count(None)} times out of {trials}"
          + (f", otherwise it drove on after {moved[0]:.1f}-{moved[-1]:.1f} s" if moved else ""),
          flush=True)


def try_status_gap(robot, gap_s):
    for _ in range(40):
        robot.request(.1)
    robot.muted_until_ns = time.monotonic_ns() + int(gap_s * 1e9)
    for _ in range(240):
        robot.request(.1)
    drives = robot.seconds_to_motion(1.) is not None
    for _ in range(16):
        robot.request(0.)
    again = robot.seconds_to_motion(GIVE_UP_S) is not None
    print(f"/ap/status silent for {gap_s:.1f} s: 12 s later the robot "
          f"{'drives' if drives else 'stands'}, after a commanded stop it "
          f"{'drives' if again else 'stands'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=1, help="length of a stop, 50 ms each")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--latency", type=float, default=.05, help="mode change delay, s")
    parser.add_argument("--status-gap", type=float, help="silence /ap/status once instead, s")
    args = parser.parse_args()
    rclpy.init()
    robot = RobotStandIn(args.latency)
    executor = MultiThreadedExecutor(6)
    executor.add_node(robot)
    threading.Thread(target=executor.spin, daemon=True).start()
    if robot.seconds_to_motion(20.) is None:
        raise SystemExit("no motion at all: are robocar_runtime and cmd_session running?")
    if args.status_gap:
        try_status_gap(robot, args.status_gap)
    else:
        try_stops(robot, args.ticks, args.trials)
    os._exit(0)  # the executor thread is still spinning


if __name__ == "__main__":
    main()
