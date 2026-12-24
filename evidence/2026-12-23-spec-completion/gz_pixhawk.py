"""Stand-in for the Pixhawk in Gazebo, so that the course's robocar_runtime drives the simulator.

It offers the DDS interface of Rover 4.7.2 used by the runtime: time, pose, speed, status and
the mode service. The mode is reported as AP_DDS_Client.cpp does it: compared every 0.1 s,
published on a change, otherwise twice a second. The controllers live on the simulator's time
and the runtime on the system's, hence the new stamps on commands and scans.
WHEEL_LAG_S in the environment makes the wheels answer later: 0.2 s on the real robot.
"""

from collections import deque
import json
import math
import os
import sys
import time

from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ModeSwitch
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_srvs.srv import SetBool


HOLD, GUIDED = 4, 15
MODE_DELAY_S = .1
# A longer step in one sample: the robot was carried by hand, its wheels have not turned.
CARRIED_M, CARRIED_RAD = .10, .30
LAG_NS = round(float(os.environ.get("WHEEL_LAG_S", 0)) * 1e9)


class Pixhawk(Node):
    def __init__(self):
        super().__init__("gz_pixhawk")
        self.wall = Clock(clock_type=ClockType.SYSTEM_TIME)
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.boot_ns = time.monotonic_ns() - 100 * 10**9
        self.mode, self.reported = HOLD, (None, 0.)
        self.modes = []
        self.late = deque()  # commands that the wheels have not followed yet
        self.safety_off = True
        self.seen, self.moved = None, (0., 0., 0.)  # the last pose; from Gazebo's to the wheels'
        parallel, sensor = ReentrantCallbackGroup(), qos_profile_sensor_data
        self.time_pub = self.create_publisher(Time, "/ap/time", sensor)
        self.pose_pub = self.create_publisher(PoseStamped, "/ap/pose/filtered", sensor)
        self.twist_pub = self.create_publisher(TwistStamped, "/ap/twist/filtered", sensor)
        self.status_pub = self.create_publisher(Status, "/ap/status", sensor)
        self.scan_pub = self.create_publisher(LaserScan, "/ap_scan", sensor)
        self.runtime_pub = self.create_publisher(TwistStamped, "/runtime/cmd_vel", 1)
        self.wheels_pub = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        for kind, topic, callback, qos in (
            (Odometry, "/odom_spoiled", self.on_odometry, sensor),
            (LaserScan, "/scan", self.on_scan, sensor),
            (TwistStamped, "/session/cmd_vel", self.on_session, 1),
            (TwistStamped, "/ap/cmd_vel", self.on_command, sensor),
        ):
            self.create_subscription(kind, topic, callback, qos, callback_group=parallel)
        self.create_service(ModeSwitch, "/ap/mode_switch", self.on_mode_switch,
                            callback_group=MutuallyExclusiveCallbackGroup())
        self.create_service(SetBool, "/pixhawk/safety", self.on_safety, callback_group=parallel)
        for period, callback in ((.05, self.publish_time), (.05, self.hold), (.1, self.report),
                                 (.01, self.follow_late)):
            self.create_timer(period, callback, clock=self.steady, callback_group=parallel)

    def boot_time(self):
        elapsed = time.monotonic_ns() - self.boot_ns
        return Time(sec=elapsed // 10**9, nanosec=elapsed % 10**9)

    def publish_time(self):
        self.time_pub.publish(self.boot_time())

    def on_session(self, msg):
        msg.header.stamp = self.wall.now().to_msg()
        self.runtime_pub.publish(msg)

    def on_scan(self, msg):
        msg.header.stamp, msg.header.frame_id = self.wall.now().to_msg(), "laser_frame"
        self.scan_pub.publish(msg)

    def on_safety(self, request, response):
        """data: true presses the Safety button (no motion), false releases it."""
        self.safety_off = not request.data
        response.success = True
        return response

    def by_wheels(self, x, y, yaw):
        """The pose that the wheels would report: it does not follow a robot that is carried."""
        def apply(pose):
            dx, dy, turn = self.moved
            cosine, sine = math.cos(turn), math.sin(turn)
            return (dx + cosine*pose[0] - sine*pose[1], dy + sine*pose[0] + cosine*pose[1],
                    pose[2] + turn)

        if self.seen is not None and (
                math.dist(self.seen[:2], (x, y)) > CARRIED_M
                or abs(math.remainder(yaw - self.seen[2], math.tau)) > CARRIED_RAD):
            before, turn = apply(self.seen), self.moved[2] + self.seen[2] - yaw
            cosine, sine = math.cos(turn), math.sin(turn)
            self.moved = (before[0] - (cosine*x - sine*y), before[1] - (sine*x + cosine*y), turn)
        self.seen = x, y, yaw
        return apply(self.seen)

    def on_odometry(self, msg):
        stamp, place, q = self.boot_time(), msg.pose.pose.position, msg.pose.pose.orientation
        place.x, place.y, yaw = self.by_wheels(place.x, place.y, 2 * math.atan2(q.z, q.w))
        q.z, q.w = math.sin(yaw / 2), math.cos(yaw / 2)
        speed = msg.twist.twist.linear.x
        pose, twist = PoseStamped(), TwistStamped()
        pose.header.stamp = twist.header.stamp = stamp
        pose.header.frame_id = twist.header.frame_id = "base_link"
        pose.pose = msg.pose.pose
        twist.twist.linear.x, twist.twist.linear.y = speed * math.cos(yaw), speed * math.sin(yaw)
        twist.twist.angular.z = msg.twist.twist.angular.z
        self.pose_pub.publish(pose)
        self.twist_pub.publish(twist)

    def drive(self, linear, angular):
        msg = TwistStamped()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "base_link"
        msg.twist.linear.x, msg.twist.angular.z = linear, angular
        self.wheels_pub.publish(msg)

    def on_command(self, msg):
        if self.mode != GUIDED or not self.safety_off:
            return
        if LAG_NS:
            due = self.get_clock().now().nanoseconds + LAG_NS
            self.late.append((due, msg.twist.linear.x, msg.twist.angular.z))
        else:
            self.drive(msg.twist.linear.x, msg.twist.angular.z)

    def follow_late(self):
        while self.late and self.late[0][0] <= self.get_clock().now().nanoseconds:
            _, linear, angular = self.late.popleft()
            if self.mode == GUIDED and self.safety_off:
                self.drive(linear, angular)

    def hold(self):
        if self.mode != GUIDED or not self.safety_off:
            self.drive(0., 0.)

    def on_mode_switch(self, request, response):
        time.sleep(MODE_DELAY_S)
        self.mode = request.mode
        self.modes.append((time.monotonic(), request.mode))
        response.status, response.curr_mode = True, request.mode
        return response

    def report(self):
        now, (state, at) = time.monotonic(), self.reported
        if (self.mode, self.safety_off) == state and now - at <= .5:
            return
        self.reported = (self.mode, self.safety_off), now
        status = Status()
        status.vehicle_type, status.armed, status.mode, status.flying = (
            1, True, self.mode, self.safety_off)  # flying: armed and Safety released
        status.header.stamp = self.boot_time()
        self.status_pub.publish(status)


def main():
    rclpy.init()
    node = Pixhawk()
    executor = MultiThreadedExecutor(4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
            with open(sys.argv[1], "w", encoding="utf-8") as log:
                json.dump(node.modes, log)


if __name__ == "__main__":
    main()
