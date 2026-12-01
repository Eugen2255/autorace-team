"""Relay legacy AutoRace velocity commands while the camera sees the lane."""

import math

from geometry_msgs.msg import PointStamped, Twist
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import String

from .watchdog import LaneSample, lane_stop_reason


class LaneGuard(Node):
    def __init__(self):
        super().__init__("lane_guard")
        self.max_frame_age_ns = self.timeout_ns("max_frame_age_s", 0.4)
        self.max_frame_silence_ns = self.timeout_ns("max_frame_silence_s", 1.0)
        self.max_command_age_ns = self.timeout_ns("max_command_age_s", 0.3)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.last_ros_now = 0
        self.sample = None
        self.command = None
        self.status = None

        self.velocity_pub = self.create_publisher(Twist, "/cmd_vel", 1)
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, "~/status", status_qos)
        self.create_subscription(PointStamped, "/lane_detector/center", self.on_center, 1)
        self.create_subscription(Twist, "/cmd_vel_raw", self.on_command, 1)
        self.create_timer(0.05, self.publish_command, clock=self.steady_clock)

    def timeout_ns(self, name, default):
        value = self.declare_parameter(
            name, default, descriptor=ParameterDescriptor(read_only=True)
        ).value
        if not math.isfinite(value) or value < 1e-9:
            raise ValueError(f"{name} must be a positive, finite duration")
        return round(value * 1e9)

    def times(self):
        ros_now = self.get_clock().now().nanoseconds
        if ros_now < self.last_ros_now:
            self.sample = self.command = None
        self.last_ros_now = ros_now
        return ros_now, self.steady_clock.now().nanoseconds

    def frame_reason(self, ros_now, steady_now):
        return lane_stop_reason(
            self.sample, ros_now, steady_now, self.max_frame_age_ns, self.max_frame_silence_ns
        )

    def on_center(self, msg):
        ros_now, steady_now = self.times()
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        valid = 0 <= msg.point.x <= 1 and 0 <= msg.point.y <= 1
        if not valid or self.frame_reason(ros_now, steady_now):
            self.command = None
        # Receiving the same frame again does not extend its lifetime.
        if self.sample is not None and stamp == self.sample.stamp_ns:
            steady_now = self.sample.received_ns
        self.sample = LaneSample(stamp, steady_now, valid)

    def on_command(self, msg):
        ros_now, steady_now = self.times()
        if self.frame_reason(ros_now, steady_now) or not (
            math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z)
        ):
            self.command = None
            return
        self.command = (steady_now, msg.linear.x, msg.angular.z)

    def publish_command(self):
        ros_now, steady_now = self.times()
        reason = self.frame_reason(ros_now, steady_now)
        if reason is None and (
            self.command is None or steady_now - self.command[0] > self.max_command_age_ns
        ):
            reason = "waiting_for_command"

        output = Twist()
        if reason is None:
            _, output.linear.x, output.angular.z = self.command
        else:
            self.command = None
        self.velocity_pub.publish(output)
        status = reason or "forwarding"
        if status != self.status:
            self.status_pub.publish(String(data=status))
            detail = status
            if reason == "stale_frame":
                age_s = (ros_now - self.sample.stamp_ns) * 1e-9
                detail = f"{status}, image age {age_s:.3f} s"
            self.get_logger().info(detail)
            self.status = status


def main():
    rclpy.init()
    node = None
    try:
        node = LaneGuard()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
