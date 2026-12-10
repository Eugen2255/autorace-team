"""ROS 2 adapter for the AutoRace start and brake section."""

from collections import deque
from dataclasses import dataclass, fields
import math

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .start_brake import StartBrake, StartBrakeConfig, braking_entry_distance, signal_color
from .watchdog import LaneSample, is_late_stamp, lane_stop_reason, usable_orientation


FRAME_MAX_AGE_NS = 400_000_000


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


@dataclass(frozen=True)
class OdomSample:
    stamp_ns: int
    received_ns: int
    x: float
    y: float
    yaw: float


class StartBrakeNode(Node):
    def __init__(self):
        super().__init__("start_brake")
        readonly = ParameterDescriptor(read_only=True)
        defaults = StartBrakeConfig()
        self.config = StartBrakeConfig(**{
            field.name: self.declare_parameter(
                field.name, getattr(defaults, field.name), descriptor=readonly
            ).value
            for field in fields(defaults)
        })
        image_topic = self.declare_parameter(
            "image_topic", "/camera/image_raw", descriptor=readonly
        ).value
        self.mission = StartBrake(self.config)
        self.bridge = CvBridge()
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.frame = None
        self.odometry = deque(maxlen=64)
        self.lane_command = None
        self.origin = None
        self.last_tick_ns = 0
        self.last_state = self.last_signal = None

        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, "~/state", status_qos)
        self.signal_pub = self.create_publisher(String, "~/signal", status_qos)
        self.command_pub = self.create_publisher(Twist, "/cmd_vel_raw", 1)
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Twist, "/cmd_vel_lane", self.on_lane_command, 1)
        self.create_timer(.05, self.tick, clock=self.steady)

    def on_odom(self, msg):
        position, rotation = msg.pose.pose.position, msg.pose.pose.orientation
        if not (math.isfinite(position.x) and math.isfinite(position.y)
                and usable_orientation(rotation)):
            self.odometry.clear()
            return
        stamp = stamp_ns(msg.header.stamp)
        latest = self.odometry[-1].stamp_ns if self.odometry else None
        if is_late_stamp(stamp, latest, self.get_clock().now().nanoseconds):
            return
        yaw = math.atan2(
            2 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1 - 2 * (rotation.y ** 2 + rotation.z ** 2),
        )
        self.odometry.append(OdomSample(
            stamp, self.steady.now().nanoseconds, position.x, position.y, yaw
        ))

    def travel(self, odom):
        return ((odom.x - self.origin.x) * math.cos(self.origin.yaw)
                + (odom.y - self.origin.y) * math.sin(self.origin.yaw))

    def on_image(self, msg):
        if self.mission.state not in ("waiting_green", "accelerating", "braking"):
            return
        stamp = stamp_ns(msg.header.stamp)
        latest = None if self.frame is None else self.frame.stamp_ns
        if is_late_stamp(stamp, latest, self.get_clock().now().nanoseconds):
            return
        received = self.steady.now().nanoseconds
        try:
            # A frame stamped ahead of the clock must not enter the green run either:
            # its stamp would make every later green frame look older.
            if stamp <= 0 or abs(self.get_clock().now().nanoseconds - stamp) > FRAME_MAX_AGE_NS:
                raise ValueError("Camera stamp is outside the 0.4 s window")
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            if min(image.shape[:2]) < 20:
                raise ValueError("Image is too small")
            color = signal_color(image) if self.mission.state == "waiting_green" else None
            distance = (
                braking_entry_distance(image, self.config)
                if self.mission.state == "accelerating" else None
            )
        except (CvBridgeError, cv2.error, ValueError, TypeError):
            self.frame = LaneSample(stamp, received, False)
            self.mission.observe_signal("unknown", stamp)
            self.mission.observe_zone(0.0, None)
            return

        self.frame = LaneSample(stamp, received, True)
        if color is not None:
            self.mission.observe_signal(color, stamp)
            if color != self.last_signal:
                self.signal_pub.publish(String(data=color))
                self.last_signal = color

        if self.origin is not None and self.odometry and self.mission.state == "accelerating":
            odom = min(self.odometry, key=lambda sample: abs(sample.stamp_ns - stamp))
            if abs(odom.stamp_ns - stamp) > 150_000_000:
                distance = None
            elif distance is not None:
                distance *= math.cos(odom.yaw - self.origin.yaw)
            self.mission.observe_zone(self.travel(odom), distance)

    def on_lane_command(self, msg):
        if math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z):
            self.lane_command = (self.steady.now().nanoseconds, msg.linear.x, msg.angular.z)
        else:
            self.lane_command = None

    def tick(self):
        now = self.get_clock().now().nanoseconds
        wall = self.steady.now().nanoseconds
        if now < self.last_tick_ns:
            self.frame = self.lane_command = None
            self.odometry.clear()
            self.mission.invalidate()
        dt_s = min(.1, max(0.0, (now - self.last_tick_ns) / 1e9))
        self.last_tick_ns = now
        frame_ok = lane_stop_reason(self.frame, now, wall, FRAME_MAX_AGE_NS, 700_000_000) is None
        odom = self.odometry[-1] if self.odometry else None
        odom_ok = (
            odom is not None and 0 <= now - odom.stamp_ns <= 300_000_000
            and wall - odom.received_ns <= 500_000_000
        )
        lane_ok = (
            self.lane_command is not None and self.lane_command[1] > 0
            and wall - self.lane_command[0] <= 250_000_000
        )
        ready = frame_ok and odom_ok and lane_ok
        if ready and self.mission.start_if_green():
            self.origin = odom
        travel_m = self.travel(odom) if odom is not None and self.origin is not None else 0.0
        speed = self.mission.command_speed(travel_m, dt_s, ready)
        cmd = Twist()
        if speed > 0:
            cmd.linear.x = speed
            cmd.angular.z = self.lane_command[2]
        self.command_pub.publish(cmd)

        if self.mission.state != self.last_state:
            self.last_state = self.mission.state
            self.state_pub.publish(String(data=self.last_state))
            self.get_logger().info(self.last_state)


def main():
    rclpy.init()
    node = None
    try:
        node = StartBrakeNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
