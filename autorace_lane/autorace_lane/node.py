"""ROS 2 image subscriber and stamped lane detection outputs."""

from collections import deque
from dataclasses import fields
import math

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu

from .detector import DetectorConfig, detect, overlay
from .watchdog import usable_orientation


class LaneDetector(Node):
    def __init__(self):
        super().__init__("lane_detector")
        defaults = DetectorConfig()
        read_only = ParameterDescriptor(read_only=True)
        values = {}
        for field in fields(defaults):
            default = getattr(defaults, field.name)
            if isinstance(default, tuple):
                default = list(default)
            values[field.name] = self.declare_parameter(
                field.name, default, descriptor=read_only
            ).value
        self.config = DetectorConfig(**values)
        image_topic = self.declare_parameter(
            "image_topic", "/color/image", descriptor=read_only
        ).value

        self.bridge = CvBridge()
        self.center_pub = self.create_publisher(PointStamped, "~/center", 10)
        self.yellow_pub = self.create_publisher(Image, "~/yellow_mask", qos_profile_sensor_data)
        self.white_pub = self.create_publisher(Image, "~/white_mask", qos_profile_sensor_data)
        self.debug_pub = self.create_publisher(Image, "~/debug_image", qos_profile_sensor_data)
        # Only the newest frame: a queue would make the lane middle older by its length
        # whenever a frame takes longer to process than the next one to arrive.
        self.image_sub = self.create_subscription(
            Image, image_topic, self.on_image,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )

        self.pitch_samples = deque(maxlen=100)
        self.last_pair = None
        imu_topic = self.declare_parameter("imu_topic", "", descriptor=read_only).value
        if self.config.projected_tape_tracking and imu_topic:
            self.imu_sub = self.create_subscription(
                Imu, imu_topic, self.on_imu, qos_profile_sensor_data
            )

    def on_imu(self, msg):
        q = msg.orientation
        # The autopilot's *_ned message stores the quaternion in another order.
        if (msg.orientation_covariance[0] < 0 or msg.header.frame_id.endswith("_ned")
                or not usable_orientation(q)):
            return
        sine = 2 * (q.w * q.y - q.z * q.x)
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if self.pitch_samples and stamp < self.pitch_samples[-1][0]:
            self.pitch_samples.clear()
        self.pitch_samples.append((stamp, math.asin(max(-1.0, min(1.0, sine)))))

    def on_image(self, msg: Image):
        center = PointStamped()
        center.header = msg.header
        center.point.x = math.nan
        center.point.y = math.nan
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            recent_width = None
            if self.last_pair is not None:
                age = (stamp - self.last_pair[0]) / 1e9
                if age < 0:
                    self.last_pair = None
                elif age <= self.config.single_tape_timeout_s:
                    recent_width = self.last_pair[1]
            pitch = 0.0
            if self.pitch_samples:
                imu_stamp, measured_pitch = min(
                    self.pitch_samples, key=lambda item: abs(item[0] - stamp)
                )
                if abs(imu_stamp - stamp) <= 150_000_000:
                    pitch = measured_pitch
            detection = detect(bgr, self.config, pitch, recent_width)
            if detection.half_width_m is not None:
                self.last_pair = (stamp, detection.half_width_m)
        except (CvBridgeError, cv2.error, ValueError, TypeError) as err:
            self.center_pub.publish(center)
            self.get_logger().warning(f"Invalid camera frame: {err}", throttle_duration_sec=2.0)
            return

        if detection.center is not None:
            x, y = detection.center
            center.point.x = x / (msg.width - 1)
            center.point.y = y / (msg.height - 1)
        self.center_pub.publish(center)
        if self.debug_pub.get_subscription_count():
            self.publish_image(self.debug_pub, overlay(bgr, detection, self.config), "bgr8", msg)
        if self.yellow_pub.get_subscription_count():
            self.publish_image(self.yellow_pub, detection.yellow_mask, "mono8", msg)
        if self.white_pub.get_subscription_count():
            self.publish_image(self.white_pub, detection.white_mask, "mono8", msg)

    def publish_image(self, publisher, pixels, encoding, source):
        out = self.bridge.cv2_to_imgmsg(pixels, encoding=encoding)
        out.header = source.header
        publisher.publish(out)


def main():
    rclpy.init()
    node = None
    try:
        node = LaneDetector()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
