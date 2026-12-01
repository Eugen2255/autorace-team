"""ROS 2 image subscriber and stamped lane detection outputs."""

from dataclasses import fields
import math

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .detector import DetectorConfig, detect, overlay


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
        self.image_sub = self.create_subscription(
            Image, image_topic, self.on_image, qos_profile_sensor_data
        )

    def on_image(self, msg: Image):
        center = PointStamped()
        center.header = msg.header
        center.point.x = math.nan
        center.point.y = math.nan
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            detection = detect(bgr, self.config)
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
