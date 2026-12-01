"""Calibrated camera controller for the first turn in course.sdf."""

from dataclasses import dataclass, fields
import math

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, Twist
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image

from .detector import DetectorConfig, detect


@dataclass(frozen=True)
class TurnConfig:
    camera_height_m: float = 0.134
    camera_forward_m: float = 0.05
    camera_pitch_rad: float = 0.2085
    camera_horizontal_fov_rad: float = 1.51843645
    aim_forward_m: float = 0.16
    outer_offset_m: float = 0.116
    extra_turn_offset_m: float = 0.012
    max_pair_gap_s: float = 7.0
    kp: float = 0.8
    speed_mps: float = 0.060
    max_angular_rps: float = 0.65

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} must be positive and finite")
        if self.camera_pitch_rad >= math.pi / 2 or self.camera_horizontal_fov_rad >= math.pi:
            raise ValueError("Camera pitch and horizontal FOV must be below 90 and 180 degrees")


@dataclass(frozen=True)
class SteeringEstimate:
    angular_rps: float
    observed_x_px: float
    observed_y_px: int


def project_to_ground(rows, columns, height, width, config):
    # Camera/image coordinates use x to the right, while ROS base y points
    # left. The camera is pitched down about base y.
    focal = width / (2.0 * math.tan(config.camera_horizontal_fov_rad / 2.0))
    down = (rows - height / 2.0) / focal
    sine = math.sin(config.camera_pitch_rad)
    cosine = math.cos(config.camera_pitch_rad)
    depth = config.camera_height_m / (sine + down * cosine)
    forward = config.camera_forward_m + depth * (cosine - down * sine)
    lateral = -depth * (columns + 0.5 - width / 2.0) / focal
    return forward, lateral


def estimate_steering(detection, height, width, config):
    """Fit the visible outer edge and aim inside it in ground coordinates."""
    right = detection.right_observed
    visible = (right >= 4) & (right <= width - 5)
    rows, columns = detection.rows[visible][-16:], right[visible][-16:]
    if len(rows) < 6:
        return None

    forward, lateral = project_to_ground(rows, columns, height, width, config)
    if np.ptp(forward) < 0.035:
        return None
    slope, intercept = np.polyfit(forward, lateral, 1)
    if np.std(slope * forward + intercept - lateral) >= 0.037:
        return None
    wall_y = slope * config.aim_forward_m + intercept
    if not -0.26 < wall_y < -0.035:
        return None

    # Leave more space near the outer tape as the visible edge bends.
    offset = config.outer_offset_m + config.extra_turn_offset_m * min(abs(slope) / 0.6, 1.0)
    target_y = wall_y + offset * math.hypot(1.0, slope)
    correction = config.kp * math.atan2(target_y, config.aim_forward_m)
    angular = max(-config.max_angular_rps, min(config.max_angular_rps, correction))
    return SteeringEstimate(angular, float(columns[-1]), int(rows[-1]))


def recent_pair(stamp, last_pair, max_age):
    return last_pair is not None and 0 <= stamp - last_pair <= max_age


class TurnController(Node):
    def __init__(self):
        super().__init__("lane_controller")
        defaults = TurnConfig()
        read_only = ParameterDescriptor(read_only=True)
        self.control = TurnConfig(**{
            field.name: self.declare_parameter(
                field.name, getattr(defaults, field.name), descriptor=read_only
            ).value
            for field in fields(defaults)
        })
        self.declare_parameter("enabled", False)
        self.detector_config = DetectorConfig(roi_top=0.50)
        self.bridge = CvBridge()
        self.last_pair_stamp = None
        self.estimate = None
        self.velocity_pub = self.create_publisher(Twist, "/cmd_vel_raw", 1)
        self.observation_pub = self.create_publisher(PointStamped, "~/outer_observation", 1)
        self.create_subscription(Image, "/color/image", self.on_image, qos_profile_sensor_data)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.05, self.publish_command, clock=self.steady_clock)

    def on_image(self, msg):
        observation = PointStamped()
        observation.header = msg.header
        observation.point.x = observation.point.y = math.nan
        self.estimate = None
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            detection = detect(bgr, self.detector_config)
        except (CvBridgeError, cv2.error, ValueError, TypeError) as err:
            self.get_logger().warning(f"Invalid camera frame: {err}", throttle_duration_sec=2.0)
        else:
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if self.last_pair_stamp is not None and stamp < self.last_pair_stamp:
                self.last_pair_stamp = None
            if stamp > 0 and detection.center is not None:
                self.last_pair_stamp = stamp
            if recent_pair(stamp, self.last_pair_stamp, round(self.control.max_pair_gap_s * 1e9)):
                self.estimate = estimate_steering(detection, msg.height, msg.width, self.control)
            if self.estimate is not None:
                observation.point.x = self.estimate.observed_x_px / (msg.width - 1)
                observation.point.y = self.estimate.observed_y_px / (msg.height - 1)
        self.observation_pub.publish(observation)

    def publish_command(self):
        velocity = Twist()
        if self.get_parameter("enabled").value and self.estimate is not None:
            velocity.linear.x = self.control.speed_mps
            velocity.angular.z = self.estimate.angular_rps
        self.velocity_pub.publish(velocity)


def main():
    rclpy.init()
    node = None
    try:
        node = TurnController()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
