"""ROS 2 runner for the calibrated AutoRace roadworks section."""

from collections import deque
from dataclasses import dataclass, fields
import math

import numpy as np
from nav_msgs.msg import Odometry
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from geometry_msgs.msg import TwistStamped

from .guard import velocity_message
from .roadworks import (
    RoadworksConfig, first_block_side, laser_points, obstacle_in_sweep, steering, to_local,
)
from .watchdog import LaneSample, is_newer_stamp, lane_stop_reason, usable_orientation


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def yaw_of(q):
    return math.atan2(
        2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y*q.y + q.z*q.z)
    )


@dataclass(frozen=True)
class PlanarPose:
    stamp: int
    received: int
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class LaserObservation:
    stamp: int
    received: int
    points: np.ndarray | None


class RoadworksController(Node):
    def __init__(self):
        super().__init__("roadworks")
        readonly = ParameterDescriptor(read_only=True)
        defaults = RoadworksConfig()
        self.config = RoadworksConfig(**{
            field.name: self.declare_parameter(
                field.name, getattr(defaults, field.name), descriptor=readonly
            ).value
            for field in fields(defaults)
        })
        self.declare_parameter("enabled", False)
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.frame = self.scan = self.origin = None
        self.odometry = deque(maxlen=32)
        self.votes = deque(maxlen=3)
        self.obstacle_side = self.last_scan_voted = self.last_status = None
        self.last_now = 0
        self.finished = self.clock_reset = False

        self.tf = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, "~/status", status_qos)
        self.side_pub = self.create_publisher(String, "~/first_block_side", status_qos)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_timer(.05, self.tick, clock=self.steady)

    def on_image(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        latest = None if self.frame is None else self.frame.stamp_ns
        if is_newer_stamp(stamp, latest, self.get_clock().now().nanoseconds):
            self.frame = LaneSample(
                stamp, self.steady.now().nanoseconds,
                msg.width > 0 and msg.height > 0 and bool(msg.data),
            )

    def on_odom(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        latest = self.odometry[-1].stamp if self.odometry else None
        if stamp <= 0 or not is_newer_stamp(stamp, latest, self.get_clock().now().nanoseconds):
            return
        position, rotation = msg.pose.pose.position, msg.pose.pose.orientation
        if not (math.isfinite(position.x) and math.isfinite(position.y)
                and usable_orientation(rotation)):
            self.odometry.clear()
            return
        self.odometry.append(PlanarPose(
            stamp, self.steady.now().nanoseconds, position.x, position.y, yaw_of(rotation)
        ))

    def on_scan(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        latest = None if self.scan is None else self.scan.stamp
        if stamp <= 0 or not is_newer_stamp(stamp, latest, self.get_clock().now().nanoseconds):
            return
        wall = self.steady.now().nanoseconds
        points = None
        if self.odometry:
            pose = min(self.odometry, key=lambda pose: abs(pose.stamp - stamp))
            if abs(pose.stamp - stamp) <= 120_000_000:
                try:
                    mount = self.tf.lookup_transform(
                        "base_link", msg.header.frame_id, Time()
                    ).transform
                except TransformException:
                    pass
                else:
                    base = laser_points(msg, mount.translation.x, mount.translation.y,
                                        yaw_of(mount.rotation))
                    if base is not None:
                        points = to_local(base, 0.0, 0.0, -pose.yaw) + (pose.x, pose.y)
        self.scan = LaserObservation(stamp, wall, points)

    def ready_reason(self, now, wall):
        if self.clock_reset:
            return "time_reset"
        if self.finished:
            return "finished"
        if not self.get_parameter("enabled").value:
            return "disabled"
        frame_reason = lane_stop_reason(self.frame, now, wall, 400_000_000, 700_000_000)
        if frame_reason:
            return frame_reason
        if self.scan is None or self.scan.points is None:
            return "scan_unavailable"
        if not (0 <= now - self.scan.stamp <= 400_000_000
                and wall - self.scan.received <= 550_000_000):
            return "stale_scan"
        if not self.odometry:
            return "odometry_unavailable"
        pose = self.odometry[-1]
        if not (0 <= now - pose.stamp <= 300_000_000 and wall - pose.received <= 500_000_000):
            return "stale_odometry"
        return None

    def confirm_side(self):
        if self.scan.stamp == self.last_scan_voted:
            return
        self.last_scan_voted = self.scan.stamp
        origin = self.origin
        points = to_local(self.scan.points, origin.x, origin.y, origin.yaw)
        side = first_block_side(points, self.config)
        if side is None:
            self.votes.clear()
            return
        self.votes.append(side)
        if len(self.votes) == self.votes.maxlen and len(set(self.votes)) == 1:
            self.obstacle_side = side
            self.side_pub.publish(String(data="left" if side == 1 else "right"))

    def command(self):
        pose = self.odometry[-1]
        if self.origin is None:
            self.origin = pose
        if self.obstacle_side is None:
            self.confirm_side()
            if self.obstacle_side is None:
                return 0.0, 0.0, "waiting_first_block"

        origin = self.origin
        progress, lateral = to_local(np.array([pose.x, pose.y]), origin.x, origin.y, origin.yaw)
        yaw = math.remainder(pose.yaw - origin.yaw, math.tau)
        if progress >= self.config.finish_m:
            self.finished = True
            return 0.0, 0.0, "finished"
        if progress < -.04 or abs(lateral) > .24 or abs(yaw) > 1.0:
            return 0.0, 0.0, "outside_section_envelope"

        linear = self.config.speed_mps
        angular = steering(progress, lateral, yaw, self.obstacle_side, self.config)
        points = to_local(self.scan.points, pose.x, pose.y, pose.yaw)
        if obstacle_in_sweep(points, linear, angular):
            return 0.0, 0.0, "obstacle_in_sweep"
        return linear, angular, "following"

    def tick(self):
        now = self.get_clock().now()
        wall = self.steady.now().nanoseconds
        if now.nanoseconds < self.last_now:
            self.scan = self.frame = None
            self.odometry.clear()
            self.votes.clear()
            self.clock_reset = self.origin is not None
        self.last_now = now.nanoseconds

        reason = self.ready_reason(now.nanoseconds, wall)
        if reason is None:
            linear, angular, reason = self.command()
        else:
            linear = angular = 0.0
            self.votes.clear()
        self.pub.publish(velocity_message(linear, angular, now.to_msg()))
        if reason != self.last_status:
            self.status_pub.publish(String(data=reason))
            self.get_logger().info(reason)
            self.last_status = reason


def main():
    rclpy.init()
    node = None
    try:
        node = RoadworksController()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
