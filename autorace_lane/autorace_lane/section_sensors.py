"""Timestamped camera, lidar and odometry observations for section controllers."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from .roadworks import laser_points, to_local
from .watchdog import LaneSample, lane_stop_reason


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


@dataclass(frozen=True)
class PlanarPose:
    stamp: int
    received: int
    x: float
    y: float
    yaw: float

    def relative_to(self, origin):
        x, y = to_local(np.array([self.x, self.y]), origin.x, origin.y, origin.yaw)
        return x, y, math.remainder(self.yaw - origin.yaw, math.tau)


@dataclass(frozen=True)
class LaserObservation:
    stamp: int
    received: int
    points: np.ndarray | None


class HeadingOdometry:
    """Integrate signed wheel travel along the independently measured IMU heading."""

    def __init__(self):
        self.raw = self.fused = None

    def update(self, raw, heading):
        if self.raw is None:
            x, y = raw.x, raw.y
        else:
            raw_mid = self.raw.yaw + math.remainder(raw.yaw - self.raw.yaw, math.tau) / 2
            heading_mid = self.fused.yaw + math.remainder(heading - self.fused.yaw, math.tau) / 2
            travelled = ((raw.x - self.raw.x) * math.cos(raw_mid)
                         + (raw.y - self.raw.y) * math.sin(raw_mid))
            x = self.fused.x + travelled * math.cos(heading_mid)
            y = self.fused.y + travelled * math.sin(heading_mid)
        self.raw = raw
        self.fused = PlanarPose(raw.stamp, raw.received, x, y, heading)
        return self.fused


class SectionSensors:
    def __init__(self, node, steady, use_imu_heading=False):
        self.steady = steady
        self.use_imu_heading = use_imu_heading
        self.imu = deque(maxlen=64)
        self.odometry = deque(maxlen=32)
        self.clear()
        self.tf = Buffer(node=node)
        self.listener = TransformListener(self.tf, node)
        node.create_subscription(Image, "/camera/image_raw", self.on_image, qos_profile_sensor_data)
        node.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        node.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        if use_imu_heading:
            node.create_subscription(Imu, "/imu", self.on_imu, qos_profile_sensor_data)

    def clear(self):
        self.camera = self.frame = self.scan = None
        self.odometry.clear()
        self.imu.clear()
        self.heading_odometry = HeadingOdometry()

    def on_image(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        if self.frame is None or stamp > self.frame.stamp_ns:
            self.camera = msg
            self.frame = LaneSample(stamp, self.steady.now().nanoseconds,
                                    msg.width > 0 and msg.height > 0 and bool(msg.data))

    def on_imu(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        q = msg.orientation
        if stamp <= 0 or msg.orientation_covariance[0] < 0 or not all(
            math.isfinite(value) for value in (q.x, q.y, q.z, q.w)
        ):
            self.imu.clear()
            return
        if not self.imu or stamp > self.imu[-1][0]:
            self.imu.append((stamp, yaw_of(q)))

    def on_odom(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        if stamp <= 0 or (self.odometry and stamp <= self.odometry[-1].stamp):
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not all(math.isfinite(value) for value in (p.x, p.y, q.x, q.y, q.z, q.w)):
            self.odometry.clear()
            return
        pose = PlanarPose(stamp, self.steady.now().nanoseconds, p.x, p.y, yaw_of(q))
        if self.use_imu_heading:
            if not self.imu:
                return
            imu_stamp, heading = min(self.imu, key=lambda value: abs(value[0] - stamp))
            if abs(imu_stamp - stamp) > 120_000_000:
                return
            pose = self.heading_odometry.update(pose, heading)
        self.odometry.append(pose)

    def nearest_pose(self, stamp):
        if not self.odometry:
            return None
        pose = min(self.odometry, key=lambda value: abs(value.stamp - stamp))
        return pose if abs(pose.stamp - stamp) <= 120_000_000 else None

    def on_scan(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        if stamp <= 0 or (self.scan is not None and stamp <= self.scan.stamp):
            return
        pose = self.nearest_pose(stamp)
        points = None
        if pose is not None:
            try:
                mount = self.tf.lookup_transform("base_link", msg.header.frame_id, Time()).transform
            except TransformException:
                pass
            else:
                base = laser_points(msg, mount.translation.x, mount.translation.y, yaw_of(mount.rotation))
                if base is not None:
                    points = to_local(base, 0.0, 0.0, -pose.yaw) + (pose.x, pose.y)
        self.scan = LaserObservation(stamp, self.steady.now().nanoseconds, points)

    def readiness(self, now, wall):
        reason = lane_stop_reason(self.frame, now, wall, 400_000_000, 700_000_000)
        if reason:
            return reason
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
