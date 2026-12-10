"""Passively check the camera, lidar, odometry and IMU streams on a Robocar ROS domain."""

import argparse
import json
import math
import os
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan

from .section_sensors import stamp_ns


def vector_valid(*values):
    return all(math.isfinite(value) for value in values)


def orientation_valid(orientation):
    values = (orientation.x, orientation.y, orientation.z, orientation.w)
    return vector_valid(*values) and .8 <= sum(value*value for value in values) <= 1.2


def camera(msg):
    details = {"size": [msg.width, msg.height], "encoding": msg.encoding}
    return bool(msg.width and msg.height and msg.data and msg.encoding), details


def scan(msg):
    details = {"rays": len(msg.ranges), "range_bounds_m": [msg.range_min, msg.range_max]}
    valid = (len(msg.ranges) > 3 and vector_valid(msg.angle_min, msg.angle_increment)
             and msg.angle_increment != 0 and 0 <= msg.range_min < msg.range_max)
    return valid, details


def odometry(msg):
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    details = {"child_frame": msg.child_frame_id}
    return vector_valid(p.x, p.y, p.z) and orientation_valid(q), details


def imu(msg):
    measured_heading = msg.orientation_covariance[0] >= 0 and orientation_valid(msg.orientation)
    return measured_heading, {"orientation_available": measured_heading}


class SensorCheck:
    def __init__(self):
        self.count = self.bad = self.reordered = 0
        self.first = self.last = None
        self.details = {}

    def receive(self, msg, inspect):
        stamp = stamp_ns(msg.header.stamp)
        if stamp == self.last:
            return
        valid, detail = inspect(msg)
        self.details = {"frame": msg.header.frame_id, **detail}
        if self.last is not None and stamp < self.last:
            self.reordered += 1
        if stamp <= 0 or not valid or not msg.header.frame_id:
            self.bad += 1
        if self.first is None:
            self.first = stamp
        self.last = stamp
        self.count += 1

    def summary(self):
        dt = 0. if self.first is None else (self.last - self.first) / 1e9
        rate = (self.count-1) / dt if dt > 0 else 0.
        return {"pass": self.count >= 3 and dt > 0 and not self.bad and not self.reordered,
                "messages": self.count, "rate_hz": round(rate, 2), "invalid": self.bad,
                "out_of_order": self.reordered, **self.details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--domain", type=int, help="Expected numeric ROS_DOMAIN_ID")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--imu-topic", default="/imu",
                        help="The real robocar publishes /ap/imu/experimental/data")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    domain = os.environ.get("ROS_DOMAIN_ID", "0")
    if args.domain is not None and domain != str(args.domain):
        parser.error(f"ROS_DOMAIN_ID={domain}, expected {args.domain}")

    rclpy.init(args=[])
    node = rclpy.create_node("robocar_sensor_check")
    checks = {}
    try:
        for topic, message, inspect in (
            (args.image_topic, Image, camera), ("/scan", LaserScan, scan),
            ("/odom", Odometry, odometry), (args.imu_topic, Imu, imu),
        ):
            check = SensorCheck()
            checks[topic] = check
            node.create_subscription(message, topic,
                                     lambda msg, sample=check, fn=inspect: sample.receive(msg, fn),
                                     qos_profile_sensor_data)
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
        endpoints = node.get_publishers_info_by_topic("/cmd_vel")
        observed = {topic: check.summary() for topic, check in checks.items()}
        report = {
            "domain": domain,
            "sensors": observed,
            "command_publishers": sorted(
                f"{entry.node_namespace.rstrip('/')}/{entry.node_name}" for entry in endpoints
            ),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if all(info["pass"] for info in observed.values()) else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
