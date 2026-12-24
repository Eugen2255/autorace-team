"""Passively check the camera, lidar, odometry and IMU streams on a Robocar ROS domain."""

import argparse
import json
import math
import os
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from .roadworks import laser_points
from .scan_guard import MAX_BLIND_ARC_RAD, blind_ahead_and_behind, widest_blind_arc
from .section_sensors import (
    CAMERA_MAX_AGE_NS, ODOMETRY_MAX_AGE_NS, SCAN_MAX_AGE_NS, imu_heading, stamp_ns, yaw_of,
)
from .watchdog import usable_orientation


COMMAND_TOPIC = "/cmd_vel"
COMMAND_TYPE = "geometry_msgs/msg/TwistStamped"
# The nodes that turn commands into motion, on the robot and in the simulator. Any other
# subscriber, such as a recorder or "ros2 topic echo", only listens.
DRIVERS = ("robocar_runtime", "cmd_vel_adapter")
# Our nodes that may send commands: cmd_session on the robot, a controller itself without it.
COMMANDERS = ("cmd_session", "autorace_lap", "lane_guard", "roadworks", "parking", "gate_finish")
RUNTIME_SCAN_FRAME = "laser_frame"  # robocar_runtime refuses to drive on any other
# The gaps of a scan come and go: the report gives the widest ones of the whole check.
ARCS = ("widest_blind_arc_deg", "blind_ahead_deg", "blind_behind_deg")


def camera(msg):
    details = {"size": [msg.width, msg.height], "encoding": msg.encoding}
    valid = (bool(msg.width and msg.height and msg.step and msg.encoding)
             and len(msg.data) == msg.height * msg.step)
    return valid, details


def lidar_yaw(tf, frame):
    """Return the turn of the lidar on the robot, or None while the transform has not come."""
    try:
        return yaw_of(tf.lookup_transform("base_link", frame, Time()).transform.rotation)
    except TransformException:
        return None


def scan(msg, yaw):
    """Accept only a scan that the lap controller would drive on, forward and backward.

    Without the turn of the lidar it is not known where a gap lies, so the gaps are not judged.
    """
    bounds = [value if math.isfinite(value) else None for value in (msg.range_min, msg.range_max)]
    ranges = np.asarray(msg.ranges)
    usable = np.isposinf(ranges) | ((ranges >= msg.range_min) & (ranges <= msg.range_max))
    details = {"rays": len(ranges), "range_bounds_m": bounds, "blind_rays": int((~usable).sum())}
    valid = len(ranges) > 3 and laser_points(msg, 0., 0., 0.) is not None
    if math.isfinite(msg.angle_min) and math.isfinite(msg.angle_increment):
        arcs = [widest_blind_arc(msg.angle_min + msg.angle_increment * np.flatnonzero(usable),
                                 msg.angle_increment)]
        if yaw is not None:
            arcs += blind_ahead_and_behind(msg, yaw)
            valid = valid and max(arcs[1:]) <= MAX_BLIND_ARC_RAD
        details.update((name, round(math.degrees(arc), 1)) for name, arc in zip(ARCS, arcs))
    return valid, details


def odometry(msg):
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    details = {"child_frame": msg.child_frame_id}
    return all(math.isfinite(value) for value in (p.x, p.y, p.z)) and usable_orientation(q), details


def imu(msg):
    measured_heading = imu_heading(msg) is not None
    return measured_heading, {"orientation_available": measured_heading}


class SensorCheck:
    def __init__(self, max_age_ns):
        self.max_age_ns = max_age_ns
        self.count = self.bad = self.reordered = 0
        self.stale = self.future = 0
        self.oldest_ns = 0  # the greatest age of the newest message before the next one came
        self.first = self.last = None
        self.details, self.widest = {}, {}

    def receive(self, msg, inspect, now_ns):
        stamp = stamp_ns(msg.header.stamp)
        if now_ns <= 0 or stamp == self.last:
            return
        valid, detail = inspect(msg)
        self.details = {"frame": msg.header.frame_id, **detail}
        for name in detail.keys() & set(ARCS):
            self.widest[name] = max(detail[name], self.widest.get(name, 0.))
        if self.last is not None:
            self.oldest_ns = max(self.oldest_ns, now_ns - self.last)
            self.reordered += stamp < self.last
        if stamp <= 0 or not valid or not msg.header.frame_id:
            self.bad += 1
        elif stamp > now_ns:
            self.future += 1
        elif now_ns - stamp > self.max_age_ns:
            self.stale += 1
        if self.first is None:
            self.first = stamp
        self.last = stamp
        self.count += 1

    def summary(self, now_ns):
        dt = 0. if self.first is None else (self.last - self.first) / 1e9
        rate = (self.count-1) / dt if dt > 0 else 0.
        age = None if self.last is None else now_ns - self.last
        fresh = age is not None and 0 <= age <= self.max_age_ns
        # The controller stops the robot whenever the newest message gets too old.
        oldest = None if age is None else max(age, self.oldest_ns)
        without_pauses = fresh and oldest <= self.max_age_ns
        return {"pass": self.count >= 3 and dt > 0 and without_pauses
                and not (self.bad or self.reordered or self.stale or self.future),
                "messages": self.count, "rate_hz": round(rate, 2), "invalid": self.bad,
                "out_of_order": self.reordered, "stale": self.stale, "future": self.future,
                "latest_age_ms": None if age is None else round(age / 1e6, 2),
                "oldest_ms": None if oldest is None else round(oldest / 1e6, 2),
                "age_limit_ms": round(self.max_age_ns / 1e6),
                **self.details, **self.widest}


def command_path(publishers, subscriptions):
    """Judge who sends the commands of motion and who carries them out.

    One node may do each. A second runtime would drive the wheels against the first one, and
    nobody can tell what a node that is not ours will send.
    """
    def describe(endpoints):
        return sorted(f"{entry.node_namespace.rstrip('/')}/{entry.node_name}"
                      for entry in endpoints)

    receivers = [entry for entry in subscriptions if entry.topic_type == COMMAND_TYPE
                 and entry.node_name in DRIVERS]
    problems = {
        "no_receiver": not receivers,
        "several_receivers": len(receivers) > 1,
        "several_publishers": len(publishers) > 1,
        "unknown_publisher": any(entry.node_name not in COMMANDERS for entry in publishers),
        "wrong_type": any(entry.topic_type != COMMAND_TYPE for entry in publishers),
    }
    return {
        "pass": not any(problems.values()),
        "problems": [name for name, found in problems.items() if found],
        "publishers": describe(publishers),
        "twist_stamped_subscribers": describe(receivers),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--domain", type=int, help="Expected numeric ROS_DOMAIN_ID")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--imu-topic", default="/imu",
                        help="The real robocar publishes /ap/imu/experimental/data")
    parser.add_argument("--odom-heading", action="store_true",
                        help="Use odometry only, matching use_imu_heading:=false")
    parser.add_argument("--use-sim-time", action="store_true", help="Read the ROS clock from /clock")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    domain = os.environ.get("ROS_DOMAIN_ID", "0")
    if args.domain is not None and domain != str(args.domain):
        parser.error(f"ROS_DOMAIN_ID={domain}, expected {args.domain}")

    rclpy.init(args=[])
    node = rclpy.create_node("robocar_sensor_check", parameter_overrides=[
        Parameter("use_sim_time", value=args.use_sim_time),
    ])
    tf = Buffer()
    listener = TransformListener(tf, node)
    try:
        specs = [
            (args.image_topic, Image, camera, CAMERA_MAX_AGE_NS),
            ("/scan", LaserScan, lambda msg: scan(msg, lidar_yaw(tf, msg.header.frame_id)),
             SCAN_MAX_AGE_NS),
            ("/odom", Odometry, odometry, ODOMETRY_MAX_AGE_NS),
        ]
        if not args.odom_heading:
            specs.append((args.imu_topic, Imu, imu, ODOMETRY_MAX_AGE_NS))
        checks = {}
        for topic, message, inspect, max_age_ns in specs:
            resolved = node.resolve_topic_name(topic)
            if resolved in checks:
                parser.error(f"multiple sensor types were assigned to {resolved}")
            check = checks[resolved] = SensorCheck(max_age_ns)
            node.create_subscription(message, topic,
                                     lambda msg, *, sample=check, fn=inspect: sample.receive(
                                         msg, fn, node.get_clock().now().nanoseconds),
                                     qos_profile_sensor_data)
        deadline = time.monotonic() + args.seconds
        while (remaining := deadline - time.monotonic()) > 0:
            rclpy.spin_once(node, timeout_sec=min(.1, remaining))
        now_ns = node.get_clock().now().nanoseconds
        observed = {topic: check.summary(now_ns) for topic, check in checks.items()}
        scan_frame = observed["/scan"].get("frame")
        tf_ok = bool(scan_frame) and tf.can_transform("base_link", scan_frame, Time())
        if not args.use_sim_time and scan_frame != RUNTIME_SCAN_FRAME:
            observed["/scan"].update({"pass": False, "expected_frame": RUNTIME_SCAN_FRAME})
        command = command_path(node.get_publishers_info_by_topic(COMMAND_TOPIC),
                               node.get_subscriptions_info_by_topic(COMMAND_TOPIC))
        ready = all(info["pass"] for info in observed.values()) and tf_ok and command["pass"]
        report = {
            "pass": ready,
            "domain": domain,
            "clock": "simulation" if args.use_sim_time else "system",
            "sensors": observed,
            "lidar_tf": {"pass": tf_ok, "target_frame": "base_link", "source_frame": scan_frame},
            "command_path": command,
            "command_publishers": command["publishers"],
        }
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if ready else 1
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    finally:
        listener.unregister()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
