"""Stop AutoRace on stale perception or an obstacle ahead."""

import math

from geometry_msgs.msg import PointStamped, Twist, TwistStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from .scan_guard import ScanSample, forward_range, scan_stop_reason
from .watchdog import LaneSample, is_newer_stamp, lane_stop_reason


def velocity_message(linear, angular, stamp=None):
    velocity = Twist()
    velocity.linear.x = linear
    velocity.angular.z = angular
    if stamp is None:
        return velocity

    command = TwistStamped()
    command.header.stamp = stamp
    command.header.frame_id = "base_link"
    command.twist = velocity
    return command


class LaneGuard(Node):
    def __init__(self):
        super().__init__("lane_guard")
        self.max_frame_age_ns = self.timeout_ns("max_frame_age_s", 0.4)
        self.max_frame_silence_ns = self.timeout_ns("max_frame_silence_s", 1.0)
        self.max_command_age_ns = self.timeout_ns("max_command_age_s", 0.3)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.last_ros_now = 0
        self.sample = None
        self.scan = None
        self.command = None
        self.status = None

        self.stamped_output = self.declare_parameter(
            "stamped_output", False, descriptor=ParameterDescriptor(read_only=True)
        ).value
        output_type = TwistStamped if self.stamped_output else Twist
        self.velocity_pub = self.create_publisher(output_type, "/cmd_vel", 1)
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, "~/status", status_qos)
        self.create_subscription(PointStamped, "/lane_detector/center", self.on_center, 1)
        self.create_subscription(Twist, "/cmd_vel_raw", self.on_command, 1)
        read_only = ParameterDescriptor(read_only=True)
        self.scan_enabled = self.declare_parameter(
            "scan_enabled", False, descriptor=read_only
        ).value
        if self.scan_enabled:
            self.max_scan_age_ns = self.timeout_ns("max_scan_age_s", 0.5)
            self.max_scan_silence_ns = self.timeout_ns("max_scan_silence_s", 1.0)
            self.stop_distance_m = self.declare_parameter(
                "stop_distance_m", 0.35, descriptor=read_only
            ).value
            half_angle_deg = self.declare_parameter(
                "forward_half_angle_deg", 25.0, descriptor=read_only
            ).value
            if not math.isfinite(self.stop_distance_m) or self.stop_distance_m <= 0.0:
                raise ValueError("stop_distance_m must be positive and finite")
            if not 0.0 < half_angle_deg <= 90.0:
                raise ValueError("forward_half_angle_deg must be in (0, 90]")
            self.forward_half_angle_rad = math.radians(half_angle_deg)
            self.tf_buffer = Buffer(node=self)
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_subscription(
                LaserScan, "/scan", self.on_scan, qos_profile_sensor_data
            )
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
            self.sample = self.scan = self.command = None
        self.last_ros_now = ros_now
        return ros_now, self.steady_clock.now().nanoseconds

    def frame_reason(self, ros_now, steady_now):
        return lane_stop_reason(
            self.sample, ros_now, steady_now, self.max_frame_age_ns, self.max_frame_silence_ns
        )

    def laser_reason(self, ros_now, steady_now):
        return scan_stop_reason(
            self.scan, ros_now, steady_now, self.max_scan_age_ns,
            self.max_scan_silence_ns, self.stop_distance_m,
        )

    def stop_reason(self, ros_now, steady_now):
        if self.scan_enabled:
            reason = self.laser_reason(ros_now, steady_now)
            if reason is not None:
                return reason
        return self.frame_reason(ros_now, steady_now)

    def on_scan(self, msg):
        ros_now, steady_now = self.times()
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        latest = None if self.scan is None else self.scan.stamp_ns
        # A late, older scan must not replace a newer one that may show an obstacle.
        if not is_newer_stamp(stamp, latest, ros_now, allow_repeat=True):
            return
        if stamp == latest:
            steady_now = self.scan.received_ns

        nearest = None
        try:
            # The lidar is mounted with a fixed pose relative to base_link.
            rotation = self.tf_buffer.lookup_transform(
                "base_link", msg.header.frame_id, Time()
            ).transform.rotation
        except TransformException:
            pass
        else:
            yaw = math.atan2(
                2 * (rotation.w * rotation.z + rotation.x * rotation.y),
                1 - 2 * (rotation.y ** 2 + rotation.z ** 2),
            )
            nearest = forward_range(msg, yaw, self.forward_half_angle_rad)
        self.scan = ScanSample(stamp, steady_now, nearest)
        if nearest is None or nearest < self.stop_distance_m:
            self.command = None

    def on_center(self, msg):
        ros_now, steady_now = self.times()
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        latest = None if self.sample is None else self.sample.stamp_ns
        if not is_newer_stamp(stamp, latest, ros_now, allow_repeat=True):
            return
        valid = 0 <= msg.point.x <= 1 and 0 <= msg.point.y <= 1
        if not valid or self.frame_reason(ros_now, steady_now):
            self.command = None
        # Receiving the same frame again does not extend its lifetime.
        if self.sample is not None and stamp == self.sample.stamp_ns:
            steady_now = self.sample.received_ns
        self.sample = LaneSample(stamp, steady_now, valid)

    def on_command(self, msg):
        ros_now, steady_now = self.times()
        if self.stop_reason(ros_now, steady_now) or not (
            math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z)
        ):
            self.command = None
            return
        self.command = (steady_now, msg.linear.x, msg.angular.z)

    def publish_command(self):
        ros_now, steady_now = self.times()
        reason = self.stop_reason(ros_now, steady_now)
        if reason is None and (
            self.command is None or steady_now - self.command[0] > self.max_command_age_ns
        ):
            reason = "waiting_for_command"

        if reason is None:
            _, linear, angular = self.command
        else:
            self.command = None
            linear, angular = 0.0, 0.0
        stamp = self.get_clock().now().to_msg() if self.stamped_output else None
        self.velocity_pub.publish(velocity_message(linear, angular, stamp))
        status = reason or "forwarding"
        if status != self.status:
            self.status_pub.publish(String(data=status))
            detail = status
            if reason == "stale_frame":
                age_s = (ros_now - self.sample.stamp_ns) * 1e-9
                detail = f"{status}, image age {age_s:.3f} s"
            elif reason == "obstacle":
                detail = f"{status}, front range {self.scan.nearest_m:.3f} m"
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
