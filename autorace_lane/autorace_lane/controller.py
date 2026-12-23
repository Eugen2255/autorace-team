"""Frame-timed PID lane following for the short AutoRace straight."""

from dataclasses import dataclass, fields
import math

from geometry_msgs.msg import PointStamped, Twist
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from .enable_switch import EnableSwitch
from .watchdog import LaneSample, lane_stop_reason


@dataclass(frozen=True)
class PIDConfig:
    kp: float = 1.0
    ki: float = 0.0
    kd: float = 0.0
    speed_mps: float = 0.10
    max_angular_rps: float = 0.65
    max_frame_age_s: float = 0.4
    max_frame_silence_s: float = 1.0

    def __post_init__(self):
        for param in fields(self):
            value = getattr(self, param.name)
            minimum = 0.0 if param.name in ("ki", "kd") else 1e-9
            if not math.isfinite(value) or value < minimum:
                raise ValueError(f"{param.name} must be finite and at least {minimum}")


class LanePID:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.last_stamp_ns = None
        self.last_error = 0.0
        self.integral = 0.0
        self.angular = 0.0

    def velocities(self, center_x, stamp_ns):
        if center_x is None or not 0.0 <= center_x <= 1.0 or stamp_ns <= 0:
            self.reset()
            return 0.0, 0.0

        if stamp_ns == self.last_stamp_ns:
            return self.config.speed_mps, self.angular

        # Image x grows to the right, so positive error turns the robot left.
        error = 1.0 - 2.0 * center_x
        pd = self.config.kp * error
        if self.last_stamp_ns is not None:
            dt = (stamp_ns - self.last_stamp_ns) / 1e9
            if 0.0 < dt <= self.config.max_frame_age_s:
                pd += self.config.kd * (error - self.last_error) / dt
                change = self.config.ki * error * dt
                limit = self.config.max_angular_rps
                candidate = pd + self.integral + change
                pushes_saturation = (candidate > limit and change > 0.0) or (
                    candidate < -limit and change < 0.0
                )
                if not pushes_saturation:
                    self.integral = max(-limit, min(limit, self.integral + change))
            else:
                self.reset()

        limit = self.config.max_angular_rps
        self.angular = max(-limit, min(limit, pd + self.integral))
        self.last_error = error
        self.last_stamp_ns = stamp_ns
        return self.config.speed_mps, self.angular


class LaneController(Node):
    def __init__(self):
        super().__init__("lane_controller")
        defaults = PIDConfig()
        read_only = ParameterDescriptor(read_only=True)
        self.config = PIDConfig(**{
            param.name: self.declare_parameter(
                param.name, getattr(defaults, param.name), descriptor=read_only
            ).value
            for param in fields(defaults)
        })
        self.pid = LanePID(self.config)
        self.declare_parameter("enabled", False)
        self.switch = EnableSwitch(self)
        self.center_x = None
        self.sample = None
        self.last_ros_now = 0
        self.max_frame_age_ns = round(self.config.max_frame_age_s * 1e9)
        self.max_frame_silence_ns = round(self.config.max_frame_silence_s * 1e9)
        self.velocity_pub = self.create_publisher(Twist, "/cmd_vel_raw", 1)
        self.create_subscription(PointStamped, "/lane_detector/center", self.on_center, 1)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.05, self.publish_command, clock=self.steady_clock)

    def on_center(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        received = self.steady_clock.now().nanoseconds
        if self.sample is not None and stamp == self.sample.stamp_ns:
            received = self.sample.received_ns
        valid = 0.0 <= msg.point.x <= 1.0 and 0.0 <= msg.point.y <= 1.0
        self.sample = LaneSample(stamp, received, valid)
        self.center_x = msg.point.x if valid else None
        if not valid:
            self.pid.reset()

    def publish_command(self):
        ros_now = self.get_clock().now().nanoseconds
        if ros_now < self.last_ros_now:
            self.sample = None
        self.last_ros_now = ros_now

        velocity = Twist()
        reason = lane_stop_reason(
            self.sample, ros_now, self.steady_clock.now().nanoseconds,
            self.max_frame_age_ns, self.max_frame_silence_ns,
        )
        ended = self.switch.take_end()
        if self.get_parameter("enabled").value and not ended and reason is None:
            velocity.linear.x, velocity.angular.z = self.pid.velocities(
                self.center_x, self.sample.stamp_ns
            )
        else:
            self.pid.reset()
        self.velocity_pub.publish(velocity)


def main():
    rclpy.init()
    node = None
    try:
        node = LaneController()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
