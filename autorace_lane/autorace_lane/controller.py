"""P-only lane following for the short AutoRace straight."""

from dataclasses import dataclass
import math

from geometry_msgs.msg import PointStamped, Twist
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor


@dataclass(frozen=True)
class PControl:
    kp: float = 1.0
    speed_mps: float = 0.10
    max_angular_rps: float = 0.65

    def __post_init__(self):
        for name, value in (
            ("kp", self.kp), ("speed_mps", self.speed_mps),
            ("max_angular_rps", self.max_angular_rps),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def velocities(self, center_x, enabled):
        if not enabled or center_x is None or not 0.0 <= center_x <= 1.0:
            return 0.0, 0.0
        # Image x increases to the right. A center on the left requires
        # positive angular velocity about the robot's vertical axis.
        error = 1.0 - 2.0 * center_x
        correction = self.kp * error
        angular = max(-self.max_angular_rps, min(self.max_angular_rps, correction))
        return self.speed_mps, angular


class LaneController(Node):
    def __init__(self):
        super().__init__("lane_controller")
        defaults = PControl()
        read_only = ParameterDescriptor(read_only=True)
        self.control = PControl(**{
            name: self.declare_parameter(name, getattr(defaults, name), descriptor=read_only).value
            for name in ("kp", "speed_mps", "max_angular_rps")
        })
        self.declare_parameter("enabled", False)
        self.center_x = None
        self.velocity_pub = self.create_publisher(Twist, "/cmd_vel_raw", 1)
        self.create_subscription(PointStamped, "/lane_detector/center", self.on_center, 1)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.05, self.publish_command, clock=self.steady_clock)

    def on_center(self, msg):
        self.center_x = msg.point.x if 0.0 <= msg.point.y <= 1.0 else None

    def publish_command(self):
        enabled = self.get_parameter("enabled").value
        velocity = Twist()
        velocity.linear.x, velocity.angular.z = self.control.velocities(self.center_x, enabled)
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
