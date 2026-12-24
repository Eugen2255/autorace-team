"""ROS 2 runner for the calibrated AutoRace roadworks section."""

from collections import deque
from dataclasses import fields

from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import String

from .guard import velocity_message
from .roadworks import (
    RoadworksConfig, first_block_side, fit_slalom, obstacle_in_sweep, steering, to_local,
)
from .section_sensors import SectionSensors
from .slalom_votes import confirmed_path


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
        self.sensors = SectionSensors(self, self.steady)
        self.origin = None
        self.votes = deque(maxlen=3)
        self.obstacle_side = self.last_scan_voted = self.last_status = None
        self.last_now = 0
        self.finished = self.clock_reset = False

        self.pub = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, "~/status", status_qos)
        self.side_pub = self.create_publisher(String, "~/first_block_side", status_qos)
        self.create_timer(.05, self.tick, clock=self.steady)

    def ready_reason(self, now, wall):
        if self.clock_reset:
            return "time_reset"
        if self.finished:
            return "finished"
        if not self.get_parameter("enabled").value:
            return "disabled"
        return self.sensors.readiness(now, wall)

    def confirm_side(self):
        scan, origin = self.sensors.scan, self.origin
        if scan.stamp == self.last_scan_voted:
            return
        self.last_scan_voted = scan.stamp
        points = to_local(scan.points, origin.x, origin.y, origin.yaw)
        fit = fit_slalom(points, self.config)
        side, path = fit or (first_block_side(points, self.config), None)
        if side is None:
            self.votes.clear()
            return
        self.votes.append((side, path))
        if len(self.votes) < self.votes.maxlen or any(s != side for s, _ in self.votes):
            return
        if any(candidate is not None for _, candidate in self.votes):
            path = confirmed_path(self.votes)
            if path is None:
                return
            self.config = path
        self.obstacle_side = side
        self.side_pub.publish(String(data="left" if side == 1 else "right"))

    def command(self):
        pose = self.sensors.odometry[-1]
        if self.origin is None:
            self.origin = pose
        if self.obstacle_side is None:
            self.confirm_side()
            if self.obstacle_side is None:
                return 0.0, 0.0, "waiting_first_block"

        progress, lateral, yaw = pose.relative_to(self.origin)
        if progress >= self.config.finish_m:
            self.finished = True
            return 0.0, 0.0, "finished"
        if progress < -.04 or abs(lateral) > .24 or abs(yaw) > 1.0:
            return 0.0, 0.0, "outside_section_envelope"

        linear = self.config.speed_mps
        angular = steering(progress, lateral, yaw, self.obstacle_side, self.config)
        points = to_local(self.sensors.scan.points, pose.x, pose.y, pose.yaw)
        if obstacle_in_sweep(points, linear, angular):
            return 0.0, 0.0, "obstacle_in_sweep"
        return linear, angular, "following"

    def tick(self):
        now = self.get_clock().now()
        wall = self.steady.now().nanoseconds
        if now.nanoseconds < self.last_now:
            self.sensors.clear()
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
