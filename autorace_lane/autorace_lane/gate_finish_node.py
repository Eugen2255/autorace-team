"""ROS 2 entry point for the AutoRace gate and finish section."""

from dataclasses import fields

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import String

from .camera_model import declare_camera
from .gate_finish import (
    GateFinish, GateFinishConfig, gate_position, stop_line_distance, striped_flag_position,
)
from .guard import velocity_message
from .roadworks import obstacle_in_sweep, to_local
from .section_sensors import SectionSensors


class GateFinishNode(Node):
    def __init__(self):
        super().__init__("gate_finish")
        readonly = ParameterDescriptor(read_only=True)
        defaults = GateFinishConfig()
        config = GateFinishConfig(**{
            field.name: self.declare_parameter(
                field.name, getattr(defaults, field.name), descriptor=readonly
            ).value
            for field in fields(defaults)
        })
        self.mission = GateFinish(config)
        self.declare_parameter("enabled", False)
        self.camera = declare_camera(self)
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.sensors = SectionSensors(self, self.steady, use_imu_heading=True)
        self.bridge = CvBridge()
        self.origin = None
        self.last_frame_stamp = self.last_time = 0
        self.last_gate = self.last_status = self.last_stage = None
        self.clock_fault = False
        self.command_pub = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.stage_pub = self.create_publisher(String, "~/stage", status_qos)
        self.status_pub = self.create_publisher(String, "~/status", status_qos)
        self.gate_pub = self.create_publisher(String, "~/gate_observation", status_qos)
        self.create_timer(.05, self.tick, clock=self.steady)

    def observe(self):
        frame = self.sensors.frame
        stamp = frame.stamp_ns
        if stamp == self.last_frame_stamp:
            return
        at_frame = self.sensors.nearest_pose(stamp)
        if at_frame is None:
            return
        self.last_frame_stamp = stamp
        progress, _, _ = at_frame.relative_to(self.origin)
        try:
            bgr = self.bridge.imgmsg_to_cv2(self.sensors.camera, desired_encoding="bgr8")
            distance, position = stop_line_distance(bgr, self.camera), gate_position(bgr)
            by_stripes = striped_flag_position(bgr)
        except (CvBridgeError, cv2.error, ValueError, TypeError, ZeroDivisionError):
            distance = position = by_stripes = None
        position = self.mission.observe(distance, position, progress, stamp, by_stripes)
        if position != self.last_gate:
            self.gate_pub.publish(String(data=position or "unknown"))
            self.last_gate = position

    def command(self, now):
        pose = self.sensors.odometry[-1]
        if self.origin is None:
            self.origin = pose
        local = pose.relative_to(self.origin)
        if self.mission.stage in ("approach", "waiting_gate"):
            if abs(local[1]) > .14 or abs(local[2]) > .4:
                return 0., 0., "off_route"
        if self.mission.stage == "approach" or self.mission.watches_the_arm():
            self.observe()
            origin = self.origin
            points = to_local(self.sensors.scan.points, origin.x, origin.y, origin.yaw)
            self.mission.observe_arm(points, self.sensors.scan.stamp)
        linear, angular, status = self.mission.command(local, now)
        if not self.sensors.shows_the_way(linear, angular):
            return 0., 0., "blind_behind"
        if linear or angular:
            points = self.sensors.points_around(pose)
            if obstacle_in_sweep(points, linear, angular):
                return 0., 0., "obstacle_in_sweep"
        return linear, angular, status

    def tick(self):
        now = self.get_clock().now()
        timestamp = now.nanoseconds
        if timestamp < self.last_time:
            self.sensors.clear()
            self.last_frame_stamp = 0
            self.clock_fault = self.origin is not None
        self.last_time = timestamp

        if self.clock_fault:
            reason = "time_reset"
        elif not self.get_parameter("enabled").value:
            reason = "disabled"
        elif self.mission.stage == "finished":
            reason = "finished"
        else:
            reason = self.sensors.readiness(timestamp, self.steady.now().nanoseconds)
        if reason:
            linear = angular = 0.
        else:
            linear, angular, reason = self.command(timestamp)

        self.command_pub.publish(velocity_message(linear, angular, now.to_msg()))
        if reason != self.last_status:
            self.status_pub.publish(String(data=reason))
            self.last_status = reason
        if self.mission.stage != self.last_stage:
            self.last_stage = self.mission.stage
            self.stage_pub.publish(String(data=self.last_stage))
            self.get_logger().info(self.last_stage)


def main():
    rclpy.init()
    node = None
    try:
        node = GateFinishNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
