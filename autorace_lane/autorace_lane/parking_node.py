"""Run the AutoRace parking section with camera, lidar and odometry interlocks."""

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

from .guard import velocity_message
from .camera_model import declare_camera
from .parking import Parking, ParkingConfig, camera_occupied, lidar_occupied, lidar_votes, marker_colors
from .roadworks import obstacle_in_sweep, to_local
from .section_sensors import SectionSensors


class ParkingNode(Node):
    def __init__(self):
        super().__init__("parking")
        readonly = ParameterDescriptor(read_only=True)
        defaults = ParkingConfig()
        self.config = ParkingConfig(**{
            field.name: self.declare_parameter(
                field.name, getattr(defaults, field.name), descriptor=readonly
            ).value
            for field in fields(defaults)
        })
        self.declare_parameter("enabled", False)
        self.camera = declare_camera(self)
        self.marker_colors = marker_colors(self.declare_parameter(
            "parking_marker_colors", ["green"], descriptor=readonly
        ).value)
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.sensors = SectionSensors(self, self.steady, use_imu_heading=True)
        self.bridge = CvBridge()
        self.mission = Parking(self.config)
        self.reported_cell = None
        self.origin = self.last_status = self.last_stage = None
        self.last_vote_frame = self.last_vote_scan = self.last_now = 0
        self.time_reset = False
        self.pub = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, "~/status", status_qos)
        self.stage_pub = self.create_publisher(String, "~/stage", status_qos)
        self.cell_pub = self.create_publisher(String, "~/free_cell", status_qos)
        self.create_timer(.05, self.tick, clock=self.steady)

    def confirm_cell(self):
        sensors = self.sensors
        frame, scan = sensors.frame, sensors.scan
        if frame.stamp_ns == self.last_vote_frame or scan.stamp == self.last_vote_scan:
            return
        if abs(frame.stamp_ns - scan.stamp) > 240_000_000:
            self.mission.observe(None, None)
            return
        at_frame = sensors.nearest_pose(frame.stamp_ns)
        if at_frame is None:
            return
        if self.last_vote_frame and frame.stamp_ns - self.last_vote_frame > 570_000_000:
            self.mission.observe(None, None)
        self.last_vote_frame, self.last_vote_scan = frame.stamp_ns, scan.stamp
        origin = self.origin
        points = to_local(scan.points, origin.x, origin.y, origin.yaw)
        try:
            bgr = self.bridge.imgmsg_to_cv2(sensors.camera, desired_encoding="bgr8")
            visual = camera_occupied(bgr, at_frame.relative_to(origin), self.config,
                                     self.camera, self.marker_colors)
        except (CvBridgeError, cv2.error, ValueError, TypeError):
            visual = None
        self.mission.observe_camera(visual)
        self.mission.observe_lidar(lidar_occupied(points, self.config),
                                   lidar_votes(points, self.config))

    def command(self, now):
        pose = self.sensors.odometry[-1]
        if self.origin is None:
            self.origin = pose
        x, y, yaw = pose.relative_to(self.origin)
        if not (-.06 <= x <= self.config.finish_x_m + .08 and -.16 <= y <= self.config.parked_y_m + .09):
            return 0., 0., "outside_section_envelope"
        if self.mission.stage == "selecting":
            self.confirm_cell()
        linear, angular = self.mission.command((x, y, yaw), now)
        if self.mission.free_cell != self.reported_cell:
            self.reported_cell = self.mission.free_cell
            self.cell_pub.publish(String(data=("left", "right")[self.reported_cell]))
        if not self.sensors.shows_the_way(linear, angular):
            return 0., 0., "blind_behind"
        points = to_local(self.sensors.scan.points, pose.x, pose.y, pose.yaw)
        if (linear or angular) and obstacle_in_sweep(points, linear, angular):
            return 0., 0., "obstacle_in_sweep"
        return linear, angular, "ready"

    def tick(self):
        now = self.get_clock().now()
        when = now.nanoseconds
        wall = self.steady.now().nanoseconds
        if when < self.last_now:
            self.sensors.clear()
            self.time_reset = self.origin is not None
            self.last_vote_frame = self.last_vote_scan = 0
            self.mission.observe(None, None)
        self.last_now = when
        reason = None
        if self.time_reset:
            reason = "time_reset"
        elif not self.get_parameter("enabled").value:
            reason = "disabled"
        elif self.mission.stage == "finished":
            reason = "finished"
        else:
            reason = self.sensors.readiness(when, wall)
        if reason:
            linear = angular = 0.
            self.mission.observe(None, None)
        else:
            linear, angular, reason = self.command(when)
        self.pub.publish(velocity_message(linear, angular, now.to_msg()))
        if reason != self.last_status:
            self.status_pub.publish(String(data=reason))
            self.last_status = reason
        stage = self.mission.stage
        if stage != self.last_stage:
            self.stage_pub.publish(String(data=stage))
            self.get_logger().info(stage)
            self.last_stage = stage


def main():
    rclpy.init()
    node = None
    try:
        node = ParkingNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
