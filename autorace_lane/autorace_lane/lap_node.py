"""One command publisher for the continuous AutoRace 2026 simulator course."""

from collections import deque
import math

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, TwistStamped
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import String

from .controller import LanePID, PIDConfig
from .gate_finish import GateFinish, GateFinishConfig, gate_position, stop_line_distance
from .guard import velocity_message
from .landmarks import find_place
from .lap_paths import GATE, PARKING, ROADWORKS, START, PathFollower, connections
from .camera_model import declare_camera
from .parking import Parking, ParkingConfig, camera_occupied, lidar_occupied, marker_colors
from .roadworks import RoadworksConfig, first_block_side, obstacle_in_sweep, steering, to_local
from .section_sensors import PlanarPose, SectionSensors, stamp_ns
from .start_brake import StartBrake, StartBrakeConfig, braking_entry_distance, signal_color
from .watchdog import LaneSample, is_late_stamp, lane_stop_reason

# Cruise speeds of the full lap, m/s. The single-section launches keep the slower speeds
# from their YAML files. Between the roadworks blocks the turn rate is the limit, so that
# section and the way into it stay slow.
SPEED = {
    "start": .28, "to_bumps": .18, "bumps": .15, "to_roadworks": .10, "roadworks": .10,
    "to_parking": .16, "parking_lane": .16, "parking_cell": .12,
    "to_gate": .18, "gate_approach": .12, "gate_finish": .17,
}

# Share of the error seen in one scan that is corrected at once. The lidar gives ten scans
# a second, so the place settles within a second and the noise averages out.
CORRECTION_GAIN = .3


def section_pose(pose, origin):
    x, y = to_local(np.asarray(pose[:2]), *origin)
    return x, y, math.remainder(pose[2] - origin[2], math.tau)


def origin_for(raw, place):
    """Odometry pose of the start line, given the place on the track that belongs to raw."""
    yaw = raw.yaw - (place[2] - START[2])
    dx, dy = place[0] - START[0], place[1] - START[1]
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return PlanarPose(raw.stamp, raw.received, raw.x - (cosine*dx - sine*dy),
                      raw.y - (sine*dx + cosine*dy), yaw)


class LapController(Node):
    def __init__(self):
        super().__init__("autorace_lap")
        self.declare_parameter("enabled", False)
        # Heading from the IMU orientation; false takes it from /odom instead
        # (needed when the IMU message carries no orientation).
        use_imu_heading = self.declare_parameter(
            "use_imu_heading", True, descriptor=ParameterDescriptor(read_only=True)
        ).value
        # Correct the drift of the odometry by the roadworks blocks. Switch it off if the
        # blocks on the real track do not stand where they do in the simulator.
        self.correct_by_blocks = self.declare_parameter(
            "correct_by_blocks", True, descriptor=ParameterDescriptor(read_only=True)
        ).value
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.sensors = SectionSensors(self, self.steady, use_imu_heading=use_imu_heading)
        self.bridge = CvBridge()
        # One camera model for the start zone, parking and stop-line checks.
        self.camera = declare_camera(self)
        self.marker_colors = marker_colors(self.declare_parameter(
            "parking_marker_colors", ["green"], descriptor=ParameterDescriptor(read_only=True)
        ).value)
        self.start = StartBrake(StartBrakeConfig(
            cruise_mps=SPEED["start"],
            camera_height_m=self.camera.height_m, camera_forward_m=self.camera.forward_m,
            camera_pitch_rad=self.camera.pitch_rad,
            camera_focal_width_ratio=self.camera.focal_width_ratio,
        ))
        # The gain stays at its default. Raised along with the speed, it cut the zigzag
        # corners as soon as the drive was slower than asked.
        self.pid = LanePID(PIDConfig(speed_mps=SPEED["bumps"]))
        self.roadworks = RoadworksConfig(speed_mps=SPEED["roadworks"])
        self.parking = Parking(ParkingConfig(
            travel_mps=SPEED["parking_lane"], parking_mps=SPEED["parking_cell"],
        ))
        self.gate = GateFinish(GateFinishConfig(
            approach_speed_mps=SPEED["gate_approach"], finish_speed_mps=SPEED["gate_finish"],
            arc_radius_m=(GATE[1] - START[1]) / 2,
        ))
        self.paths = connections()
        self.links = {
            "to_bumps": "bumps", "to_roadworks": "roadworks",
            "to_parking": "parking", "to_gate": "gate",
        }
        self.phase = "start"
        self.follower = None
        self.origin = self.first_origin = None
        self.lane_sample = self.lane_center = self.lane_row = None
        self.first_block = self.braked_ns = None
        self.last_frame = self.last_scan = self.last_match = self.last_lane = self.last_time = 0
        self.block_votes = deque(maxlen=3)
        self.time_fault = False
        self.reported = {}
        self.pub = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.outputs = {
            name: self.create_publisher(String, "~/" + name, latched)
            for name in ("stage", "status", "signal", "first_block", "free_cell", "barrier",
                         "correction")
        }
        self.create_subscription(PointStamped, "/lane_detector/center", self.on_center, 1)
        self.create_timer(.05, self.tick, clock=self.steady)

    def status(self, key, value):
        if self.reported.get(key) == value:
            return
        self.reported[key] = value
        self.outputs[key].publish(String(data=value))
        if key == "stage":
            self.get_logger().info(value)

    def on_center(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        latest = None if self.lane_sample is None else self.lane_sample.stamp_ns
        if is_late_stamp(stamp, latest, self.get_clock().now().nanoseconds):
            return
        valid = 0 <= msg.point.x <= 1 and 0 <= msg.point.y <= 1
        self.lane_center = msg.point.x if valid else None
        self.lane_row = msg.point.y
        self.lane_sample = LaneSample(stamp, self.steady.now().nanoseconds, valid)

    def global_pose(self, pose, origin=None):
        x, y, yaw = pose.relative_to(origin or self.origin)
        return x + START[0], y + START[1], yaw

    def survey_points(self, anchor):
        origin = self.origin
        points = to_local(self.sensors.scan.points, origin.x, origin.y, origin.yaw) + START[:2]
        return to_local(points, *anchor)

    def correct_place(self, raw):
        """Move the estimated place towards the one that fits the roadworks blocks in the scan."""
        scan = self.sensors.scan
        if not self.correct_by_blocks or scan.stamp == self.last_match:
            return
        self.last_match = scan.stamp
        place = self.global_pose(raw)
        fix = find_place(self.survey_points((0., 0., 0.)), place, self.first_block, self.roadworks)
        if fix is None:
            return
        place = np.add(place, CORRECTION_GAIN * np.array([fix.dx, fix.dy, fix.dyaw]))
        self.origin = origin_for(raw, place)
        x, y, yaw = section_pose(place, self.global_pose(raw, self.first_origin))
        self.status("correction", f"{x:+.2f} m ahead, {y:+.2f} m left, {math.degrees(yaw):+.0f} deg")

    def enter(self, phase):
        self.phase = phase
        if phase in self.paths:
            self.follower = PathFollower(self.paths[phase], SPEED[phase])
        self.last_frame = self.last_scan = 0

    def observation(self):
        stamp = self.sensors.frame.stamp_ns
        if stamp == self.last_frame:
            return None
        at_frame = self.sensors.nearest_pose(stamp)
        if at_frame is None:
            return None
        self.last_frame = stamp
        try:
            image = self.bridge.imgmsg_to_cv2(self.sensors.camera, desired_encoding="bgr8")
        except (CvBridgeError, cv2.error, ValueError, TypeError) as error:
            self.sensors.reject_frame()
            raise ValueError("unreadable camera frame") from error
        return image, self.global_pose(at_frame), stamp

    def start_command(self, pose, now, dt):
        x, y, yaw = pose
        sample = self.observation()
        if sample is not None:
            image, frame_pose, stamp = sample
            if self.start.state == "waiting_green":
                color = signal_color(image)
                self.start.observe_signal(color, stamp)
                self.status("signal", color)
            elif self.start.state == "accelerating":
                distance = braking_entry_distance(image, self.start.config)
                self.start.observe_zone(frame_pose[0] - START[0], distance)
        self.start.start_if_green()
        velocity = self.start.command_speed(x - START[0], dt, True)
        if self.start.state == "stopped":
            if self.braked_ns is None:
                self.braked_ns = now
            elif now - self.braked_ns >= 1_300_000_000:
                self.enter("to_bumps")
        if not velocity:
            return 0., 0., self.start.state
        angular = np.clip(-2.5*yaw - 5.0*(y - START[1]), -.6, .6)
        return velocity, float(angular), "forwarding"

    def bumps_command(self, pose, now, wall):
        x, y, yaw = pose
        if x <= .435 and y > 1.55 and abs(abs(yaw)-math.pi) <= .58:
            self.enter("to_roadworks")
            return 0., 0., "transition"
        reason = lane_stop_reason(self.lane_sample, now, wall, 400_000_000, 700_000_000)
        if reason:
            self.pid.reset()
            return 0., 0., reason
        linear, angular = self.pid.velocities(self.lane_center, self.lane_sample.stamp_ns)
        return linear, angular, "forwarding"

    def roadworks_command(self, pose):
        scan = self.sensors.scan
        if self.first_block is None:
            if scan.stamp != self.last_scan:
                self.last_scan = scan.stamp
                side = first_block_side(self.survey_points(ROADWORKS), self.roadworks)
                if side is None:
                    self.block_votes.clear()
                else:
                    self.block_votes.append(side)
                    if len(self.block_votes) == 3 and len(set(self.block_votes)) == 1:
                        self.first_block = side
                        self.status("first_block", "left" if side == 1 else "right")
            return 0., 0., "waiting_first_block"
        x, y, yaw = section_pose(pose, ROADWORKS)
        if x >= self.roadworks.finish_m:
            self.enter("to_parking")
            return 0., 0., "transition"
        if not (-.06 <= x and abs(y) <= .25 and abs(yaw) <= 1.0):
            return 0., 0., "off_route"
        return (self.roadworks.speed_mps,
                steering(x, y, yaw, self.first_block, self.roadworks), "forwarding")

    def parking_command(self, pose, now):
        if self.parking.stage == "selecting":
            scan = self.sensors.scan
            if scan.stamp != self.last_scan and abs(scan.stamp - self.sensors.frame.stamp_ns) <= 240_000_000:
                sample = self.observation()
                if sample is not None:
                    image, frame_pose, _ = sample
                    self.last_scan = scan.stamp
                    visual = camera_occupied(image, section_pose(frame_pose, PARKING),
                                             self.parking.config, self.camera, self.marker_colors)
                    lidar = lidar_occupied(self.survey_points(PARKING), self.parking.config)
                    self.parking.observe(visual, lidar)
                    if self.parking.free_cell is not None:
                        self.status("free_cell", ("left", "right")[self.parking.free_cell])
        linear, angular = self.parking.command(section_pose(pose, PARKING), now)
        if self.parking.stage == "finished":
            self.enter("to_gate")
            return 0., 0., "transition"
        return linear, angular, "parking"

    def observe_lane(self):
        """Pass a new lane middle from the camera on to the gate section."""
        sample = self.lane_sample
        if sample is None or not sample.valid or sample.stamp_ns == self.last_lane:
            return
        self.last_lane = sample.stamp_ns
        at_frame = self.sensors.nearest_pose(sample.stamp_ns)
        image = self.sensors.camera
        point = self.camera.road_point(self.lane_center, self.lane_row, image.height / image.width)
        if at_frame is not None and point is not None:
            self.gate.observe_lane(*point, section_pose(self.global_pose(at_frame), GATE))

    def gate_command(self, pose, now):
        if self.gate.stage in ("approach", "waiting_gate"):
            self.observe_lane()
            sample = self.observation()
            if sample is not None:
                image, frame_pose, stamp = sample
                position = gate_position(image)
                self.status("barrier", position or "unknown")
                self.gate.observe(stop_line_distance(image, self.camera), position,
                                  section_pose(frame_pose, GATE)[0], stamp)
        linear, angular, status = self.gate.command(section_pose(pose, GATE), now)
        if self.gate.stage == "finished":
            self.enter("finished")
        return linear, angular, status

    def command(self, pose, now, wall, dt):
        linear, angular, status = self.section_command(pose, now, wall, dt)
        if status == "transition":
            # Drive on in the same tick. On the robot a zero ends the control session,
            # and the next motion has to wait for Guided and enable_control again.
            return self.section_command(pose, now, wall, dt)
        return linear, angular, status

    def section_command(self, pose, now, wall, dt):
        if self.phase == "start":
            return self.start_command(pose, now, dt)
        if self.phase in self.links:
            linear, angular, status = self.follower.command(pose)
            if status == "arrived":
                self.enter(self.links[self.phase])
                return 0., 0., "transition"
            return linear, angular, status
        if self.phase == "bumps":
            return self.bumps_command(pose, now, wall)
        if self.phase == "roadworks":
            return self.roadworks_command(pose)
        if self.phase == "parking":
            return self.parking_command(pose, now)
        if self.phase == "gate":
            return self.gate_command(pose, now)
        return 0., 0., "finished"

    def stage(self):
        detail = {"start": self.start.state, "parking": self.parking.stage, "gate": self.gate.stage}
        return f"{self.phase}/{detail[self.phase]}" if self.phase in detail else self.phase

    def tick(self):
        when = self.get_clock().now()
        now = when.nanoseconds
        wall = self.steady.now().nanoseconds
        dt = min(.10, max(0., (now - self.last_time) / 1e9))
        if now < self.last_time:
            self.time_fault = self.origin is not None
            self.sensors.clear()
            self.lane_sample = None
        self.last_time = now
        ready = self.sensors.readiness(now, wall)
        if self.time_fault:
            reason = "time_reset"
        elif not self.get_parameter("enabled").value:
            reason = "disabled"
        else:
            reason = ready

        linear = angular = 0.
        if reason:
            self.start.speed = 0.
            self.start.observe_signal("unknown", now)
            self.start.observe_zone(0., None)
            self.parking.observe(None, None)
            self.gate.open_stamps.clear()
            self.gate.line_estimates.clear()
            self.block_votes.clear()
        else:
            raw = self.sensors.odometry[-1]
            if self.origin is None:
                self.origin = self.first_origin = raw
            self.correct_place(raw)
            pose = self.global_pose(raw)
            try:
                linear, angular, reason = self.command(pose, now, wall, dt)
            except (cv2.error, ValueError, ZeroDivisionError):
                reason = "invalid_observation"
                self.start.speed = 0.
            if linear or angular:
                points = to_local(self.sensors.scan.points, raw.x, raw.y, raw.yaw)
                if obstacle_in_sweep(points, linear, angular):
                    linear = angular = 0.
                    reason = "obstacle_in_sweep"
                    self.start.hold(pose[0] - START[0])
        self.pub.publish(velocity_message(linear, angular, when.to_msg()))
        self.status("stage", self.stage())
        self.status("status", reason)


def main():
    rclpy.init()
    node = None
    try:
        node = LapController()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
