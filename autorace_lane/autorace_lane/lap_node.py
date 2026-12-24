"""One command publisher for the continuous AutoRace 2026 course.

enabled:=true begins a new lap from the start line, enabled:=false or the finish ends it.
Missed stations have fallback decisions. The real robot still waits for a confirmed green
and an open barrier, and stops if an obstacle blocks the path.
"""

from collections import deque, namedtuple
from dataclasses import replace
import math

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, TwistStamped
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import String

from .controller import LanePID, PIDConfig
from .enable_switch import EnableSwitch
from .gate_finish import GateFinish, GateFinishConfig, gate_position, stop_line_distance
from .guard import velocity_message
from .landmarks import find_place
from .lane_axis import LaneAxis, StraightMeasure
from .lap_paths import GATE, PARKING, ROADWORKS, START, PathFollower, connections
from .camera_model import declare_camera
from .parking import (
    Parking, ParkingConfig, camera_occupied, lidar_occupied, lidar_votes, marker_colors,
)
from .roadworks import (
    RoadworksConfig, first_block_side, fit_slalom, in_the_way, likely_block_side,
    obstacle_in_sweep, steering, to_local,
)
from .section_sensors import POSE_LEAD_NS, PlanarPose, SectionSensors, stamp_ns
from .slalom_votes import confirmed_path
from .start_brake import StartBrake, StartBrakeConfig, braking_entry_distance
from .watchdog import LaneSample, is_late_stamp, lane_stop_reason

# Cruise speeds of the full lap, m/s. The single-section launches keep the slower speeds
# from their YAML files. Between the roadworks blocks the turn rate is the limit, so that
# section and the way into it stay slow.
SPEED = {
    "start": .30, "to_bumps": .18, "bumps": .15, "to_roadworks": .10, "roadworks": .10,
    "to_parking": .16, "parking_lane": .16, "parking_cell": .12,
    "to_gate": .18, "gate_approach": .12, "gate_finish": .17,
}

# Leave room for the drive to ramp down after the first zero command. The
# required stationary intervals are 1 s at the patch and 2 s inside the bay.
BRAKE_HOLD_NS = 1_650_000_000
PARK_HOLD_S = 2.6
LAP_STOP_INSIDE_M = .250  # axle at rest, with the long rear overhang inside the patch
LAP_BRAKING_MPS2 = .17  # below the 0.25 m/s² drive ramp, allowing for command delay

# Share of the error seen in one scan that is corrected at once. The lidar gives ten scans
# a second, so the place settles within a second and the noise averages out.
CORRECTION_GAIN = .3

# How long the robot stands before it goes on without the reading it waits for, seconds.
LANE_PATIENCE_S = 1.5  # in all, then the zigzag is driven by odometry...
LANE_IS_BACK_S = 1.  # ...until the camera has seen the lane for so long without a break
LANE_MAX_AGE_NS, LANE_MAX_SILENCE_NS = 400_000_000, 700_000_000
OFF_ROUTE_PATIENCE_S = 1.5
BLOCK_PATIENCE_S = 2.5  # then all three blocks vote for the layout
BLOCK_GUESS_S = 6.
# In ticks of a commanded motion, 20 a second. An obstacle at the very edge of the outline is
# in one scan and not in the next, so it is gone only after CLEAR_TICKS without it.
OBSTACLE_PATIENCE_TICKS = 60  # then the robot passes with millimetres to spare or backs out
CLEAR_TICKS = 20
# Stuck at a block even so: the robot backs up, reads the side of the first block again and
# tries once more, by turns on a path that keeps farther from the blocks and on the usual one.
RETREAT_TICKS = 120
RETREAT_M, RETREAT_MPS = .18, .06
WIDE_SLALOM = {"lateral_offset_m": .105, "speed_mps": .07,
               "exit_shift_start_m": 1.62, "finish_m": 2.0}  # the last block may stand farther
# This path turns so sharply that the runtime's own limits allow it only at a crawl. The first
# try is faster: with the raised limits it is enough, and a crawl takes 20 s longer.
WIDE_AGAIN_MPS = .04
LOST_LANE_MPS = .10
# The runtime of the course drives no faster than this unless its limits are raised.
RUNTIME_MPS, RUNTIME_RPS = .10, .30

START_LANE_SEARCH_M = .12  # the lane is this close to where the last frames have shown it
BRAKING_ENTRY_M = .16 + 2.38  # distance to the first gate and then to the patch

# A step of the system clock back by less than this (time synchronisation on the robot) only
# makes the samples look late for a moment. A longer one is a restarted simulator.
CLOCK_STEP_NS = 1_000_000_000


LaneMiddle = namedtuple("LaneMiddle", "sample center row")


def section_pose(pose, origin):
    x, y = to_local(np.asarray(pose[:2]), *origin)
    return x, y, math.remainder(pose[2] - origin[2], math.tau)


def origin_for(raw, place, travel_factor=1.):
    """Odometry pose of the start line, given the place on the track that belongs to raw."""
    yaw = raw.yaw - (place[2] - START[2])
    dx, dy = (place[0] - START[0]) / travel_factor, (place[1] - START[1]) / travel_factor
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return PlanarPose(raw.stamp, raw.received, raw.x - (cosine*dx - sine*dy),
                      raw.y - (sine*dx + cosine*dy), yaw)


class LapController(Node):
    require_gate_confirmation = False  # also used by the offline simulation

    def __init__(self):
        super().__init__("autorace_lap")
        self.declare_parameter("enabled", False)
        self.switch = EnableSwitch(self)
        # The way out when the traffic light is not recognised: true starts the robot at once
        # and turns itself off. The station is lost, the rest of the lap is not.
        self.declare_parameter("start_without_signal", False)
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
        self.require_gate_confirmation = self.declare_parameter(
            "require_gate_confirmation", False, descriptor=ParameterDescriptor(read_only=True)
        ).value
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.sensors = SectionSensors(self, self.steady, use_imu_heading=use_imu_heading)
        self.bridge = CvBridge()
        # One camera model for the start zone, parking and stop-line checks.
        self.camera = declare_camera(self)
        self.marker_colors = marker_colors(self.declare_parameter(
            "parking_marker_colors", ["green"], descriptor=ParameterDescriptor(read_only=True)
        ).value)
        self.start_config = StartBrakeConfig(
            cruise_mps=SPEED["start"], stop_inside_m=LAP_STOP_INSIDE_M,
            braking_mps2=LAP_BRAKING_MPS2,
            camera_height_m=self.camera.height_m, camera_forward_m=self.camera.forward_m,
            camera_pitch_rad=self.camera.pitch_rad,
            camera_focal_width_ratio=self.camera.focal_width_ratio,
        )
        # The gain stays at its default. Raised along with the speed, it cut the zigzag
        # corners as soon as the drive was slower than asked.
        self.pid = LanePID(PIDConfig(speed_mps=SPEED["bumps"]))
        self.roadworks = RoadworksConfig(speed_mps=SPEED["roadworks"])
        self.parking_config = ParkingConfig(
            travel_mps=SPEED["parking_lane"], parking_mps=SPEED["parking_cell"], hold_s=PARK_HOLD_S,
        )
        self.gate_config = GateFinishConfig(
            approach_speed_mps=SPEED["gate_approach"], finish_speed_mps=SPEED["gate_finish"],
            arc_radius_m=(GATE[1] - START[1]) / 2,
        )
        self.paths = connections()
        self.links = {
            "to_bumps": "bumps", "to_roadworks": "roadworks",
            "to_parking": "parking", "to_gate": "gate",
        }
        self.forget_lane()
        self.last_time = 0
        self.new_lap()
        self.pub = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.outputs = {
            name: self.create_publisher(String, "~/" + name, latched)
            for name in ("stage", "status", "signal", "first_block", "free_cell", "barrier",
                         "correction")
        }
        self.create_subscription(PointStamped, "/lane_detector/center", self.on_center, 1)
        self.create_timer(.05, self.tick, clock=self.steady)

    def new_lap(self):
        """Forget the last attempt: the next one begins at the start line with a red light."""
        self.start = StartBrake(self.start_config)
        self.start_lane = LaneAxis(START_LANE_SEARCH_M)
        self.straight = StraightMeasure(START[0], self.paths["bumps"][0, 0])
        self.travel_factor = 1.
        self.parking = Parking(self.parking_config)
        self.gate = GateFinish(self.gate_config, require_confirmation=self.require_gate_confirmation)
        self.pid.reset()
        self.phase = "start"
        self.entered_ns = 0
        self.follower = None
        self.origin = self.first_origin = None
        self.first_block = self.braked_ns = None
        self.last_frame = self.last_scan = self.last_match = 0
        self.block_votes = deque(maxlen=3)
        self.time_fault = False
        self.lane_lost_s, self.lane_seen_ns = 0., None
        self.by_odometry = False
        self.blocks_reach_m = .25
        self.squeezing, self.obstacle_ticks, self.clear_ticks = False, 0, CLEAR_TICKS
        self.slalom, self.retreat_from = self.roadworks, None
        self.measured_slalom = False
        self.wide_slalom = replace(self.roadworks, **WIDE_SLALOM)
        self.origin_before_blocks = None
        self.guessed_side = 1
        self.waiting_for, self.waiting_since_ns = None, 0
        self.reported = {}

    def forget_lane(self):
        self.lane_sample = self.lane_seen = None  # the newest one and the newest valid one
        self.lane_middles = deque(maxlen=24)  # by both tapes, not used on a straight yet

    def waited(self, reason, now):
        """Seconds for which this reason has been holding the robot without a break."""
        return (now - self.waiting_since_ns) / 1e9 if self.waiting_for == reason else 0.

    def status(self, key, value):
        if self.reported.get(key) == value:
            return
        self.reported[key] = value
        self.outputs[key].publish(String(data=value))
        if key == "stage":
            self.get_logger().info(value)

    def on_center(self, msg):
        stamp, now = stamp_ns(msg.header.stamp), self.get_clock().now().nanoseconds
        latest = None if self.lane_sample is None else self.lane_sample.stamp_ns
        if is_late_stamp(stamp, latest, now):
            return
        valid = 0 <= msg.point.x <= 1 and 0 <= msg.point.y <= 1
        self.lane_sample = LaneSample(stamp, self.steady.now().nanoseconds, valid)
        if valid:
            self.lane_seen = LaneMiddle(self.lane_sample, msg.point.x, msg.point.y)
            # A middle by one tape is only as good as the measured camera. That is enough to steer
            # by, but it may not turn the whole lane.
            by_both_tapes = msg.point.z > 1
            if by_both_tapes and stamp <= now + POSE_LEAD_NS:  # the pose of a later one never comes
                self.lane_middles.append(self.lane_seen)

    def global_pose(self, pose, origin=None):
        x, y, yaw = pose.relative_to(origin or self.origin)
        factor = self.travel_factor if origin is None else 1.  # explicit origin for raw log
        return factor*x + START[0], factor*y + START[1], yaw

    def survey_points(self, anchor):
        origin = self.origin
        points = to_local(self.sensors.scan.points, origin.x, origin.y, origin.yaw) + START[:2]
        if self.travel_factor != 1.:
            # Translate the whole scan by the wheel error at capture time. Scaling
            # the cloud would change the size and distance of the obstacles too.
            raw = self.sensors.nearest_pose(self.sensors.scan.stamp) or self.sensors.odometry[-1]
            points += (self.travel_factor - 1.) * np.asarray(raw.relative_to(origin)[:2])
        return to_local(points, *anchor)

    def correct_place(self, raw):
        """Move the estimated place towards the one that fits the roadworks blocks in the scan."""
        scan = self.sensors.scan
        if (not self.correct_by_blocks and (self.measured_slalom or self.origin_before_blocks is None)
                or scan.stamp == self.last_match):
            return
        self.last_match = scan.stamp
        place = self.global_pose(raw)
        fix = find_place(self.survey_points((0., 0., 0.)), place, self.first_block,
                         self.roadworks, self.sensors.lidar_at,
                         beyond=self.phase not in ("bumps", "to_roadworks", "roadworks"))
        if fix is None:
            return
        self.move_to(raw, np.add(place, CORRECTION_GAIN * np.array([fix.dx, fix.dy, fix.dyaw])))

    def move_to(self, raw, place):
        """Take the robot to be at this place on the track."""
        self.origin = origin_for(raw, place, self.travel_factor)
        x, y, yaw = section_pose(place, self.global_pose(raw, self.first_origin))
        self.status("correction", f"{x:+.2f} m ahead, {y:+.2f} m left, {math.degrees(yaw):+.0f} deg")

    @property
    def sent_off(self):
        return self.get_parameter("start_without_signal").value

    def enter(self, phase):
        self.phase = phase
        if phase in self.paths:
            self.follower = PathFollower(
                self.paths[phase], LOST_LANE_MPS if phase == "bumps" else SPEED[phase])
        self.last_frame = self.last_scan = 0
        self.lane_middles.clear()  # they belong to the section before
        self.entered_ns = self.last_time

    def observation(self):
        """A new picture with the place where it was taken and its stamp, or None."""
        sample = self.sensors.picture(self.last_frame, self.last_time)
        if sample is None:
            return None
        self.last_frame, picture, at_frame = sample
        image = self.readable(picture)
        return None if image is None else (image, self.global_pose(at_frame), self.last_frame)

    def readable(self, picture):
        try:
            return self.bridge.imgmsg_to_cv2(picture, desired_encoding="bgr8")
        except (CvBridgeError, cv2.error, ValueError, TypeError) as error:
            self.get_logger().warning(f"Unreadable camera frame: {error}",
                                      throttle_duration_sec=2.0)
            return None

    def watch_signal(self):
        """Read the traffic light. The robot stands, so the picture needs no pose."""
        self.lane_middles.clear()  # the robot may still be moved by hand
        pictures = list(self.sensors.pictures)
        stamps = [stamp for stamp, _ in pictures]
        # Every frame counts, a red one between two ticks too. The first time only the newest.
        first = stamps.index(self.last_frame) + 1 if self.last_frame in stamps else -1
        for stamp, picture in pictures[first:]:
            self.last_frame = stamp
            image = self.readable(picture)
            color = "unknown" if image is None else self.start.signal.read(image)
            self.start.observe_signal(color, stamp)
            self.status("signal", color)

    def start_command(self, pose, now, dt):
        if self.start.state == "waiting_green" and self.sent_off:
            # The request stays in force for now: an obstacle may still hold the robot here.
            self.get_logger().warning("Starting without the traffic light, as requested",
                                      throttle_duration_sec=2.0)
            self.start.state = "accelerating"
        elif self.start.state == "waiting_green":
            self.watch_signal()
        elif self.start.state == "accelerating":
            sample = self.observation()
            if sample is not None:
                image, frame_pose, _ = sample
                distance = braking_entry_distance(image, self.start.config)
                self.start.observe_zone(frame_pose[0] - START[0], distance)
        if self.start.state in ("accelerating", "braking"):
            self.observe_lane(self.start_lane, START)
        # The robot is put on the start line by hand: it follows the lane, not its first heading.
        x, y, yaw = self.start_lane.pose(section_pose(pose, START))
        self.start.start_if_green()
        velocity = self.start.command_speed(pose[0] - START[0], dt, True)
        if self.start.state == "stopped":
            if self.braked_ns is None:
                self.braked_ns = now
                self.move_to(self.sensors.odometry[-1], (START[0] + x, START[1] + y, yaw))
            elif now - self.braked_ns >= BRAKE_HOLD_NS:
                self.enter("to_bumps")
        if not velocity:
            return 0., 0., self.start.state
        angular = np.clip(-2.5*yaw - 5.0*y, -.6, .6)
        return velocity, float(angular), "forwarding"

    def bumps_command(self, pose, now, wall, dt):
        x, y, yaw = pose
        if not self.correct_by_blocks and self.straight is not None:
            self.observe_lane(self.straight, (0., 0., 0.))
            if y > .65:
                zone_error = None
                if self.start.measured_entry_m is not None:
                    zone_error = self.start.measured_entry_m - BRAKING_ENTRY_M
                self.travel_factor = self.straight.factor(zone_error)
                self.straight = None  # one adjustment per lap, before the zigzag
                if self.travel_factor != 1.:
                    self.get_logger().info(f"Wheel travel factor by tapes: {self.travel_factor:.4f}")
                    pose = self.global_pose(self.sensors.odometry[-1])
                    x, y, yaw = pose
        # The zigzag ends at y = 1.6, but odometry that measures too little never gets there.
        if x <= .435 and y > 1.2 and abs(abs(yaw)-math.pi) <= .58:
            self.enter("to_roadworks")
            return 0., 0., "transition"
        reason = self.lane_problem(now, wall)
        if reason:
            self.lane_seen_ns = None
            self.lane_lost_s += dt
        else:
            self.lane_seen_ns = self.lane_seen_ns or now
            if now - self.lane_seen_ns >= LANE_IS_BACK_S * 1e9:
                self.lane_lost_s = 0.
        if self.by_odometry and not self.lane_lost_s:
            self.by_odometry = False
            self.get_logger().info("The lane is seen again")
        if not self.by_odometry and reason:
            self.pid.reset()
            if self.lane_lost_s < LANE_PATIENCE_S:
                return 0., 0., reason
            self.by_odometry = True
            self.follower.search_wider()
            self.get_logger().warning(f"No lane ({reason}): driving by odometry")
        if self.by_odometry:
            linear, angular, status = self.follow(pose, now)
            if status == "arrived":
                self.enter("to_roadworks")
                return 0., 0., "transition"
            return linear, angular, status
        linear, angular = self.pid.velocities(self.lane_seen.center, self.lane_seen.sample.stamp_ns)
        return linear, angular, "forwarding"

    def lane_problem(self, now, wall):
        """Why the camera cannot steer, or None.

        Single frames without a lane do not stop the robot: it goes by the last one that
        shows the lane until that is too old.
        """
        seen = None if self.lane_seen is None else self.lane_seen.sample
        reason = lane_stop_reason(seen, now, wall, LANE_MAX_AGE_NS, LANE_MAX_SILENCE_NS)
        if reason is None:
            return None
        return lane_stop_reason(
            self.lane_sample, now, wall, LANE_MAX_AGE_NS, LANE_MAX_SILENCE_NS) or reason

    def follow(self, pose, now):
        """Follow the path of the section; after a stop beside it, come back from farther away."""
        if self.waited("off_route", now) >= OFF_ROUTE_PATIENCE_S:
            self.follower.search_wider()
        return self.follower.command(pose)

    def find_first_block(self, now):
        scan = self.sensors.scan
        if scan.stamp == self.last_scan:
            return
        self.last_scan = scan.stamp
        waited = (now - self.entered_ns) / 1e9
        points = self.survey_points(ROADWORKS)
        # When the blocks are movable they describe the path, not our location on the map.
        # Give the scan time to settle if the first face is outside its normal window.
        direct = first_block_side(points, self.roadworks)
        fit = None if self.correct_by_blocks else fit_slalom(points, self.roadworks)
        side, how, path = direct, "", None
        if fit is not None and (direct == fit[0] or waited >= BLOCK_PATIENCE_S):
            side, path = fit
        elif waited >= BLOCK_PATIENCE_S:
            side, how = likely_block_side(points, self.roadworks), ", judged by all blocks"
        if side is None:
            side = direct
        if side is None:
            self.block_votes.clear()
        else:
            self.block_votes.append((side, path))
        measured = confirmed_path(self.block_votes)
        nominal = len(self.block_votes) == 3 and all(
            vote == (side, None) for vote in self.block_votes)
        if measured is not None:
            self.measured_slalom = True
            self.slalom = replace(measured, speed_mps=min(measured.speed_mps, self.slalom.speed_mps))
            self.get_logger().info(
                f"Slalom by lidar: first block {measured.first_block_m:.3f} m, "
                f"spacing {measured.block_spacing_m:.3f} m, exit {measured.finish_m:.3f} m")
        elif not nominal:
            if waited < BLOCK_GUESS_S:
                return
            # Either no block stands out, and nothing is near the path, or the scans disagree.
            side, how = side or self.guessed_side, ", a guess: the blocks were not recognised"
        self.first_block = side
        self.status("first_block", "left" if side == 1 else "right")
        if how:
            self.get_logger().warning(f"First block: {'left' if side == 1 else 'right'}{how}")

    def roadworks_command(self, pose, now):
        if self.first_block is None:
            self.find_first_block(now)
            return 0., 0., "waiting_first_block"
        x, y, yaw = section_pose(pose, ROADWORKS)
        if x >= self.slalom.finish_m:
            self.origin = self.origin_before_blocks or self.origin
            self.origin_before_blocks = None
            self.enter("to_parking")
            return 0., 0., "transition"
        if self.retreat_from is not None:
            raw = self.sensors.odometry[-1]
            if math.dist((raw.x, raw.y), (self.retreat_from.x, self.retreat_from.y)) < RETREAT_M:
                return (-RETREAT_MPS, steering(x, y, yaw, self.first_block, self.slalom,
                                               -RETREAT_MPS), "backing_up")
            self.try_again(x)
            return self.roadworks_command(pose, now)
        if self.waited("off_route", now) >= OFF_ROUTE_PATIENCE_S:
            self.blocks_reach_m = .40
        if not (-.30 <= x and abs(y) <= self.blocks_reach_m and abs(yaw) <= 1.2):
            return 0., 0., "off_route"
        return (self.slalom.speed_mps,
                steering(x, y, yaw, self.first_block, self.slalom), "forwarding")

    def try_again(self, progress):
        """After backing up: take the other path, and look at the first block again."""
        self.retreat_from, self.obstacle_ticks = None, 0
        if self.measured_slalom:
            # A shifted slalom must not revert to the simulator's path or move the map.
            self.slalom = replace(self.slalom, speed_mps=min(self.slalom.speed_mps, WIDE_AGAIN_MPS))
        elif self.slalom is self.roadworks:
            self.slalom = self.wide_slalom
            self.wide_slalom = replace(self.wide_slalom, speed_mps=WIDE_AGAIN_MPS)
        else:
            self.slalom = self.roadworks
        if not self.correct_by_blocks and not self.measured_slalom and self.origin_before_blocks is None:
            # The blocks do not tell the place on the track, but the way past them they do.
            self.origin_before_blocks = self.origin
        if progress < self.slalom.first_block_m:
            self.guessed_side = self.first_block if self.measured_slalom else -self.first_block
            self.first_block = None
            self.block_votes.clear()
            self.entered_ns = self.last_time

    def look_at_cells(self):
        scan, config = self.sensors.scan, self.parking.config
        if scan.stamp != self.last_scan:
            self.last_scan = scan.stamp
            points = self.survey_points(PARKING)
            self.parking.observe_lidar(lidar_occupied(points, config), lidar_votes(points, config))
        sample = self.observation()
        if sample is not None:
            image, frame_pose, _ = sample
            self.parking.observe_camera(camera_occupied(
                image, section_pose(frame_pose, PARKING), config, self.camera, self.marker_colors))

    def parking_command(self, pose, now):
        chosen = self.parking.free_cell
        if self.parking.stage == "selecting":
            self.look_at_cells()
        linear, angular = self.parking.command(section_pose(pose, PARKING), now)
        if self.parking.free_cell != chosen:
            cell = ("left", "right")[self.parking.free_cell]
            self.status("free_cell", cell)
            self.get_logger().info(f"Free cell: {cell}, chosen by {self.parking.chosen_by}")
        if self.parking.stage == "finished":
            self.enter("to_gate")
            return 0., 0., "transition"
        return linear, angular, "parking"

    def observe_lane(self, lane, anchor):
        """Pass the new lane middles from the camera on to the estimate of a straight section."""
        image = self.sensors.camera
        while self.lane_middles and image is not None:
            sample, center, row = self.lane_middles[0]
            if self.sensors.pose_is_due(sample.stamp_ns):
                return
            self.lane_middles.popleft()
            at_frame = self.sensors.nearest_pose(sample.stamp_ns)
            # The detector has taken the place of the camera beside the axis into account.
            on_the_axis = replace(self.camera, lateral_m=0.)
            point = on_the_axis.road_point(center, row, image.height / image.width)
            if at_frame is not None and point is not None:
                lane.observe(*point, section_pose(self.global_pose(at_frame), anchor))

    def gate_command(self, pose, now):
        here = section_pose(pose, GATE)
        stage = self.gate.stage
        if stage == "approach" or self.gate.watches_the_arm():
            if stage in ("approach", "waiting_gate"):
                self.observe_lane(self.gate.lane, GATE)
            sample = self.observation()
            if sample is not None:
                image, frame_pose, stamp = sample
                position = gate_position(image)
                self.status("barrier", position or "unknown")
                self.gate.observe(stop_line_distance(image, self.camera), position,
                                  section_pose(frame_pose, GATE)[0], stamp)
            if self.sensors.scan.stamp != self.last_scan:
                self.last_scan = self.sensors.scan.stamp
                self.gate.observe_arm(self.survey_points(GATE), self.last_scan)
        if self.waited("off_route", now) >= OFF_ROUTE_PATIENCE_S:
            self.gate.search_wider()
        linear, angular, status = self.gate.command(here, now)
        if stage == "waiting_gate" and self.gate.stage == "to_finish":
            self.get_logger().info(f"Driving on: {self.gate.released_by}")
        elif stage == "to_finish" and self.gate.stage == "backing_up":
            self.get_logger().warning("The arm is down again: back to the stop line")
        if self.gate.stage == "finished":
            self.enter("finished")
            self.switch.is_over = True  # the next enabled:=true begins a new lap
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
            linear, angular, status = self.follow(pose, now)
            if status == "arrived":
                self.enter(self.links[self.phase])
                return 0., 0., "transition"
            return linear, angular, status
        if self.phase == "bumps":
            return self.bumps_command(pose, now, wall, dt)
        if self.phase == "roadworks":
            return self.roadworks_command(pose, now)
        if self.phase == "parking":
            return self.parking_command(pose, now)
        if self.phase == "gate":
            return self.gate_command(pose, now)
        return 0., 0., "finished"

    def stage(self):
        detail = {"start": self.start.state, "parking": self.parking.stage, "gate": self.gate.stage}
        return f"{self.phase}/{detail[self.phase]}" if self.phase in detail else self.phase

    def points_around(self, raw):
        return to_local(self.sensors.scan.points, raw.x, raw.y, raw.yaw)

    def blocked(self, raw, linear, angular):
        """Whether something stands in the way of the command given at the odometry pose raw.

        After a while the robot tries to pass with a bare minimum of clearance, or backs out
        of the parking cell. It never does so at the start and before the barrier is behind it.
        If that is not enough between the roadworks blocks, it backs up and tries again.
        """
        points = self.points_around(raw)
        # The runtime limits the speed and the turn apart, so the robot may take another arc.
        arcs = {(linear, angular), (float(np.clip(linear, -RUNTIME_MPS, RUNTIME_MPS)),
                                    float(np.clip(angular, -RUNTIME_RPS, RUNTIME_RPS)))}
        near = any(obstacle_in_sweep(points, *arc) for arc in arcs)
        self.clear_ticks = 0 if near else self.clear_ticks + 1
        if self.clear_ticks >= CLEAR_TICKS:
            self.squeezing, self.obstacle_ticks = False, 0
            return False
        self.obstacle_ticks += 1
        if self.phase == "start" or self.phase == "gate" and not self.gate.is_past_the_arm():
            self.squeezing = False
            return near
        if self.obstacle_ticks > OBSTACLE_PATIENCE_TICKS and not self.squeezing:
            if self.phase == "parking" and self.parking.stage == "entering":
                self.get_logger().warning("The cell is not free: backing out")
                self.parking.leave_cell()
                self.obstacle_ticks = 0
                return True
            self.get_logger().warning("Passing an obstacle with the least clearance")
            self.squeezing = True
        if near and self.squeezing:
            near = any(in_the_way(points, *arc) for arc in arcs)
        if near and self.phase == "roadworks" and self.obstacle_ticks > RETREAT_TICKS:
            if self.retreat_from is None:
                self.get_logger().warning("Stuck at a block: backing up to try again")
                self.retreat_from, self.obstacle_ticks = raw, 0
            else:  # something is behind the robot too
                self.try_again(section_pose(self.global_pose(raw), ROADWORKS)[0])
        return near

    def tick(self):
        when = self.get_clock().now()
        now = when.nanoseconds
        wall = self.steady.now().nanoseconds
        dt = min(.10, max(0., (now - self.last_time) / 1e9))
        enabled = self.get_parameter("enabled").value
        was_over, ended = self.phase == "finished", self.switch.take_end()
        if ended:
            self.new_lap()
        # A request given after the finish is meant for the next start, unless it is called off.
        is_for_the_next = was_over and (enabled or not ended)
        if self.sent_off and not is_for_the_next and (
                ended or self.start.state not in ("waiting_green", "accelerating")):
            # The robot is on its way: the request must not send it off at the next start too.
            self.set_parameters([Parameter("start_without_signal", value=False)])
        if now < self.last_time - CLOCK_STEP_NS:
            self.time_fault = self.origin is not None
            self.sensors.clear()
            self.forget_lane()
        self.last_time = now
        # The camera is needed for the green light and for the lane over the bumps, where the
        # lane has checks of its own. Everywhere else a late frame does not stop the robot.
        ready = self.sensors.readiness(
            now, wall, camera=self.stage() == "start/waiting_green" and not self.sent_off)
        if self.time_fault:
            reason = "time_reset"
        elif not enabled:
            reason = "disabled"
        else:
            reason = ready

        linear = angular = 0.
        if reason:
            self.start.speed = 0.
            self.start.observe_signal("unknown", now)
            self.start.observe_zone(0., None)
            self.parking.observe(None, None)
            self.block_votes.clear()
        else:
            raw = self.sensors.odometry[-1]
            if self.origin is None or self.stage() == "start/waiting_green":
                # Until the start the robot may still be moved by hand into its place.
                self.origin = self.first_origin = raw
            self.correct_place(raw)
            pose = self.global_pose(raw)
            try:
                linear, angular, reason = self.command(pose, now, wall, dt)
            except (cv2.error, ValueError, ZeroDivisionError) as error:
                self.get_logger().error(f"Could not decide: {error}", throttle_duration_sec=2.0)
                reason = "invalid_observation"
                self.start.speed = 0.
            here = self.sensors.pose_now(now)
            if not self.sensors.shows_the_way(linear, angular):
                linear = angular = 0.
                reason = "blind_behind"
            elif (linear or angular) and self.blocked(here, linear, angular):
                if linear < 0 and self.retreat_from is not None and not in_the_way(
                        self.points_around(here), linear, 0.):
                    angular = 0.  # beside the corner of a block only the turn is in the way
                else:
                    linear = angular = 0.
                    reason = "obstacle_in_sweep"
                    self.start.hold(pose[0] - START[0])
        if reason != self.waiting_for:
            self.waiting_for, self.waiting_since_ns = reason, now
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
