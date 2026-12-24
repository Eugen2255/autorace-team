"""Timestamped camera, lidar and odometry observations for section controllers."""

from collections import deque
from dataclasses import dataclass, replace
import math

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from .camera_guard import picture_fault
from .roadworks import laser_points, to_local
from .scan_guard import MAX_BLIND_ARC_RAD, blind_ahead_and_behind
from .watchdog import LaneSample, is_late_stamp, lane_stop_reason, usable_orientation


CAMERA_MAX_AGE_NS, CAMERA_MAX_SILENCE_NS = 400_000_000, 700_000_000
SCAN_MAX_AGE_NS = 400_000_000
ODOMETRY_MAX_AGE_NS = 350_000_000
ODOMETRY_LATE_NS = 300_000_000  # with more there are ticks without a fresh pose
POSE_LEAD_NS = 40_000_000  # a sample may be ahead of its pose by one odometry period
ODOMETRY_LAG_NS = 2_000_000_000  # stamps that stay old for so long will not recover
MOTION_SPAN_NS = 100_000_000  # the motion is measured over at least so long


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def imu_heading(msg):
    """Yaw of an IMU message, or None when it carries no usable orientation.

    Stock ArduPilot labels its IMU message base_link_ned and stores the quaternion as
    w, x, y, z in the fields x, y, z, w. yaw_of() reads 0 from it at any heading, so
    such a message must not steer the robot.
    """
    if (msg.orientation_covariance[0] < 0 or msg.header.frame_id.endswith("_ned")
            or not usable_orientation(msg.orientation)):
        return None
    return yaw_of(msg.orientation)


@dataclass(frozen=True)
class PlanarPose:
    stamp: int
    received: int
    x: float
    y: float
    yaw: float

    def relative_to(self, origin):
        x, y = to_local(np.array([self.x, self.y]), origin.x, origin.y, origin.yaw)
        return x, y, math.remainder(self.yaw - origin.yaw, math.tau)


def from_base(points, pose):
    """Points in base_link, moved to the frame in which this pose of the robot is given."""
    return to_local(points, 0., 0., -pose.yaw) + (pose.x, pose.y)


@dataclass(frozen=True)
class LaserObservation:
    stamp: int
    received: int
    points: np.ndarray | None
    sees_behind: bool = True


# Wheel odometry that moves farther between two samples than the robot can drive
# (0.40 m/s limit) has jumped, e.g. a restarted odometry source. Such a step is
# not travel: the fused pose is kept and integration resumes from the new sample.
# The runtime stops the robot when the odometry is silent, so a longer gap brings no more
# travel. Only if the link to the autopilot is lost, the robot keeps its last command until
# the autopilot's own time limit of 3 s, however long the link stays away after that.
MAX_WHEEL_SPEED_MPS = .60
MAX_TURN_RPS = 1.5
MAX_WHEEL_GAP_S = .30
LOST_LINK_S, LOST_LINK_MPS, LOST_LINK_RPS = 3.5, .30, .80
LOST_LINK_M, LOST_LINK_RAD = .50, 1.  # a longer step ends the runtime itself
WHEEL_JUMP_MARGIN_M = .02
WHEEL_JUMP_MARGIN_RAD = .10


def is_jump(last, raw):
    step = math.hypot(raw.x - last.x, raw.y - last.y)
    turn = abs(math.remainder(raw.yaw - last.yaw, math.tau))
    if max(abs(raw.x), abs(raw.y), abs(raw.yaw)) < 1e-9:  # a restarted source begins at zero
        return max(step, turn) > 1e-9
    gap = max((raw.stamp - last.stamp) / 1e9, 0.)
    driving, unlinked = min(gap, MAX_WHEEL_GAP_S), min(gap, LOST_LINK_S)
    return (step > max(MAX_WHEEL_SPEED_MPS * driving,
                       min(LOST_LINK_MPS * unlinked, LOST_LINK_M)) + WHEEL_JUMP_MARGIN_M
            or turn > max(MAX_TURN_RPS * driving,
                          min(LOST_LINK_RPS * unlinked, LOST_LINK_RAD)) + WHEEL_JUMP_MARGIN_RAD)


class AnchoredOdometry:
    """Follow /odom with its own heading; after a jump, go on from the pose before it."""

    def __init__(self):
        self.raw = self.fused = self.anchor = None
        self.jumps = 0

    def update(self, raw):
        if self.raw is None:
            self.anchor = raw, raw
        elif is_jump(self.raw, raw):
            self.jumps += 1
            self.anchor = raw, self.fused
        source, start = self.anchor
        x, y, yaw = raw.relative_to(source)
        cosine, sine = math.cos(start.yaw), math.sin(start.yaw)
        self.raw = raw
        self.fused = PlanarPose(
            raw.stamp, raw.received, start.x + cosine*x - sine*y, start.y + sine*x + cosine*y,
            math.remainder(start.yaw + yaw, math.tau))
        return self.fused


class HeadingOdometry:
    """Integrate signed wheel travel along the independently measured IMU heading."""

    def __init__(self):
        self.raw = self.fused = None
        self.jumps = 0

    def update(self, raw, heading):
        if self.raw is None:
            x, y = raw.x, raw.y
        elif is_jump(self.raw, raw):
            self.jumps += 1
            x, y = self.fused.x, self.fused.y
        else:
            raw_mid = self.raw.yaw + math.remainder(raw.yaw - self.raw.yaw, math.tau) / 2
            heading_mid = self.fused.yaw + math.remainder(heading - self.fused.yaw, math.tau) / 2
            travelled = ((raw.x - self.raw.x) * math.cos(raw_mid)
                         + (raw.y - self.raw.y) * math.sin(raw_mid))
            x = self.fused.x + travelled * math.cos(heading_mid)
            y = self.fused.y + travelled * math.sin(heading_mid)
        self.raw = raw
        self.fused = PlanarPose(raw.stamp, raw.received, x, y, heading)
        return self.fused


class SectionSensors:
    def __init__(self, node, steady, use_imu_heading=False):
        self.steady = steady
        self.use_imu_heading = use_imu_heading
        self.logger = node.get_logger()
        self.clock = node.get_clock()
        self.clear()
        self.tf = Buffer(node=node)
        self.listener = TransformListener(self.tf, node)
        node.create_subscription(Image, "/camera/image_raw", self.on_image, qos_profile_sensor_data)
        node.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        node.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        if use_imu_heading:
            node.create_subscription(Imu, "/imu", self.on_imu, qos_profile_sensor_data)

    def clear(self):
        self.camera = self.frame = None  # the last good picture and when it was taken
        self.camera_fault = None  # what is wrong with the newest picture
        self.scan = None
        self.lidar_at = 0., 0.  # in base_link
        self.imu = deque(maxlen=64)
        self.odometry = deque(maxlen=32)
        # Pictures and scans that may be newer than the odometry: on the robot it comes late.
        self.pictures = deque(maxlen=24)  # more than CAMERA_MAX_AGE_NS at 30 frames a second
        self.late_scans = deque(maxlen=8)  # stamps and what base_points() returns
        self.fresh_odometry_ns = None  # when /odom had a fresh stamp for the last time
        self.track = HeadingOdometry() if self.use_imu_heading else AnchoredOdometry()

    def ros_now(self):
        return self.clock.now().nanoseconds

    def on_image(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        latest = None if self.frame is None else self.frame.stamp_ns
        if is_late_stamp(stamp, latest, self.ros_now()):
            return
        self.camera_fault = picture_fault(msg)
        if self.camera_fault is None:
            self.camera = msg
            self.frame = LaneSample(stamp, self.steady.now().nanoseconds, True)
            self.pictures.append((stamp, msg))

    def picture(self, after, now):
        """The newest fresh picture taken later than the given stamp, whose pose is known.

        Return its stamp, message and pose, or None.
        """
        for stamp, msg in reversed(self.pictures):
            if stamp <= after or now - stamp > CAMERA_MAX_AGE_NS:
                return None
            pose = self.nearest_pose(stamp)
            if pose is not None:
                return stamp, msg, pose
        return None

    def on_imu(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        heading = imu_heading(msg)
        if stamp <= 0 or heading is None:
            self.imu.clear()
            self.logger.warning(
                f"IMU in frame {msg.header.frame_id!r} gives no usable heading; "
                "use_imu_heading:=false takes it from /odom", throttle_duration_sec=5.0)
            return
        if not is_late_stamp(stamp, self.imu[-1][0] if self.imu else None, self.ros_now()):
            self.imu.append((stamp, heading))

    def on_odom(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        latest = self.odometry[-1].stamp if self.odometry else None
        if stamp <= 0 or is_late_stamp(stamp, latest, self.ros_now()):
            return
        self.check_lag(stamp)
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not (math.isfinite(p.x) and math.isfinite(p.y) and usable_orientation(q)):
            self.odometry.clear()
            return
        pose = PlanarPose(stamp, self.steady.now().nanoseconds, p.x, p.y, yaw_of(q))
        jumps = self.track.jumps
        if self.use_imu_heading:
            if not self.imu:
                return
            imu_stamp, heading = min(self.imu, key=lambda value: abs(value[0] - stamp))
            if abs(imu_stamp - stamp) > 120_000_000:
                return
            pose = self.track.update(pose, heading)
        else:
            pose = self.track.update(pose)
        if self.track.jumps != jumps:
            self.logger.warning(
                f"Wheel odometry jumped to ({p.x:.3f}, {p.y:.3f}); keeping the fused pose")
        self.odometry.append(pose)
        while self.late_scans and self.place_scan(*self.late_scans[0]):
            self.late_scans.popleft()

    def check_lag(self, stamp):
        """The runtime keeps its first offset between the clocks: a step of the clock stays."""
        age, wall = self.ros_now() - stamp, self.steady.now().nanoseconds
        if age <= ODOMETRY_LATE_NS or self.fresh_odometry_ns is None:
            self.fresh_odometry_ns = wall
        elif wall - self.fresh_odometry_ns >= ODOMETRY_LAG_NS:
            self.logger.warning(
                f"/odom comes regularly, but its stamps are {age / 1e9:.2f} s old: "
                "restart robocar_runtime", throttle_duration_sec=5.0)

    def pose_is_due(self, stamp):
        """Whether the odometry has not come to this moment yet: a better pose will follow."""
        return not self.odometry or stamp - self.odometry[-1].stamp > POSE_LEAD_NS

    def pose_now(self, now):
        """The last pose moved on by the motion measured before it: /odom comes late."""
        last = self.odometry[-1]
        for before in reversed(self.odometry):
            span = last.stamp - before.stamp
            if span >= MOTION_SPAN_NS:
                break
        else:
            return last
        if span > 3 * MOTION_SPAN_NS:
            return last
        share = min(max(now - last.stamp, 0), ODOMETRY_MAX_AGE_NS) / span
        turn = share * math.remainder(last.yaw - before.yaw, math.tau)
        travel = share * ((last.x - before.x) * math.cos(last.yaw)
                          + (last.y - before.y) * math.sin(last.yaw))
        heading = last.yaw + turn / 2
        return replace(last, x=last.x + travel * math.cos(heading),
                       y=last.y + travel * math.sin(heading), yaw=last.yaw + turn)

    def nearest_pose(self, stamp):
        if self.pose_is_due(stamp):
            return None
        pose = min(self.odometry, key=lambda value: abs(value.stamp - stamp))
        return pose if abs(pose.stamp - stamp) <= 120_000_000 else None

    def pose_at(self, stamp):
        """The pose at this moment: between the two around it, or a little after the last one."""
        def nearest(poses, default=None):
            return min(poses, key=lambda pose: abs(pose.stamp - stamp), default=default)

        after = nearest(pose for pose in self.odometry if pose.stamp > stamp)
        if after is None:
            return self.pose_now(stamp)
        before = nearest((pose for pose in self.odometry if pose.stamp <= stamp), after)
        share = (stamp - before.stamp) / max(after.stamp - before.stamp, 1)
        return replace(after, x=before.x + share * (after.x - before.x),
                       y=before.y + share * (after.y - before.y),
                       yaw=before.yaw + share * math.remainder(after.yaw - before.yaw, math.tau))

    def on_scan(self, msg):
        stamp, now = stamp_ns(msg.header.stamp), self.ros_now()
        latest = None if self.scan is None else self.scan.stamp
        if self.late_scans:
            latest = self.late_scans[-1][0]
        if stamp <= 0 or is_late_stamp(stamp, latest, now):
            return
        base = None if stamp > now + POSE_LEAD_NS else self.base_points(msg)
        if base is None:  # it shows nothing: the robot must not go by the scan before it
            self.late_scans.clear()
            self.scan = LaserObservation(stamp, self.steady.now().nanoseconds, None)
        elif self.late_scans or not self.place_scan(stamp, *base):
            # /odom is late. The sections go by the previous scan until its own age limit: a stop
            # here would end the runtime's control session. points_around() has this one already.
            self.late_scans.append((stamp, *base))

    def base_points(self, msg):
        """The points of a scan in base_link and whether it shows what is behind the robot.

        Return None if it cannot clear the way ahead: whatever the robot does, it decides by
        what the lidar sees there.
        """
        try:
            mount = self.tf.lookup_transform("base_link", msg.header.frame_id, Time()).transform
        except TransformException:
            return None
        self.lidar_at = mount.translation.x, mount.translation.y
        yaw = yaw_of(mount.rotation)
        points = laser_points(msg, *self.lidar_at, yaw)
        if points is None:
            return None
        ahead, behind = blind_ahead_and_behind(msg, yaw)
        return None if ahead > MAX_BLIND_ARC_RAD else (points, behind <= MAX_BLIND_ARC_RAD)

    def place_scan(self, stamp, base, sees_behind):
        """Place the scan by the odometry; return False if its pose is not known yet.

        A scan is never left out: the robot would go by the one before it, which may not show an
        obstacle yet. By the nearest pose alone it would seem up to 4 cm farther at 0.30 m/s.
        """
        if self.pose_is_due(stamp):
            return False
        self.scan = LaserObservation(
            stamp, self.steady.now().nanoseconds, from_base(base, self.pose_at(stamp)), sees_behind)
        return True

    def points_around(self, pose):
        """What the newest scan shows, seen by a robot in this pose.

        An obstacle must not wait for the odometry: a scan that has no measured pose yet is placed
        by the motion measured last.
        """
        points = self.scan.points
        if self.late_scans:
            stamp, base, _ = self.late_scans[-1]
            points = from_base(base, self.pose_now(stamp))
        return to_local(points, pose.x, pose.y, pose.yaw)

    def shows_the_way(self, linear, angular):
        """Whether the newest scan shows where this command moves the robot.

        A scan that does not show the way ahead is never ready. The view behind counts only when
        the robot backs up, or turns on the spot and its tail swings.
        """
        sees_behind = self.late_scans[-1][2] if self.late_scans else self.scan.sees_behind
        return linear > 0 or not (linear or angular) or sees_behind

    def camera_problem(self, now, wall):
        """Why there is no picture to drive by, or None.

        One bad picture is no reason yet: the last good one counts until it is too old.
        """
        reason = lane_stop_reason(
            self.frame, now, wall, CAMERA_MAX_AGE_NS, CAMERA_MAX_SILENCE_NS)
        return reason and (self.camera_fault or reason)

    def readiness(self, now, wall):
        """Why the robot must not drive now, or None."""
        reason = self.camera_problem(now, wall)
        if reason:
            return reason
        if self.scan is None or self.scan.points is None:
            return "scan_unavailable"
        if not (0 <= now - self.scan.stamp <= SCAN_MAX_AGE_NS
                and wall - self.scan.received <= 550_000_000):
            return "stale_scan"
        if not self.odometry:
            return "odometry_unavailable"
        pose = self.odometry[-1]
        if not (0 <= now - pose.stamp <= ODOMETRY_MAX_AGE_NS
                and wall - pose.received <= 500_000_000):
            return "stale_odometry"
        return None
