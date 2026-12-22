"""Republish /odom as /odom_spoiled with the errors of a real robot.

The travel is taken along the IMU heading, as the autopilot's filter does it. Then the distance
and the turns are scaled, and the heading drifts for as long as the robot drives.
"""

import argparse
import copy
import math

from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from autorace_lane.section_sensors import HeadingOdometry, PlanarPose, stamp_ns, yaw_of


DRIVING_S = 150.  # about as long as the robot moves during one lap


class SpoilOdometry(Node):
    def __init__(self, scale, turn, drift_deg):
        super().__init__("spoil_odometry")
        self.scale, self.turn = scale, turn
        self.drift = math.radians(drift_deg) / (DRIVING_S * 1e9)
        self.exact = HeadingOdometry()
        self.heading = self.last = self.pose = None
        self.pub = self.create_publisher(Odometry, "/odom_spoiled", 10)
        self.create_subscription(Imu, "/imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)

    def on_imu(self, msg):
        self.heading = yaw_of(msg.orientation)

    def on_odom(self, msg):
        if self.heading is None:
            return
        p = msg.pose.pose.position
        raw = PlanarPose(stamp_ns(msg.header.stamp), 0, p.x, p.y, yaw_of(msg.pose.pose.orientation))
        now = self.exact.update(raw, self.heading)
        if self.last is None:
            self.pose = now.x, now.y, now.yaw
        else:
            dx, dy = now.x - self.last.x, now.y - self.last.y
            travel = math.copysign(math.hypot(dx, dy), dx*math.cos(now.yaw) + dy*math.sin(now.yaw))
            turn = (1 + self.turn) * math.remainder(now.yaw - self.last.yaw, math.tau)
            if abs(travel) > 1e-4:
                turn += self.drift * (now.stamp - self.last.stamp)
            x, y, yaw = self.pose
            travel *= 1 + self.scale
            self.pose = (x + travel*math.cos(yaw + turn/2), y + travel*math.sin(yaw + turn/2),
                         yaw + turn)
        self.last = now
        x, y, yaw = map(float, self.pose)
        out = copy.deepcopy(msg)
        out.pose.pose.position.x, out.pose.pose.position.y = x, y
        q = out.pose.pose.orientation
        q.x, q.y, q.z, q.w = 0., 0., math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub.publish(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=0., help="error of the distance, fraction")
    parser.add_argument("--turn", type=float, default=0., help="error of the turns, fraction")
    parser.add_argument("--drift", type=float, default=0., help="heading drift, degrees per lap")
    args = parser.parse_args()
    rclpy.init()
    node = SpoilOdometry(args.scale, args.turn, args.drift)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
