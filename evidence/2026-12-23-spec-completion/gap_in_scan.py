"""Give the lidar of the simulator a blind arc like the one of the robot's lidar.

    python3 gap_in_scan.py --gap=23 --towards=-115

Reads /scan, puts NaN into the rays of the arc and publishes /scan_with_gap. The direction is
counted from the front of the robot, to the left is positive.
"""

import argparse
import math

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


LIDAR_YAW = math.pi  # the lidar is mounted backwards, on the robot and in the simulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap", type=float, required=True, help="degrees")
    parser.add_argument("--towards", type=float, default=-115., help="degrees")
    args, _ = parser.parse_known_args()
    rclpy.init()
    node = rclpy.create_node("gap_in_scan")
    pub = node.create_publisher(LaserScan, "/scan_with_gap", qos_profile_sensor_data)

    def spoil(scan):
        ranges = np.array(scan.ranges, dtype=np.float32)
        away = (scan.angle_min + scan.angle_increment * np.arange(len(ranges)) + LIDAR_YAW
                - math.radians(args.towards))
        away = np.remainder(away + math.pi, math.tau) - math.pi
        ranges[abs(away) < math.radians(args.gap) / 2] = math.nan
        scan.ranges = ranges.tolist()
        pub.publish(scan)

    node.create_subscription(LaserScan, "/scan", spoil, qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
