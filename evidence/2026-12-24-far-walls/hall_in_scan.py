"""Put the hall that the robot has recorded around the track of the simulator.

    python3 hall_in_scan.py --hall=../2026-12-24-floor-drive/data/compass-off.npz --turn=90

The room of make_world.py has walls that every ray reaches. Here a ray that meets them gets what
the lidar of the robot measured in the same direction of the hall: the distance of a wall, or NaN
where no echo came back. What stood nearer than 3 m there is moved to 3 m, because the simulated
robot drives about.
Reads /scan and /odom, publishes /scan_with_gap and at the end prints what the scans were like.
"""

import argparse
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from autorace_lane.scan_guard import blind_ahead_and_behind
from autorace_lane.section_sensors import yaw_of


LIDAR_X, LIDAR_YAW = -.13, math.pi  # of the simulated lidar
START = -1.42, -1.74  # the zero of the odometry
TRACK_X, TRACK_Y = 3.1, 2.9  # what stands farther from the middle is a wall of the room
STILL_S = 9.  # so long at the start of the recording nobody touched the robot
WALLS_M = 3.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hall", required=True, help="a recording of floor_drive.py")
    parser.add_argument("--turn", type=float, default=0., help="of the hall, degrees")
    args, _ = parser.parse_known_args()
    data = np.load(args.hall)
    still = data["scan_t"] < data["scan_t"][0] + STILL_S
    hall, angles = data["ranges_mm"][still] / 1000., data["angles"][still]
    hall = np.where(hall > 0, np.maximum(hall, WALLS_M), np.nan)
    rclpy.init()
    node = rclpy.create_node("hall_in_scan")
    pub = node.create_publisher(LaserScan, "/scan_with_gap", qos_profile_sensor_data)
    place, seen = [], []

    def move(odometry):
        pose = odometry.pose.pose
        place[:] = pose.position.x + START[0], pose.position.y + START[1], yaw_of(pose.orientation)

    def fill(scan):
        if not place:
            return
        x, y, yaw = place
        number = len(seen) % len(hall)
        first, step = angles[number]
        ranges = np.array(scan.ranges)
        towards = scan.angle_min + scan.angle_increment * np.arange(len(ranges)) + LIDAR_YAW + yaw
        far = ((abs(x + LIDAR_X * math.cos(yaw) + ranges * np.cos(towards)) > TRACK_X)
               | (abs(y + LIDAR_X * math.sin(yaw) + ranges * np.sin(towards)) > TRACK_Y))
        ray = np.remainder(towards - math.radians(args.turn) - first, math.tau) / step
        ray = np.remainder(np.rint(ray).astype(int), round(math.tau / step))
        ranges = np.where(far, hall[number, ray], ranges)
        scan.ranges, scan.range_min, scan.range_max = ranges.tolist(), .02, 25.
        pub.publish(scan)
        seen.append((np.isfinite(ranges).mean(), *blind_ahead_and_behind(scan, LIDAR_YAW)))

    node.create_subscription(Odometry, "/odom", move, qos_profile_sensor_data)
    node.create_subscription(LaserScan, "/scan", fill, qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if seen:
            share, *gaps = np.array(seen).T
            gaps = np.degrees(gaps)
            print(f"hall: {len(seen)} scans, rays with an echo {share.min():.0%} to "
                  f"{share.max():.0%}, widest gap ahead {gaps[0].max():.0f}, behind "
                  f"{gaps[1].max():.0f} degrees, wider than 10 ahead in "
                  f"{(gaps[0] > 10).mean():.0%} of the scans", flush=True)


if __name__ == "__main__":
    main()
