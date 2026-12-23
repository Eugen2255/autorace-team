"""A lidar scan with a gap, for the tests."""

import math

from sensor_msgs.msg import LaserScan


def scan_with_gap(towards_deg, width_deg, laser_yaw=math.pi, no_return=math.nan, rays=720):
    """See a wall 2 m away all around except for a gap in a direction given from the robot.

    The lidar of the robot is mounted backwards and marks a ray without a return with NaN.
    """
    step = math.tau / rays
    centre = math.radians(towards_deg) - laser_yaw
    ranges = [no_return if abs(math.remainder(-math.pi + i * step - centre, math.tau))
              < math.radians(width_deg) / 2 else 2. for i in range(rays)]
    return LaserScan(angle_min=-math.pi, angle_increment=step, range_min=.02, range_max=25.,
                     ranges=ranges)
