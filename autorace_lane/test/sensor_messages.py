"""Messages of the robot's sensors and a SectionSensors without ROS behind it, for the tests."""

import array
import math
from unittest.mock import Mock

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
from rclpy.time import Time
from sensor_msgs.msg import Image

from autorace_lane.section_sensors import SectionSensors


def sensors_without_ros(clock, use_imu_heading=False):
    """Sensors that get their messages from the test; the lidar looks straight ahead."""
    sensors = SectionSensors.__new__(SectionSensors)
    sensors.use_imu_heading = use_imu_heading
    sensors.steady = sensors.clock = clock
    sensors.logger = Mock()
    sensors.clear()
    mount = TransformStamped()
    mount.transform.rotation.w = 1.
    sensors.tf = Mock(lookup_transform=Mock(return_value=mount))
    return sensors


def stamped(msg, stamp):
    msg.header.stamp = Time(nanoseconds=stamp).to_msg()
    return msg


def odometry(stamp, x, y, yaw):
    msg = stamped(Odometry(), stamp)
    msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return msg


def picture(stamp=0, covered=False, width=80, height=60):
    """Tiles with sharp edges; through a covered lens only a dark blur is seen."""
    rows, columns = np.indices((height, width))
    grey = 40 + 160 * ((rows // 10 + columns // 10) % 2)
    if covered:
        grey = 20 + 60 * columns // width
    data = np.repeat(grey.astype(np.uint8)[..., None], 3, axis=2)
    return stamped(Image(width=width, height=height, step=3 * width, encoding="rgb8",
                         data=array.array("B", data.tobytes())), stamp)
