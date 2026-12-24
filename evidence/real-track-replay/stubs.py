"""Minimal message containers for lap_model in an isolated, ROS-free Python process.

No transport, callbacks, service clients or hardware interfaces. The model supplies
its own sensor samples and clock, and collects commands in a unittest.mock.Mock.
"""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as Record


class Time:
    def __init__(self, *, seconds=0, nanoseconds=0):
        self.nanoseconds = int(1e9 * seconds) + nanoseconds

    def to_msg(self):
        sec, ns = divmod(self.nanoseconds, 10**9)
        return Record(sec=sec, nanosec=ns)


class Parameter:
    def __init__(self, name, *, value):
        self.name, self.value = name, value


def vector():
    return Record(x=0., y=0., z=0.)


class Twist:
    def __init__(self):
        self.linear, self.angular = vector(), vector()


class PointStamped:
    def __init__(self):
        self.header, self.point = Record(stamp=Time().to_msg()), vector()


class TwistStamped:
    def __init__(self):
        self.header, self.twist = Record(stamp=Time().to_msg()), Twist()


def install():
    if 'rclpy' in sys.modules:
        raise RuntimeError('Run the offline model in a fresh Python process.')

    def module(name, **members):
        submodule = ModuleType(name)
        vars(submodule).update(members)
        sys.modules[name] = submodule
        if '.' in name:
            parent, child = name.split('.')
            setattr(sys.modules.setdefault(parent, ModuleType(parent)), child, submodule)

    root = Path(__file__).resolve().parents[2]
    paths = {'robot_bringup': root.parent / 'my_robot' / 'robot_bringup',
             'autorace_lane': root / 'autorace_lane'}
    module('ament_index_python.packages', get_package_share_directory=paths.__getitem__)
    module('cv_bridge', CvBridge=object, CvBridgeError=RuntimeError)
    module('geometry_msgs.msg', PointStamped=PointStamped, Twist=Twist, TwistStamped=TwistStamped)
    module('nav_msgs.msg', Odometry=object)
    module('rclpy.clock', Clock=object, ClockType=object)
    module('rclpy.executors', ExternalShutdownException=RuntimeError)
    module('rclpy.node', Node=object)
    module('rclpy.parameter', Parameter=Parameter)
    module('rclpy.qos', DurabilityPolicy=Record(TRANSIENT_LOCAL=1), QoSProfile=Record,
           qos_profile_sensor_data=None)
    module('rclpy.time', Time=Time)
    module('rcl_interfaces.msg', ParameterDescriptor=Record, SetParametersResult=Record)
    module('sensor_msgs.msg', Image=object, Imu=object, LaserScan=object)
    module('std_msgs.msg', String=Record, Bool=Record)
    module('tf2_ros', Buffer=object, TransformException=RuntimeError, TransformListener=object)
