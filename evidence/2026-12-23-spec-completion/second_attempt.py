"""Second attempt without a restart: the lap is interrupted, the robot is put back to the start.

The world of spec_lap.launch.py must be running. The first attempt is stopped in the middle of
the bumps by the Safety button. The robot is carried to the start line and Safety is released:
it must stay where it is, although the light is still green. Then the light turns red and the
robot is enabled again: it must wait for a new green and begin the lap from the start.
"""

import json
import math
import subprocess
import sys
import time

from nav_msgs.msg import Odometry
from rcl_interfaces.srv import SetParameters
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import SetBool


rclpy.init()
node = rclpy.create_node("second_attempt")
stages, travelled, last = [], 0., None


def on_odometry(msg):
    global travelled, last
    p = msg.pose.pose.position
    if last is not None:
        travelled += min(.05, math.hypot(p.x - last[0], p.y - last[1]))
    last = p.x, p.y


node.create_subscription(String, "/autorace_lap/stage", lambda msg: stages.append(msg.data),
                         QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
node.create_subscription(Odometry, "/odom", on_odometry, qos_profile_sensor_data)
client = node.create_client(SetParameters, "/autorace_lap/set_parameters")
button = node.create_client(SetBool, "/pixhawk/safety")


def spin(seconds, until=lambda: False):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not until():
        rclpy.spin_once(node, timeout_sec=.05)
    return until()


def enable(value):
    assert client.wait_for_service(15.)
    request = SetParameters.Request()
    request.parameters = [Parameter("enabled", value=value).to_parameter_msg()]
    future = client.call_async(request)
    assert spin(5., future.done)
    return future.result().results[0].successful


def safety(pressed):
    assert button.wait_for_service(15.)
    assert spin(5., button.call_async(SetBool.Request(data=pressed)).done)


def light(color):
    subprocess.run(["ros2", "run", "referee_console", "sim_track_control", "light", color], check=True)


report = {}
light("red")
assert enable(True)
spin(2.)
light("green")
assert spin(90., lambda: stages[-1] == "bumps"), stages
spin(4.)
safety(True)
spin(1.5)
report["stage_after_safety"] = stages[-1]
report["enabled_with_safety_on"] = enable(True)
subprocess.run([
    "gz", "service", "-s", "/world/autorace_2026/set_pose", "--reqtype", "gz.msgs.Pose",
    "--reptype", "gz.msgs.Boolean", "--timeout", "6500", "--req",
    'name: "robocar", position: {x: -1.42, y: -1.74, z: 0.043}, orientation: {w: 1}'], check=True)
spin(2.)
before = travelled
safety(False)
spin(8.)
report["driven_after_the_release_m"] = round(travelled - before, 3)
light("red")
before = travelled
assert enable(True)
spin(8.)
report["driven_on_red_m"] = round(travelled - before, 3)
report["stage_on_red"] = stages[-1]
light("green")
report["second_lap_reaches_the_bumps"] = spin(90., lambda: stages[-1] == "bumps")
report["stages"] = stages
enable(False)
spin(1.)
print(json.dumps(report, ensure_ascii=False, indent=1))
good = (report["stage_after_safety"] == report["stage_on_red"] == "start/waiting_green"
        and not report["enabled_with_safety_on"] and report["driven_after_the_release_m"] < .005
        and report["driven_on_red_m"] < .005 and report["second_lap_reaches_the_bumps"])
rclpy.shutdown()
sys.exit(not good)
