"""Let the camera of the simulator fail in every part of a lap and measure how the robot stops.

    python3 camera_fault.py OUT.json

The controller takes its pictures from /camera/with_faults, where a bridge of their own brings
them. When the camera is "off", the bridge stands still, and the pictures of that time arrive all
at once afterwards. When it is "covered", dark pictures with noise come instead. spec_lap.launch.py
starts this script with camera_fault:=true.
"""

import argparse
import json
import math
from pathlib import Path
import signal
import subprocess

from ament_index_python.packages import get_package_prefix
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String


TOPIC = "/camera/with_faults"
FAULT_S = 3.
FAULTS = [  # the stage, how many seconds after its beginning, what happens to the camera
    ("start/accelerating", 4., "off"),
    ("to_bumps", 3., "covered"),
    ("bumps", 8., "off"),
    ("roadworks", 6., "covered"),
    ("to_parking", 5., "off"),
    ("parking/approach_cell", 3., "covered"),
    ("parking/reversing", 2., "off"),
    ("to_gate", 5., "covered"),
    ("gate/to_finish", 5., "off"),
]
MOVES = .01  # m/s or rad/s


class CameraFault:
    def __init__(self, node, out):
        self.node, self.out = node, out
        self.bridge = subprocess.Popen([
            f"{get_package_prefix('ros_gz_bridge')}/lib/ros_gz_bridge/parameter_bridge",
            "/robocar/rgb@sensor_msgs/msg/Image[gz.msgs.Image",
            "--ros-args", "-r", f"/robocar/rgb:={TOPIC}"])
        self.noise = np.random.default_rng(1).integers(0, 12, (480, 640, 3), np.uint8)
        self.pictures = node.create_publisher(Image, TOPIC, qos_profile_sensor_data)
        self.left, self.done = list(FAULTS), []
        self.entered = {}  # when each stage began
        self.fault = self.began = self.ended = None
        self.place = self.speed = None
        latched = QoSProfile(depth=5, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, "/autorace_lap/stage", self.on_stage, latched)
        node.create_subscription(String, "/autorace_lap/status", self.on_status, latched)
        node.create_subscription(Odometry, "/odom", self.on_odometry, qos_profile_sensor_data)
        node.create_timer(1 / 15, self.on_tick)

    def now(self):
        return self.node.get_clock().now().nanoseconds / 1e9

    def on_stage(self, msg):
        self.stage = msg.data
        self.entered[msg.data] = self.now()

    def on_status(self, msg):
        if self.fault:
            self.fault["status"].append([round(self.now() - self.began, 2), msg.data])

    def on_odometry(self, msg):
        """Measure the way driven without pictures and the time until the robot stands or drives."""
        place = msg.pose.pose.position.x, msg.pose.pose.position.y
        way = 0. if self.place is None else math.dist(place, self.place)
        self.place, self.speed = place, msg.twist.twist.linear.x
        moves = max(abs(self.speed), abs(msg.twist.twist.angular.z)) > MOVES
        if not self.fault:
            return
        now = self.now()
        if self.ended is None:
            self.fault["way_cm"] += 100 * way
            if moves:
                self.fault["stood_after_s"] = None
            elif self.fault["stood_after_s"] is None:
                self.fault["stood_after_s"] = round(now - self.began, 2)
        elif moves or now - self.ended > 10.:
            self.fault["drove_on_after_s"] = round(now - self.ended, 2)
            self.fault["way_cm"] = round(self.fault["way_cm"], 1)
            self.done.append(self.fault)
            self.fault = self.ended = None
            self.out.write_text(json.dumps(self.done, indent=1))

    def on_tick(self):
        now = self.now()
        if self.fault is None:
            if self.left and self.speed is not None:
                stage, after, kind = self.left[0]
                if stage in self.entered and now - self.entered[stage] >= after:
                    self.left.pop(0)
                    if self.stage == stage:
                        self.begin(stage, kind, now)
        elif self.ended is None and now - self.began >= FAULT_S:
            self.bridge.send_signal(signal.SIGCONT)
            self.ended = now
        elif self.ended is None and self.fault["camera"] == "covered":
            self.send_dark_picture()

    def begin(self, stage, kind, now):
        self.bridge.send_signal(signal.SIGSTOP)
        self.began = now
        self.fault = {"stage": stage, "camera": kind, "speed_mps": round(self.speed, 2),
                      "way_cm": 0., "stood_after_s": None, "status": []}
        self.node.get_logger().warning(f"{stage}: the camera is {kind}")

    def send_dark_picture(self):
        msg = Image(height=480, width=640, encoding="rgb8", step=1920)
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "camera_optical_frame"
        msg.data = np.roll(self.noise, len(self.done) + int(self.now() * 15), axis=0).tobytes()
        self.pictures.publish(msg)

    def close(self):
        self.bridge.send_signal(signal.SIGCONT)
        self.bridge.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args, _ = parser.parse_known_args()
    rclpy.init()
    node = rclpy.create_node("camera_fault", parameter_overrides=[
        Parameter("use_sim_time", value=True)])
    fault = CameraFault(node, args.out)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        fault.close()


if __name__ == "__main__":
    main()
