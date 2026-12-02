"""Exercise the start and brake mission against the teacher's Gazebo world."""

import argparse
import json
import math
from pathlib import Path
import signal
import subprocess
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from gz.msgs.pose_v_pb2 import Pose_V
from gz.transport import Node as GzNode
from nav_msgs.msg import Odometry
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rcl_interfaces.srv import SetParameters
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import String

from autorace_lane.start_brake import signal_color


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bag", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    rclpy.init()
    node = rclpy.create_node("start_brake_trial")
    gz = GzNode()
    bridge = CvBridge()
    samples = {"clock": 0, "command": [], "poses": [], "odom": [], "signal": [], "state": [], "guard": []}
    marks = {}
    recorder = recorder_log = None

    def on_pose(message):
        for pose in message.pose:
            if pose.name != "robocar":
                continue
            q = pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
            stamp = pose.header.stamp.sec * 10**9 + pose.header.stamp.nsec
            samples["poses"].append((stamp, pose.position.x, pose.position.y, yaw))

    def log(name, *values):
        samples[name].append((samples["clock"], *values))

    def spin_until(check, name, timeout=25):
        deadline = time.monotonic() + timeout
        while not check():
            if time.monotonic() > deadline:
                raise TimeoutError(f"{name}: {samples['state'][-3:]}, poses {samples['poses'][-1:]}")
            rclpy.spin_once(node, timeout_sec=.05)

    def set_enabled(active):
        request = SetParameters.Request()
        request.parameters = [Parameter("enabled", value=active).to_parameter_msg()]
        call = client.call_async(request)
        spin_until(call.done, "controller response", 6)
        if not call.result().results[0].successful:
            raise RuntimeError("Cannot toggle lane controller")

    def set_light(color):
        subprocess.run(
            ["ros2", "run", "referee_console", "sim_track_control", "light", color],
            check=True, timeout=12,
        )
        old = samples["clock"]
        spin_until(lambda: samples["clock"] > old, "clock after setting light")
        marks[f"{color}_command"] = samples["clock"]

    def observe_color(color):
        spin_until(lambda: samples["signal"] and samples["signal"][-1][1] == color,
                   f"camera confirmed {color}", 12)
        marks[f"{color}_seen"] = max(samples["signal"][-1][0], marks[f"{color}_command"])

    def advance(seconds):
        until = samples["clock"] + round(seconds * 1e9)
        spin_until(lambda: samples["clock"] >= until, "simulation time")

    def image_pixels():
        return bridge.imgmsg_to_cv2(samples["image"], "bgr8")

    def capture(name, expected_signal=None):
        if expected_signal is not None:
            spin_until(lambda: signal_color(image_pixels()) == expected_signal,
                       f"RGB frame showing {expected_signal}", 5)
        pixels = image_pixels()
        if not cv2.imwrite(str(args.output / f"{name}.png"), pixels):
            raise RuntimeError(f"Cannot write {name} frame")

    gz_topic = "/model/robocar/pose"
    gz.subscribe(Pose_V, gz_topic, on_pose)
    status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(Clock, "/clock", lambda m: samples.update(clock=stamp_ns(m.clock)),
                             qos_profile_sensor_data)
    node.create_subscription(TwistStamped, "/cmd_vel",
                             lambda m: log("command", m.twist.linear.x, m.twist.angular.z),
                             qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odom", lambda m: log("odom", m.twist.twist.linear.x),
                             qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/image_raw", lambda m: samples.update(image=m),
                             qos_profile_sensor_data)
    node.create_subscription(String, "/start_brake/state", lambda m: log("state", m.data), status_qos)
    node.create_subscription(String, "/start_brake/signal", lambda m: log("signal", m.data), status_qos)
    node.create_subscription(String, "/lane_guard/status", lambda m: log("guard", m.data), status_qos)
    client = node.create_client(SetParameters, "/lane_controller/set_parameters")

    try:
        spin_until(lambda: samples["clock"] > 0 and samples["poses"] and samples["odom"]
                   and samples["command"] and samples["state"] and client.service_is_ready()
                   and "image" in samples, "simulator and controller ready")
        if args.bag:
            recorder_log = (args.output / "recorder.log").open("w")
            recorder = subprocess.Popen(
                ["ros2", "bag", "record", "--use-sim-time", "-s", "mcap",
                 "--storage-preset-profile", "zstd_fast", "-o", str(args.output / "start-bag"),
                 "--topics", "/clock", "/cmd_vel", "/cmd_vel_raw", "/cmd_vel_lane", "/odom",
                 "/start_brake/state", "/start_brake/signal", "/lane_guard/status"],
                stdout=recorder_log, stderr=subprocess.STDOUT,
            )
            spin_until(lambda: "All requested topics are subscribed" in
                       (args.output / "recorder.log").read_text(), "bag recording")
        reference = samples["clock"]
        log("state", samples["state"][-1][1])
        set_light("red")
        observe_color("red")
        set_enabled(True)
        marks["armed"] = samples["clock"]
        advance(2.0)
        capture("red", "red")
        set_light("yellow")
        observe_color("yellow")
        advance(2.0)
        capture("yellow", "yellow")
        set_light("green")
        observe_color("green")
        capture("green", "green")

        deadline = time.monotonic() + 90
        while samples["state"][-1][1] in ("waiting_green", "accelerating", "braking"):
            if time.monotonic() > deadline:
                print("Motion timeout", flush=True)
                break
            rclpy.spin_once(node, timeout_sec=.05)
            latest = samples["state"][-1][1]
            if latest == "braking" and "braking" not in marks:
                marks["braking"] = samples["clock"]
                capture("braking")
        marks["stop"] = samples["clock"]
        advance(2.0)
        capture("stop")
        states = samples["state"]
        result = {
            "outcome": states[-1][1],
            "marks": {name: round((value - reference) / 1e9, 6) for name, value in marks.items()},
        }
        for name in ("command", "poses", "odom", "state", "signal", "guard"):
            result[name] = [
                [round((stamp - reference) / 1e9, 6), *values]
                for stamp, *values in samples[name] if stamp >= reference
            ]
        (args.output / "run.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        print("states", states, "end pose", samples["poses"][-1], flush=True)
    finally:
        if client.service_is_ready():
            set_enabled(False)
        if recorder is not None and recorder.poll() is None:
            recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=20)
        if recorder_log:
            recorder_log.close()
        gz.unsubscribe(gz_topic)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
