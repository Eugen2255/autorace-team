"""Record a complete stop, gate lift and return over the checkerboard in Gazebo."""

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

from autorace_lane.gate_finish import gate_position


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bag", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    node = rclpy.create_node("gate_finish_trial")
    gazebo = GzNode()
    bridge = CvBridge()
    records = {key: [] for key in ("poses", "commands", "odom", "stages", "gate", "status")}
    live = {"clock": 0}
    recorder = logfile = None
    start = requested = None
    outcome = "incomplete"

    def on_pose(message):
        for pose in message.pose:
            if pose.name != "robocar":
                continue
            q = pose.orientation
            yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
            stamp = pose.header.stamp.sec * 10**9 + pose.header.stamp.nsec
            records["poses"].append((stamp, pose.position.x, pose.position.y, yaw))

    def log(name, *values):
        records[name].append((live["clock"], *values))

    def wait(check, label, timeout=20):
        deadline = time.monotonic() + timeout
        while not check():
            if time.monotonic() >= deadline:
                message = f"{label}: {records['stages'][-2:]}, {records['status'][-2:]}"
                raise TimeoutError(message)
            rclpy.spin_once(node, timeout_sec=.05)

    def arm(active):
        request = SetParameters.Request()
        request.parameters = [Parameter("enabled", value=active).to_parameter_msg()]
        future = client.call_async(request)
        wait(future.done, "parameter update", 7)
        if not future.result().results[0].successful:
            raise RuntimeError("Cannot toggle gate controller")

    def set_gate(position):
        subprocess.run(["ros2", "run", "referee_console", "sim_track_control", "gate", position],
                       check=True, timeout=12)

    def capture(name, expected=None):
        def pixels():
            return bridge.imgmsg_to_cv2(live["image"], "bgr8")
        if expected is not None:
            wait(lambda: gate_position(pixels()) == expected, f"{expected} RGB frame", 8)
        if not cv2.imwrite(str(args.output / f"{name}.png"), pixels()):
            raise RuntimeError(f"Cannot save {name}")

    pose_topic = "/model/robocar/pose"
    gazebo.subscribe(Pose_V, pose_topic, on_pose)
    transient = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(Clock, "/clock", lambda msg: live.update(clock=stamp_ns(msg.clock)),
                             qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/image_raw", lambda msg: live.update(image=msg),
                             qos_profile_sensor_data)
    node.create_subscription(TwistStamped, "/cmd_vel",
                             lambda msg: log("commands", msg.twist.linear.x, msg.twist.angular.z),
                             qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odom",
                             lambda msg: log("odom", msg.twist.twist.linear.x, msg.twist.twist.angular.z),
                             qos_profile_sensor_data)
    for kind, topic in (
        ("stages", "/gate_finish/stage"), ("status", "/gate_finish/status"),
        ("gate", "/gate_finish/gate_observation"),
    ):
        node.create_subscription(String, topic, lambda msg, key=kind: log(key, msg.data), transient)
    client = node.create_client(SetParameters, "/gate_finish/set_parameters")

    try:
        wait(lambda: live["clock"] and records["poses"] and records["commands"] and records["odom"]
             and records["stages"] and "image" in live and client.service_is_ready(), "initial topics")
        arm(False)
        set_gate("close")
        teleported = subprocess.run(
            ["gz", "service", "-s", "/world/autorace_2026/set_pose/blocking",
             "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean", "--timeout", "5000",
             "--req", 'name: "robocar" position: {x: 0 y: -0.905 z: 0.003} orientation: {z: 1}'],
            check=True, capture_output=True, text=True, timeout=8,
        )
        if "data: true" not in teleported.stdout:
            raise RuntimeError(teleported.stdout)
        wait(lambda: abs(records["poses"][-1][1]) < .008 and abs(records["poses"][-1][2]+.905) < .008
             and abs(abs(records["poses"][-1][3])-math.pi) < .02, "fixture pose")
        settle = records["poses"][-1][0] + 800_000_000
        wait(lambda: stamp_ns(live["image"].header.stamp) > settle, "fixture camera")
        if args.bag:
            logfile = (args.output / "recorder.log").open("w")
            recorder = subprocess.Popen(
                ["ros2", "bag", "record", "--use-sim-time", "-s", "mcap",
                 "--storage-preset-profile", "zstd_fast", "-o", str(args.output / "gate-bag"),
                 "--topics", "/clock", "/cmd_vel", "/odom", "/scan", "/gate_finish/stage",
                 "/gate_finish/status", "/gate_finish/gate_observation"],
                stdout=logfile, stderr=subprocess.STDOUT,
            )
            wait(lambda: "All requested topics are subscribed" in
                 (args.output / "recorder.log").read_text(), "bag ready", 12)
        start = records["poses"][-1][0]
        log("stages", records["stages"][-1][1])
        arm(True)
        wait(lambda: records["stages"][-1][1] == "waiting_gate", "stop line wait", 32)
        stopped = records["stages"][-1][0]
        capture("closed", "closed")
        print("waiting", records["poses"][-1], flush=True)
        wait(lambda: live["clock"] >= stopped + 2_400_000_000, "closed hold")
        requested = live["clock"]
        set_gate("open")
        wait(lambda: records["gate"] and records["gate"][-1][1] == "open", "observed lift", 18)
        capture("open", "open")
        wait(lambda: records["stages"][-1][1] == "to_finish", "release", 18)
        print("released", records["poses"][-1], flush=True)
        wait(lambda: records["stages"][-1][1] == "finished", "finish", 105)
        finished = records["stages"][-1][0]
        wait(lambda: live["clock"] > finished + 1_300_000_000, "finished hold")
        capture("finish")
        outcome = "finished"
        print("finished", records["poses"][-1], flush=True)
    finally:
        if start is not None:
            result = {"outcome": outcome,
                      "gate_open_requested_s": None if requested is None else (requested-start)/1e9}
            for key, samples in records.items():
                result[key] = [[round((t-start)/1e9, 6), *values]
                               for t, *values in samples if t >= start]
            (args.output / "run.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        try:
            if client.service_is_ready():
                arm(False)
        finally:
            if recorder is not None and recorder.poll() is None:
                recorder.send_signal(signal.SIGINT)
                recorder.wait(timeout=20)
            if logfile:
                logfile.close()
            gazebo.unsubscribe(pose_topic)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
