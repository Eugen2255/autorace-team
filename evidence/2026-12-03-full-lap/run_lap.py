"""Rehearse and record a continuous AutoRace lap from the unmodified Gazebo spawn."""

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


def nanos(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", choices=("left", "right"), default="left")
    parser.add_argument("--occupied", choices=("left", "right"), default="left")
    parser.add_argument("--bag", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    node = rclpy.create_node("lap_trial")
    gazebo = GzNode()
    bridge = CvBridge()
    recent = {"clock": 0}
    events = ("stage", "status", "signal", "first_block", "free_cell", "barrier")
    samples = {key: [] for key in ("poses", "commands", "odom", *events)}
    triggers = {}
    recorder = logfile = start = None
    outcome = "incomplete"

    def on_pose(message):
        for p in message.pose:
            if p.name != "robocar":
                continue
            q = p.orientation
            yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
            pitch = math.asin(max(-1., min(1., 2*(q.w*q.y - q.z*q.x))))
            stamp = p.header.stamp.sec*10**9 + p.header.stamp.nsec
            samples["poses"].append((stamp, p.position.x, p.position.y, p.position.z, yaw, pitch))

    def log(name, *values):
        samples[name].append((recent["clock"], *values))

    def until(check, label, timeout=20):
        deadline = time.monotonic() + timeout
        while not check():
            if time.monotonic() > deadline:
                raise TimeoutError(f"{label}: {samples['stage'][-1:]}, {samples['status'][-1:]}")
            rclpy.spin_once(node, timeout_sec=.05)

    def track(*args):
        subprocess.run(["ros2", "run", "referee_console", "sim_track_control", *args],
                       check=True, timeout=15)

    def arm(active):
        request = SetParameters.Request()
        request.parameters = [Parameter("enabled", value=active).to_parameter_msg()]
        future = client.call_async(request)
        until(future.done, "controller response", 6)
        if not future.result().results[0].successful:
            raise RuntimeError("Could not arm controller")

    def camera(stage):
        frame = bridge.imgmsg_to_cv2(recent["image"], "bgr8")
        if not cv2.imwrite(str(args.output / f"{stage.replace('/', '-')}.png"), frame):
            raise RuntimeError(f"Could not save {stage} frame")

    gz_topic = "/model/robocar/pose"
    gazebo.subscribe(Pose_V, gz_topic, on_pose)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(Clock, "/clock", lambda msg: recent.update(clock=nanos(msg.clock)),
                             qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/image_raw", lambda msg: recent.update(image=msg),
                             qos_profile_sensor_data)
    node.create_subscription(TwistStamped, "/cmd_vel",
                             lambda msg: log("commands", msg.twist.linear.x, msg.twist.angular.z),
                             qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odom",
                             lambda msg: log("odom", msg.twist.twist.linear.x, msg.twist.twist.angular.z),
                             qos_profile_sensor_data)
    for kind in events:
        node.create_subscription(String, f"/autorace_lap/{kind}",
                                 lambda msg, key=kind: log(key, msg.data), qos)
    client = node.create_client(SetParameters, "/autorace_lap/set_parameters")

    try:
        until(lambda: recent["clock"] and "image" in recent and samples["commands"]
              and samples["odom"] and samples["poses"] and samples["stage"]
              and client.service_is_ready(), "initial topics")
        arm(False)
        track("layout", "--first", args.first, "--occupied", args.occupied)
        track("gate", "close")
        track("light", "red")
        until(lambda: abs(samples["poses"][-1][1]+1.42) < .009
              and abs(samples["poses"][-1][2]+1.74) < .009, "unmodified start pose")
        if args.bag:
            logfile = (args.output / "recorder.log").open("w")
            recorder = subprocess.Popen(
                ["ros2", "bag", "record", "--use-sim-time", "-s", "mcap",
                 "--storage-preset-profile", "zstd_fast", "-o", str(args.output / "lap-bag"),
                 "--topics", "/clock", "/cmd_vel", "/odom", "/imu", "/scan",
                 "/lane_detector/center", *[f"/autorace_lap/{name}" for name in events]],
                stdout=logfile, stderr=subprocess.STDOUT,
            )
            until(lambda: "All requested topics are subscribed" in
                  (args.output / "recorder.log").read_text(), "bag ready", 12)
        start = samples["poses"][-1][0]
        samples["stage"].append((start, samples["stage"][-1][1]))
        arm(True)
        for color in ("red", "yellow"):
            if color == "yellow":
                track("light", color)
            until(lambda: samples["signal"] and samples["signal"][-1][1] == color, color, 12)
            camera(f"light-{color}")
            after = recent["clock"] + 2_000_000_000
            until(lambda: recent["clock"] >= after, f"hold {color}")
        triggers["green_requested"] = recent["clock"]
        track("light", "green")
        until(lambda: samples["signal"] and samples["signal"][-1][1] == "green", "green", 12)

        stage = None
        stage_seen = next_log = recent["clock"]
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            current = samples["stage"][-1][1]
            now = recent["clock"]
            if current != stage:
                stage, stage_seen = current, now
                camera(stage)
                print(stage, samples["poses"][-1], flush=True)
            if now >= next_log:
                next_log = now + 5_000_000_000
                print(round((now-start)/1e9,1), stage, samples["status"][-1][1],
                      samples["poses"][-1][1:5], flush=True)
            if stage == "gate/waiting_gate" and "gate_open_requested" not in triggers:
                if now >= stage_seen + 2_400_000_000:
                    triggers["gate_open_requested"] = now
                    track("gate", "open")
            if stage == "finished":
                after = now + 1_300_000_000
                until(lambda: recent["clock"] >= after, "finished hold", 12)
                outcome = "finished"
                break
            if now - stage_seen > 74_000_000_000:
                outcome = f"stuck:{stage}:{samples['status'][-1][1]}"
                break
        print("outcome", outcome, "pose", samples["poses"][-1], flush=True)
    finally:
        if start is not None:
            result = {"first": args.first, "occupied": args.occupied, "outcome": outcome,
                      "triggers": {key: (t-start)/1e9 for key, t in triggers.items()}}
            for key, values in samples.items():
                result[key] = [[round((t-start)/1e9, 6), *rest]
                               for t, *rest in values if t >= start]
            (args.output / "run.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        try:
            if client.service_is_ready():
                arm(False)
        finally:
            if recorder is not None and recorder.poll() is None:
                recorder.send_signal(signal.SIGINT)
                recorder.wait(timeout=25)
            if logfile:
                logfile.close()
            gazebo.unsubscribe(gz_topic)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
