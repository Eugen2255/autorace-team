"""Record a parking experiment with a specified occupied bay."""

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


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("occupied", choices=("left", "right"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--bag", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    rclpy.init()
    node = rclpy.create_node("parking_trial")
    gz = GzNode()
    bridge = CvBridge()
    observed = {key: [] for key in ("poses", "commands", "odom", "stages", "status", "cell")}
    observed["clock"] = 0
    recorder = logfile = None

    def on_pose(message):
        for pose in message.pose:
            if pose.name != "robocar":
                continue
            q = pose.orientation
            yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
            stamp = pose.header.stamp.sec * 10**9 + pose.header.stamp.nsec
            observed["poses"].append((stamp, pose.position.x, pose.position.y, yaw))

    def log(key, *values):
        observed[key].append((observed["clock"], *values))

    def until(check, label, timeout=20):
        end = time.monotonic() + timeout
        while not check():
            if time.monotonic() > end:
                raise TimeoutError(f"{label}: {observed['stages'][-3:]}, {observed['status'][-3:]}")
            rclpy.spin_once(node, timeout_sec=.05)

    def enable(active):
        request = SetParameters.Request()
        request.parameters = [Parameter("enabled", value=active).to_parameter_msg()]
        future = client.call_async(request)
        until(future.done, "parameter result", 6)
        if not future.result().results[0].successful:
            raise RuntimeError("Could not arm parking controller")

    def capture(name):
        image = bridge.imgmsg_to_cv2(observed["image"], "bgr8")
        if not cv2.imwrite(str(args.output / f"{name}.png"), image):
            raise RuntimeError(f"Could not save {name} frame")

    topic = "/model/robocar/pose"
    gz.subscribe(Pose_V, topic, on_pose)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(Clock, "/clock", lambda m: observed.update(clock=stamp_ns(m.clock)),
                             qos_profile_sensor_data)
    node.create_subscription(TwistStamped, "/cmd_vel",
                             lambda m: log("commands", m.twist.linear.x, m.twist.angular.z),
                             qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odom",
                             lambda m: log("odom", m.twist.twist.linear.x, m.twist.twist.angular.z),
                             qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/image_raw", lambda m: observed.update(image=m),
                             qos_profile_sensor_data)
    node.create_subscription(String, "/parking/stage", lambda m: log("stages", m.data), latched)
    node.create_subscription(String, "/parking/status", lambda m: log("status", m.data), latched)
    node.create_subscription(String, "/parking/free_cell", lambda m: log("cell", m.data), latched)
    client = node.create_client(SetParameters, "/parking/set_parameters")

    try:
        until(lambda: observed["clock"] > 0 and observed["poses"] and observed["commands"]
              and observed["odom"] and observed["stages"] and observed["status"]
              and "image" in observed and client.service_is_ready(), "sensors")
        enable(False)
        subprocess.run(["ros2", "run", "referee_console", "sim_track_control", "layout",
                        "--occupied", args.occupied], check=True, timeout=12)
        command = subprocess.run(
            ["gz", "service", "-s", "/world/autorace_2026/set_pose/blocking",
             "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean", "--timeout", "5000",
             "--req", 'name: "robocar" position: {x: -1.72 y: 0.035 z: 0.003} orientation: {w: 1}'],
            check=True, capture_output=True, text=True, timeout=8,
        )
        if "data: true" not in command.stdout:
            raise RuntimeError(command.stdout)
        until(lambda: abs(observed["poses"][-1][1] + 1.72) < .008
              and abs(observed["poses"][-1][2] - .035) < .008
              and abs(observed["poses"][-1][3]) < .02, "parking station pose")
        settle = observed["poses"][-1][0] + 800_000_000
        until(lambda: stamp_ns(observed["image"].header.stamp) > settle, "settled camera")
        if args.bag:
            logfile = (args.output / "recorder.log").open("w")
            recorder = subprocess.Popen(
                ["ros2", "bag", "record", "--use-sim-time", "-s", "mcap",
                 "--storage-preset-profile", "zstd_fast", "-o", str(args.output / "parking-bag"),
                 "--topics", "/clock", "/cmd_vel", "/odom", "/scan", "/parking/stage",
                 "/parking/status", "/parking/free_cell"], stdout=logfile, stderr=subprocess.STDOUT,
            )
            until(lambda: "All requested topics are subscribed" in
                  (args.output / "recorder.log").read_text(), "recording", 12)

        start = observed["poses"][-1][0]
        log("stages", observed["stages"][-1][1])
        enable(True)
        stage = None
        last_transition = observed["clock"]
        outcome = "timeout"
        deadline = time.monotonic() + 140
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            new_stage = observed["stages"][-1][1]
            if new_stage != stage:
                stage = new_stage
                last_transition = observed["clock"]
                print(stage, observed["poses"][-1], flush=True)
                if stage in ("selecting", "parked", "returning"):
                    capture(stage)
            if stage == "finished":
                outcome = stage
                break
            elapsed = (observed["clock"] - last_transition) / 1e9
            if elapsed > 19:
                outcome = f"stuck:{stage}:{observed['status'][-1][1]}"
                break
        halt = observed["poses"][-1][0]
        enable(False)
        until(lambda: observed["poses"][-1][0] > halt + 600_000_000
              and observed["commands"][-1][1:] == (0., 0.), "settled at exit", 10)
        capture("end")
        result = {"occupied": args.occupied, "outcome": outcome, "halt_s": (halt-start)/1e9}
        for key in ("poses", "commands", "odom", "stages", "status", "cell"):
            result[key] = [[round((stamp - start)/1e9, 6), *values]
                           for stamp, *values in observed[key] if stamp >= start]
        (args.output / "run.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        print(outcome, "cell", observed["cell"], "end", observed["poses"][-1], flush=True)
    finally:
        if client.service_is_ready():
            enable(False)
        if recorder is not None and recorder.poll() is None:
            recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=20)
        if logfile:
            logfile.close()
        gz.unsubscribe(topic)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
