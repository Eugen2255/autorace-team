"""Record a simulated roadworks pass from the calibrated entry pose."""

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
    parser.add_argument("layout", choices=("left", "right"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--bag", action="store_true")
    parser.add_argument("--blocked", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    node = rclpy.create_node("roadworks_trial")
    gz = GzNode()
    bridge = CvBridge()
    state = {"clock": 0, "poses": [], "command": [], "status": [], "side": []}
    recorder = logfile = None

    def on_pose(message):
        for pose in message.pose:
            if pose.name != "robocar":
                continue
            q = pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
            stamp = pose.header.stamp.sec * 10**9 + pose.header.stamp.nsec
            state["poses"].append((stamp, pose.position.x, pose.position.y, yaw))

    def log(key, *values):
        state[key].append((state["clock"], *values))

    def wait(check, name, timeout=25):
        end = time.monotonic() + timeout
        while not check():
            if time.monotonic() > end:
                raise TimeoutError(f"{name}: {state['status'][-3:]}, {state['poses'][-1:]}")
            rclpy.spin_once(node, timeout_sec=.05)

    def enable(active):
        request = SetParameters.Request()
        request.parameters = [Parameter("enabled", value=active).to_parameter_msg()]
        call = client.call_async(request)
        wait(call.done, "controller response", 6)
        if not call.result().results[0].successful:
            raise RuntimeError("Cannot toggle roadworks controller")

    def capture(name):
        image = bridge.imgmsg_to_cv2(state["image"], "bgr8")
        if not cv2.imwrite(str(args.output / f"{name}.png"), image):
            raise RuntimeError(f"Cannot save {name} frame")

    gz_topic = "/model/robocar/pose"
    gz.subscribe(Pose_V, gz_topic, on_pose)
    status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(Clock, "/clock", lambda m: state.update(clock=stamp_ns(m.clock)),
                             qos_profile_sensor_data)
    node.create_subscription(TwistStamped, "/cmd_vel",
                             lambda m: log("command", m.twist.linear.x, m.twist.angular.z),
                             qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/image_raw", lambda m: state.update(image=m),
                             qos_profile_sensor_data)
    node.create_subscription(String, "/roadworks/status", lambda m: log("status", m.data), status_qos)
    node.create_subscription(String, "/roadworks/first_block_side",
                             lambda m: log("side", m.data), status_qos)
    client = node.create_client(SetParameters, "/roadworks/set_parameters")
    try:
        wait(lambda: state["clock"] > 0 and state["poses"] and state["command"]
             and state["status"] and "image" in state and client.service_is_ready(), "ROS and Gazebo")
        enable(False)
        subprocess.run(["ros2", "run", "referee_console", "sim_track_control", "layout",
                        "--first", args.layout], check=True, timeout=12)
        if args.blocked:
            obstacle = subprocess.run(
                ["gz", "service", "-s", "/world/autorace_2026/set_pose/blocking", "--reqtype",
                 "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req",
                 'name: "work_block_2" position: {x: -0.44 y: 1.72 z: 0} orientation: {w: 1}'],
                check=True, capture_output=True, text=True, timeout=8,
            )
            if "data: true" not in obstacle.stdout:
                raise RuntimeError(obstacle.stdout)
        resolved = subprocess.run(
            ["gz", "service", "-s", "/world/autorace_2026/set_pose/blocking", "--reqtype",
             "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req",
             'name: "robocar" position: {x: 0.23 y: 1.72 z: 0.003} orientation: {z: 1}'],
            check=True, capture_output=True, text=True, timeout=8,
        )
        if "data: true" not in resolved.stdout:
            raise RuntimeError(resolved.stdout)
        wait(lambda: abs(state["poses"][-1][1] - .23) < .008
             and abs(state["poses"][-1][2] - 1.72) < .008
             and abs(abs(state["poses"][-1][3]) - math.pi) < .02, "positioned robocar")
        settled = state["poses"][-1][0] + 650_000_000
        wait(lambda: stamp_ns(state["image"].header.stamp) >= settled, "camera after teleport")
        if args.bag:
            logfile = (args.output / "recorder.log").open("w")
            recorder = subprocess.Popen(
                ["ros2", "bag", "record", "--use-sim-time", "-s", "mcap",
                 "--storage-preset-profile", "zstd_fast", "-o", str(args.output / "roadworks-bag"),
                 "--topics", "/clock", "/cmd_vel", "/odom", "/scan", "/roadworks/status",
                 "/roadworks/first_block_side"], stdout=logfile, stderr=subprocess.STDOUT,
            )
            wait(lambda: "All requested topics are subscribed" in
                 (args.output / "recorder.log").read_text(), "recording", 12)
        capture("entry")
        start = state["poses"][-1][0]
        enable(True)
        moved = state["poses"][-1]
        stages = {}
        outcome = "timeout"
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            t, x, y, yaw = state["poses"][-1]
            status = state["status"][-1][1]
            if math.hypot(x - moved[1], y - moved[2]) > .014:
                moved = state["poses"][-1]
            for index, target in enumerate((-.05, -.53, -1.02, -1.54), start=1):
                if x <= target and index not in stages:
                    capture(f"stage-{index}")
                    stages[index] = (t - start) / 1e9
                    print(args.layout, index, (x, y, yaw), status, flush=True)
            if status == "finished":
                outcome = status
                break
            if t - moved[0] > 3_200_000_000:
                outcome = status
                break
        halt = state["poses"][-1][0]
        enable(False)
        wait(lambda: state["poses"][-1][0] > halt + 650_000_000 and state["command"][-1][1:] == (0., 0.),
             "settled after halt", 10)
        capture("end")
        data = {
            "requested_layout": args.layout, "outcome": outcome, "blocked": args.blocked,
            "halt_s": (halt - start) / 1e9, "stages": stages,
        }
        for key in ("poses", "command", "status", "side"):
            data[key] = [[round((stamp - start) / 1e9, 6), *values]
                         for stamp, *values in state[key] if stamp >= start]
        (args.output / "run.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
        print("outcome", outcome, "last pose", state["poses"][-1], "side", state["side"], flush=True)
    finally:
        if client.service_is_ready():
            enable(False)
        if recorder is not None and recorder.poll() is None:
            recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=20)
        if logfile:
            logfile.close()
        gz.unsubscribe(gz_topic)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
