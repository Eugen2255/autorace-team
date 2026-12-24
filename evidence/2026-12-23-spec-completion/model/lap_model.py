"""A whole lap in five seconds: the real LapController in a drawn track, without Gazebo and ROS.

lap_model.py laps                 both layouts, with the raised and with the course limits
lap_model.py late                 laps with odometry that comes up to 250 ms late
lap_model.py roadworks RUNS [M]   random passages; the blocks are up to M metres off (default 0)
lap_model.py camera               laps with a camera that is not where the settings say
lap_model.py odometry             laps with a wrong wheel size and without the block correction
lap_model.py blind                laps with a camera that falls silent for a while at every stage

The robot drives as commanded, within the limits of the runtime. The camera picture is drawn
and goes through the real detector, the lidar rays are traced. cmd_session is not here: every
stop is followed by SESSION_S without motion instead, as with the real one.
"""

import argparse
from collections import Counter, deque
from dataclasses import dataclass, replace
import itertools
import math
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
import numpy as np
from rclpy.time import Time
import yaml

from autorace_lane.camera_model import CameraModel
from autorace_lane.controller import LanePID, PIDConfig
from autorace_lane.detector import detect, lane_middle
from autorace_lane.gate_finish import GateFinishConfig
from autorace_lane.inspect_frames import detector_config
from autorace_lane.lap_node import SPEED, LapController
from autorace_lane.lap_paths import GATE, ROADWORKS, START, connections
from autorace_lane.parking import ParkingConfig
from autorace_lane.roadworks import RoadworksConfig
from autorace_lane.section_sensors import PlanarPose, SectionSensors
from autorace_lane.start_brake import StartBrakeConfig
from autorace_lane.watchdog import LaneSample

import track

STEP_S, PICTURE_S = .05, .1
SESSION_S = .35
ARM_RISES_AFTER_S = 3.5
STUCK_S = 45.
BODY = (-.213, .066), (-.11, .11)  # base_link is on the drive axle
MESHES = Path(get_package_share_directory("robot_bringup")) / "worlds/autorace_2026/meshes"
CONFIG = Path(get_package_share_directory("autorace_lane")) / "config/lane_detector_2026.yaml"


@dataclass(frozen=True)
class Limits:
    linear: float = .30
    angular: float = .80
    linear_slew: float = 1.
    angular_slew: float = 3.


RAISED = Limits()
COURSE = Limits(.10, .30, .25, .75)


@dataclass(frozen=True)
class Trial:
    limits: Limits = RAISED
    max_turn_rps: float = .80  # what the controller is told about the limits, as in Gazebo
    first_side: int = 1  # 1 left, -1 right
    occupied_cell: int = 1  # 0 left, 1 right
    moved: tuple = ((0., 0.),) * 3  # blocks of the roadworks
    late_s: float = 0.  # odometry comes so late, and the scans wait for it
    command_delay: int = 2  # steps
    scale: float = 1.  # of the travel in the odometry
    drift: float = 0.  # turn in the odometry that did not happen, radians per metre
    correct_by_blocks: bool = True
    settings: CameraModel = CameraModel()  # what the nodes are told about the camera
    camera_left_m: float = 0.  # the camera stands so much farther to the left than in Gazebo
    blind_s: float = 0.  # a second after the beginning of every stage the camera fails for so long
    place: tuple = START
    section: str = "start"
    error: tuple = (0., 0., 0.)  # of the place the robot believes in
    last_section: str = "finished"
    seed: int = 0


def advance(pose, linear, angular):
    heading = pose[2] + angular / 2
    pose += (linear * math.cos(heading), linear * math.sin(heading), angular)


def overlap(one, other):
    """How deep two rectangles reach into each other, in metres; not above zero if they are apart."""
    depth = math.inf
    for corners in (one, other):
        for side in np.diff(corners[:3], axis=0):
            axis = side / math.hypot(*side)
            a, b = one @ axis, other @ axis
            depth = min(depth, a.max() - b.min(), b.max() - a.min())
    return depth


class Model:
    def __init__(self, trial):
        self.trial, self.time_ns = trial, 10**9
        self.random = np.random.default_rng(trial.seed)
        self.track = track.Track(MESHES)
        self.detector = replace(
            detector_config(yaml.safe_load(CONFIG.read_text())["lane_detector"]["ros__parameters"]),
            **{f"camera_{name}": value for name, value in vars(trial.settings).items()})
        self.pose, self.odometry = np.array(trial.place, float), np.zeros(3)
        self.velocity = np.zeros(2)
        self.commands = deque([(0., 0.)] * trial.command_delay)
        self.waiting = deque()  # odometry on its way
        self.stage_since, self.blind_from = {}, None
        self.half_width = None
        self.fixed = [*track.blocks(trial.first_side, trial.moved),
                      track.parking_marker(trial.occupied_cell), track.SIGN]
        self.node = self.controller()
        self.result = {"contact": None, "contact_mm": 0., "lane_cm": 99., "stops": 0, "retreats": 0}
        if trial.blind_s:
            self.result.update(failures=0, blind_cm=0.)

    @property
    def seconds(self):
        return (self.time_ns - 10**9) / 1e9

    def controller(self):
        node = LapController.__new__(LapController)
        clock = SimpleNamespace(now=lambda: Time(nanoseconds=self.time_ns))
        parameters = {"enabled": True, "start_without_signal": False}
        node.steady, node.get_clock = clock, lambda: clock
        node.get_parameter = lambda name: SimpleNamespace(value=parameters[name])
        node.set_parameters = lambda new: parameters.update({p.name: p.value for p in new})
        node.camera, node.marker_colors = self.trial.settings, ("green",)
        node.correct_by_blocks = self.trial.correct_by_blocks
        node.start_config = StartBrakeConfig(
            cruise_mps=SPEED["start"], camera_height_m=node.camera.height_m,
            camera_forward_m=node.camera.forward_m, camera_pitch_rad=node.camera.pitch_rad,
            camera_focal_width_ratio=node.camera.focal_width_ratio)
        node.pid = LanePID(PIDConfig(speed_mps=SPEED["bumps"]))
        node.roadworks = RoadworksConfig(speed_mps=SPEED["roadworks"])
        node.parking_config = ParkingConfig(travel_mps=SPEED["parking_lane"],
                                            parking_mps=SPEED["parking_cell"])
        node.gate_config = GateFinishConfig(
            approach_speed_mps=SPEED["gate_approach"], finish_speed_mps=SPEED["gate_finish"],
            arc_radius_m=(GATE[1] - START[1]) / 2)
        node.paths = connections()
        node.links = {"to_bumps": "bumps", "to_roadworks": "roadworks",
                      "to_parking": "parking", "to_gate": "gate"}
        node.forget_lane()
        node.switch = SimpleNamespace(take_end=lambda: False)
        node.start_place, node.speed = START, dict(SPEED)
        node.max_turn_rps = self.trial.max_turn_rps
        node.last_time = 0
        node.new_lap()
        node.get_logger = lambda: SimpleNamespace(info=self.log, warning=self.log, error=self.log)
        node.pub, node.status, node.readable = Mock(), self.status, lambda picture: picture
        node.sensors = SectionSensors.__new__(SectionSensors)
        node.sensors.steady, node.sensors.use_imu_heading = clock, False
        node.sensors.clear()
        node.sensors.lidar_at = track.LIDAR_AT
        self.last_status = None
        return node

    def log(self, message, **_):
        self.result["retreats"] += "backing up" in message

    def status(self, name, value):
        if name == "status" and value != self.last_status:
            self.last_status = value
            self.result["stops"] += value == "obstacle_in_sweep"

    def begin(self):
        """Let the robot believe that it is at the start of the asked section."""
        trial, node = self.trial, self.node
        if trial.section == "start":
            return
        believed = np.add(trial.place, trial.error)
        self.odometry = believed - START
        node.last_time = self.time_ns
        node.origin = node.first_origin = PlanarPose(0, 0, 0., 0., 0.)
        node.start.state = "stopped"
        node.enter(trial.section)

    def drive(self):
        limits = self.trial.limits
        most = np.array([limits.linear, limits.angular])
        slew = np.array([limits.linear_slew, limits.angular_slew]) * STEP_S
        wanted = np.clip(self.commands.popleft(), -most, most)
        self.velocity += np.clip(wanted - self.velocity, -slew, slew)
        linear, angular = self.velocity * STEP_S
        advance(self.pose, linear, angular)
        advance(self.odometry, linear * self.trial.scale,
                angular + abs(linear) * self.trial.drift)

    def sense(self, step, boxes):
        sensors, stamp = self.node.sensors, self.time_ns - 20_000_000
        x, y, yaw = self.odometry
        self.waiting.append((stamp, x, y, math.remainder(yaw, math.tau)))
        while self.waiting and self.waiting[0][0] <= self.time_ns - self.trial.late_s * 1e9:
            taken, *pose = self.waiting.popleft()
            sensors.odometry.append(PlanarPose(taken, self.time_ns, *pose))
        if step % 2 == 0:
            points = track.lidar_points(self.pose, boxes, .006, self.random)
            sensors.late_scans.append((stamp, points, True))
        while sensors.late_scans and sensors.place_scan(*sensors.late_scans[0]):
            sensors.late_scans.popleft()
        if step % round(PICTURE_S / STEP_S) == 0 and self.camera_works():
            sensors.frame = LaneSample(stamp, self.time_ns, True)
            if self.camera_is_used():
                aside = track.rotated(np.array([[0., self.trial.camera_left_m]]), self.pose[2])[0]
                self.see(self.track.camera_picture(self.pose + (*aside, 0.), boxes), stamp)

    def camera_is_used(self):
        return self.node.phase not in ("roadworks", "to_parking", "finished")

    def camera_works(self):
        """Whether the camera gives this picture; note how far the robot drives without any."""
        begin = 1. + self.stage_since.setdefault(self.node.stage(), self.seconds)
        works = not begin <= self.seconds < begin + self.trial.blind_s
        if works:
            self.blind_from = None
        elif self.blind_from is None:
            self.blind_from = self.pose[:2].copy()
            self.result["failures"] += 1
        else:
            driven = 100 * math.dist(self.pose[:2], self.blind_from)
            self.result["blind_cm"] = max(self.result["blind_cm"], round(driven, 1))
        return works

    def see(self, picture, stamp):
        node = self.node
        node.sensors.camera = SimpleNamespace(width=640, height=480)
        node.sensors.pictures.append((stamp, picture))
        if node.phase not in ("to_bumps", "bumps", "to_roadworks", "to_gate", "gate"):
            return
        found = detect(picture, self.detector, 0., self.half_width)
        self.half_width = found.half_width_m or self.half_width
        message = PointStamped()
        message.header.stamp = Time(nanoseconds=stamp).to_msg()
        message.point.x, message.point.y, message.point.z = lane_middle(found, self.detector)
        node.on_center(message)

    def judge(self, boxes):
        across, along = np.linspace(*BODY[1], 12), np.linspace(*BODY[0], 15)
        body = np.stack(np.meshgrid(along, across), axis=-1).reshape(-1, 2)
        clearance = self.track.lane_clearance(track.rotated(body, self.pose[2]) + self.pose[:2])
        self.result["lane_cm"] = min(self.result["lane_cm"], round(100 * clearance, 1))
        (tail, nose), (right, left) = BODY
        outline = track.rotated(np.array([(tail, right), (nose, right), (nose, left), (tail, left)]),
                                self.pose[2]) + self.pose[:2]
        for box in boxes:
            if box is track.SIGN or box.bottom > .12:
                continue  # the sign hangs beside the lane, the raised flag over the robot
            depth = round(1000 * overlap(outline, box.corners()), 1)
            if depth > 0. and self.result["contact"] is None:
                self.result["contact"] = f"{self.node.stage()} at {self.seconds:.1f} s"
            self.result["contact_mm"] = max(self.result["contact_mm"], depth)

    def run(self, limit_s=420.):
        node, arm_stop, moving, still = self.node, None, 0., 0.
        done_at_once = self.trial.last_section != "finished"
        for step in itertools.count(1):
            self.time_ns = 10**9 + round(step * STEP_S * 1e9)
            self.drive()
            if step == 1:
                self.begin()
            if arm_stop is None and node.stage() == "gate/waiting_gate":
                arm_stop = self.seconds
            is_open = arm_stop is not None and self.seconds > arm_stop + ARM_RISES_AFTER_S
            boxes = [*self.fixed, *track.barrier(is_open),
                     *track.traffic_light("green" if self.seconds > 2. else "red")]
            self.sense(step, boxes)
            command = 0., 0.
            if node.sensors.scan is not None and node.sensors.odometry:
                node.tick()
                twist = node.pub.publish.call_args.args[0].twist
                command = twist.linear.x, twist.angular.z
            moving = moving + STEP_S if any(command) else 0.
            self.commands.append(command if moving >= SESSION_S else (0., 0.))
            self.judge(boxes)
            still = 0. if abs(self.velocity).max() > .001 else still + STEP_S
            done = node.phase == self.trial.last_section and (done_at_once or still > .5)
            if done or still > STUCK_S or self.seconds > limit_s:
                break
        return {"passed": done, "time_s": round(self.seconds, 1), "stage": node.stage(), **self.result}


def one(trial):
    return Model(trial).run()


def kind_of(result):
    return ("contact" if result["contact"] else "not passed" if not result["passed"]
            else "on the tape" if result["lane_cm"] < 0 else "passed")


def random_roadworks(seed, off_m):
    """The place at the first block and its error are as bad as they may come out of the zigzag."""
    rng = np.random.default_rng(seed)
    place = np.array(ROADWORKS) + (0., 0., math.pi - ROADWORKS[2])
    return Trial(
        first_side=int(rng.choice([1, -1])), late_s=float(rng.choice([0., .1, .2])),
        command_delay=int(rng.integers(1, 4)), section="roadworks", last_section="parking",
        moved=tuple(map(tuple, rng.uniform(-off_m, off_m, (3, 2)))),
        place=tuple(place + rng.uniform(-1, 1, 3) * (.02, .04, .06)),
        error=tuple(rng.uniform(-1, 1, 3) * (.10, .06, .05)), seed=seed)


def wrong_cameras():
    real, turn = CameraModel(), math.radians(3)
    for change in (
        {}, {"pitch_rad": real.pitch_rad + turn}, {"pitch_rad": real.pitch_rad - turn},
        {"height_m": real.height_m - .01}, {"height_m": real.height_m - .02},
        {"height_m": real.height_m + .02},
        {"focal_width_ratio": 1.05 * real.focal_width_ratio},
        {"focal_width_ratio": .95 * real.focal_width_ratio},
    ):
        yield Trial(late_s=.05, settings=replace(real, **change))
    for left in (.02, -.02):  # these are measured rightly
        yield Trial(late_s=.05, camera_left_m=left,
                    settings=replace(real, lateral_m=real.lateral_m + left))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment",
                        choices=("laps", "late", "roadworks", "camera", "odometry", "blind"))
    parser.add_argument("runs", type=int, nargs="?", default=50)
    parser.add_argument("off_m", type=float, nargs="?", default=0.)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--seen", action="store_true",
                        help="drive the way between the blocks that the lidar sees, as on the robot")
    args = parser.parse_args()
    layouts = [Trial(first_side=side, occupied_cell=cell) for side in (1, -1) for cell in (0, 1)]
    if args.experiment == "laps":
        trials = [replace(t, limits=limits) for limits in (RAISED, COURSE) for t in layouts]
    elif args.experiment == "late":
        trials = [replace(t, late_s=late) for late in (.05, .1, .15, .2, .25) for t in layouts[1:3]]
    elif args.experiment == "camera":
        trials = list(wrong_cameras())
    elif args.experiment == "odometry":
        trials = [replace(t, late_s=.05, scale=scale, correct_by_blocks=False)
                  for scale in (.95, .98, .99, 1.01, 1.02) for t in layouts[1:3]]
    elif args.experiment == "blind":
        trials = [replace(t, late_s=.05, blind_s=seconds) for seconds in (.3, 1., 3., 10.)
                  for t in layouts[1:3]]
    else:
        trials = [replace(random_roadworks(seed, args.off_m), correct_by_blocks=not args.seen)
                  for seed in range(args.runs)]
    kinds = Counter()
    with Pool(args.processes) as pool:
        for trial, result in zip(trials, pool.imap(one, trials)):
            kind = kind_of(result)
            kinds[kind] += 1
            if args.experiment != "roadworks" or kind != "passed":
                changed = {k: v for k, v in vars(trial).items() if v != getattr(Trial, k)}
                print(kind, result, changed, flush=True)
    print(dict(kinds))


if __name__ == "__main__":
    main()
