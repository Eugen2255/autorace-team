"""Run the existing flat-track model with the real robocar configuration, without ROS."""

import argparse
from dataclasses import replace
import itertools
import json
from multiprocessing import Pool
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import yaml

import stubs

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'autorace_lane'),
                str(ROOT / 'evidence/2026-12-23-spec-completion/model')]
stubs.install()
import lap_model as model
import track
from autorace_lane.camera_model import CAMERA_PARAMETERS
from autorace_lane.lap_node import LAP_BRAKING_MPS2, LAP_STOP_INSIDE_M, PARK_HOLD_S
from autorace_lane.parking import marker_colors


cv2.setNumThreads(1)
CONFIG = yaml.safe_load((ROOT / 'autorace_lane/config/robocar_real.yaml').read_bytes())
LAP = CONFIG['autorace_lap']['ros__parameters']
CAMERA = model.CameraModel(**{
    field: CONFIG['/**']['ros__parameters'][key] for key, field in CAMERA_PARAMETERS.items()
})
track.FOCAL_PX = 640 * CAMERA.focal_width_ratio
track.CAMERA = np.array([[track.FOCAL_PX, 0, 320.], [0, track.FOCAL_PX, 240.], [0, 0, 1.]])
track.CAMERA_AT = CAMERA.forward_m, CAMERA.lateral_m, CAMERA.height_m
track.CAMERA_PITCH = CAMERA.pitch_rad

# Along/across from the roadworks entry, length and width in metres. Longitudinal
# distances are from the 24 Dec report, lateral extents estimated from roadworks.png.
RECORDED = ((.63, .185, .11, .25), (1.13, -.245, .13, .25), (1.58, .18, .11, .24))
OFFSETS = {'recorded': 0., 'near': -.03, 'far': .03}
LIMITS = {'raised': model.RAISED, 'course': model.COURSE,
          'runtime': replace(model.RAISED, linear_slew=.25),
          'runtime-capped': replace(model.RAISED, linear=.20, linear_slew=.25),
          'capped': replace(model.RAISED, linear=.20)}
SIDES = ('left', 'right')
SIM_BARRIER = track.barrier
SIM_LIGHT = track.traffic_light
STAGES = runpy.run_path(str(ROOT / 'evidence/2026-12-03-full-lap/score_lap.py'))['STAGES']
# Round the body outwards for judging, as score_lap.py does in the Gazebo tests.
FOOTPRINT = runpy.run_path(str(ROOT / 'evidence/2026-12-02-pr13-course/score_course.py'))['FOOTPRINT']
model.BODY = tuple((axis.min(), axis.max()) for axis in FOOTPRINT.T)


def barrier(is_open):
    # Same post and flag dimensions, 21 cm past the near edge of the stop line.
    return [replace(box, x=-.621-.21) for box in SIM_BARRIER(is_open)]


class Replay(model.Model):
    def __init__(self, trial, layout):
        super().__init__(trial)
        self.detector = replace(self.detector, **CONFIG['lane_detector']['ros__parameters'])
        self.fixed[3] = replace(self.fixed[3], color=(115, 115, 115))  # grey box
        if layout != 'nominal':
            for i, (x, y, length, width) in enumerate(RECORDED):
                self.fixed[i] = replace(self.fixed[i], size=(length, width),
                                        x=model.ROADWORKS[0] - x - OFFSETS[layout],
                                        y=model.ROADWORKS[1] - y * trial.first_side)
        self.samples, self.stages = [], []
        self.green = None
        self.last_pair = None

    def controller(self):
        # lap_model constructs the section configs without running the ROS node initializer.
        node = super().controller()
        node.start_config = replace(node.start_config, stop_inside_m=LAP_STOP_INSIDE_M,
                                    braking_mps2=LAP_BRAKING_MPS2)
        node.parking_config = replace(node.parking_config, hold_s=PARK_HOLD_S)
        node.marker_colors = marker_colors(LAP['parking_marker_colors'])
        node.require_gate_confirmation = LAP['require_gate_confirmation']
        node.new_lap()
        return node

    def see(self, picture, stamp):
        # The current controller also reads the lane at the start. Apply the
        # same width timeout as node.py before publishing a new centre.
        node = self.node
        node.sensors.frame = model.LaneSample(stamp, self.time_ns, True)
        node.sensors.camera = SimpleNamespace(width=640, height=480)
        node.sensors.pictures.append((stamp, picture))
        width = None
        if self.last_pair and stamp - self.last_pair[0] <= self.detector.single_tape_timeout_s * 1e9:
            width = self.last_pair[1]
        found = model.detect(picture, self.detector, 0., width)
        if found.half_width_m is not None:
            self.last_pair = stamp, found.half_width_m
        message = model.PointStamped()
        message.header.stamp = model.Time(nanoseconds=stamp).to_msg()
        message.point.x, message.point.y, message.point.z = model.lane_middle(found, self.detector)
        node.on_center(message)

    def judge(self, boxes):
        super().judge(boxes)
        command = self.node.pub.publish.call_args
        sent = (0., 0.)  # no command until odometry
        if command:
            message = command.args[0].twist
            sent = message.linear.x, message.angular.z
        self.samples.append((self.seconds, *self.pose, *self.velocity, *sent))
        self.stages.append(self.node.stage())

    def status(self, name, value):
        super().status(name, value)
        if name == 'signal' and value == 'green' and self.green is None:
            self.green = self.seconds

    def signal(self, color):
        # Keep the original model's green at t > 2 s.
        return SIM_LIGHT('yellow' if color == 'red' and self.seconds > 1.3 else color)


def score(lap, result):
    """Keep the model's contact and lane checks. Also check the complete block rectangles."""
    t, x, y, yaw, speed, turn, v, w = np.asarray(lap.samples).T
    c, s = np.cos(yaw), np.sin(yaw)
    (rear, nose), (_, half_width) = model.BODY
    half_length = (nose - rear) / 2
    cx, cy = x + (rear + nose) * c / 2, y + (rear + nose) * s / 2
    dx = abs(c) * half_length + abs(s) * half_width
    dy = abs(s) * half_length + abs(c) * half_width

    def separation(box):
        # Separating-axis lower bound on the gap, positive only for disjoint rectangles.
        a, b = np.array(box.size) / 2
        u, v = cx - box.x, cy - box.y
        return np.maximum.reduce((
            abs(u) - a - dx, abs(v) - b - dy,
            abs(c*u+s*v) - half_length - abs(c)*a - abs(s)*b,
            abs(c*v-s*u) - half_width - abs(s)*a - abs(c)*b,
        ))

    stages = np.asarray(lap.stages)
    blocks = lap.fixed[:3]
    gap = np.min([separation(block) for block in blocks])
    result['blocks_cm'] = round(float(gap * 100), 2)
    result['travel_factor'] = round(float(lap.node.travel_factor), 5)
    result['first_ok'] = lap.node.first_block == lap.trial.first_side
    road = stages == 'roadworks'
    crossed = []
    for block in blocks:
        at = road & (abs(x-block.x) < block.size[0]/2)
        crossed.append(at.any() and ((y[at]-block.y) * (model.ROADWORKS[1]-block.y) > 0).all())
    check = dict(complete=result['passed'], lane=result['lane_cm'] > 0,
                 obstacles=result['contact'] is None and gap > 0 and separation(lap.fixed[3]).min() > 0,
                 slalom=result['first_ok'] and all(crossed))
    if lap.trial.section == 'start' and result['passed']:
        check['order'] = all(name in lap.stages for name in STAGES) and all(
            lap.stages.index(a) < lap.stages.index(b) for a, b in zip(STAGES, STAGES[1:]))
        moving = (abs(v) > .001) | (abs(w) > .001)
        still = (abs(speed) < .001) & (abs(turn) < .001)
        check['green'] = lap.green is not None and 2. < lap.green < t[moving][0]
        check['bumps_xy'] = all(
            ((stages == 'bumps') & (x > 1.75) & (abs(y-crest) < .02)).any() for crest in (-.47, .21))

        def hold(stage):
            mask = (stages == stage) & still
            begin, end = np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2).T
            if not len(begin):
                return mask, 0.
            i = (end-begin).argmax()
            window = (t >= t[begin[i]]) & (t <= t[end[i]-1])
            return window, round(float(t[window][-1] - t[window][0]), 2)

        def cm(values):
            return round(float(values.min() * 100), 2) if values.size else None

        brake, result['brake_s'] = hold('start/stopped')
        bay, result['park_s'] = hold('parking/parked')
        gate, result['gate_s'] = hold('gate/waiting_gate')
        axle = np.minimum(x - 1.12, 1.48 - x)
        result['brake_axle_cm'] = cm(axle[brake])
        check['brake'] = result['brake_s'] >= 1 and (axle[brake] > .015).all()
        body = np.minimum.reduce((cx-dx-1.12, 1.48-cx-dx, cy-dy+2.065, -1.415-cy-dy))
        result['brake_body_cm'] = cm(body[brake])
        check['brake_body'] = brake.any() and (body[brake] > .015).all()
        if brake.any():
            result['brake_from_line_s'] = round(float(t[brake][0] - t[x >= -1.26][0]), 2)

        free = 1 - lap.trial.occupied_cell
        lo, hi = [(-1.49, -.96), (-.94, -.41)][free]
        margin = np.minimum.reduce((cx-dx-lo, hi-cx-dx, cy-dy-.48, 1.17-cy-dy))
        result['bay_cm'] = cm(margin[bay])
        check['park'] = (lap.node.parking.free_cell == free and result['park_s'] >= 2
                         and (margin[bay] > .015).all()
                         and (speed[stages == 'parking/entering'] > .03).any()
                         and (speed[stages == 'parking/reversing'] < -.03).any())

        line = cx - dx + .618
        result['gate_cm'] = cm(line[gate])
        check['gate'] = False
        if gate.any():
            # In Model.run, the arm opens >3.5 s after the first waiting tick.
            opens = t[stages == 'gate/waiting_gate'][0] + model.STEP_S + model.ARM_RISES_AFTER_S
            waiting = (t >= t[gate][0]) & (t <= opens)
            check['gate'] = (not moving[waiting].any() and still[waiting].all()
                             and (line[waiting] > .015).all() and (line[waiting] <= .40).all())
        result['finish_cm'] = round(float((cx[-1]-dx[-1]+1.384) * 100), 2)
        axle_over = (stages == 'gate/to_finish') & (abs(y+1.74) < .09) & (x >= -1.384) & (c > 0)
        result['axle_from_green_s'] = round(float(t[axle_over][0] - 2.), 2) if axle_over.any() else None
        check['finish'] = axle_over.any() and still[-1] and result['finish_cm'] > 1.5 and abs(y[-1]+1.74) < .09
        result['from_green_s'] = round(float(t[stages == 'finished'][0] - 2.), 2)
        check['limit'] = result['from_green_s'] <= 240.
    result['failed'] = [name for name, ok in check.items() if not ok]
    result['ok'] = not result['failed']
    return result


def run(case):
    meshes, section, layout, first, occupied, scale, limits = case
    model.MESHES = meshes
    options = (dict(section='roadworks', place=model.ROADWORKS, last_section='parking')
               if section == 'roadworks' else {})
    trial = model.Trial(first_side=1 if first == 'left' else -1, occupied_cell=SIDES.index(occupied),
                        late_s=.05, settings=CAMERA, correct_by_blocks=LAP['correct_by_blocks'],
                        scale=scale, limits=LIMITS[limits], **options)
    lap = Replay(trial, layout)
    with patch.object(track, 'barrier', barrier), patch.object(track, 'traffic_light', lap.signal):
        result = score(lap, lap.run())
    return dict(layout=layout, first=first, occupied=occupied, scale=scale, limits=limits, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meshes', type=Path, default=model.MESHES)
    parser.add_argument('--section', choices=('lap', 'roadworks'), default='lap')
    parser.add_argument('--layout', nargs='+', choices=['nominal', *OFFSETS], default=['recorded'])
    parser.add_argument('--first', choices=SIDES)
    parser.add_argument('--occupied', choices=SIDES)
    parser.add_argument('--limits', choices=LIMITS, default='raised')
    parser.add_argument('--scale', type=float, nargs='+', default=[1.])
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if not (args.meshes / 'surface-01.stl').is_file():
        parser.error('Provide --meshes pointing to robot_bringup/worlds/autorace_2026/meshes')
    cells = [args.occupied] if args.occupied else (SIDES[:1] if args.section == 'roadworks' else SIDES)
    cases = itertools.product([args.meshes], [args.section], args.layout,
                              [args.first] if args.first else SIDES, cells, args.scale, [args.limits])
    with Pool(args.jobs) as pool:
        failed = 0
        for result in pool.imap_unordered(run, cases):
            print(json.dumps(result), flush=True)
            failed += not result['ok']
        return int(failed > 0)


if __name__ == '__main__':
    sys.exit(main())
