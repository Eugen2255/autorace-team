"""Stop-line detection, observed gate release and final U-turn for AutoRace 2026."""

from collections import deque
from dataclasses import dataclass
import math
from statistics import median

import cv2
import numpy as np

from .camera_model import CameraModel
from .lane_axis import LaneAxis


@dataclass(frozen=True)
class GateFinishConfig:
    approach_limit_m: float = .495
    # Near edge of the stop line in the section frame, from the track model. No other line
    # crosses this lane, so a line seen up to stop_line_search_m away from there is this one.
    stop_line_m: float = .621
    stop_line_search_m: float = .25
    # The middle of the lane seen farther than this from the expected one is a wrong reading.
    lane_search_m: float = .15
    stop_standoff_m: float = .135
    approach_speed_mps: float = .092
    finish_speed_mps: float = .105
    arc_start_m: float = 1.72
    arc_radius_m: float = .4175
    finish_x_m: float = 1.05
    max_angular_rps: float = .75
    arm_x_m: float = 1.02  # the arm of the barrier in the simulator, 38 cm behind the stop line

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Gate parameters must be positive and finite")
        if max(self.approach_limit_m, self.finish_x_m) >= self.arc_start_m:
            raise ValueError("The stop and finish must lie ahead of the U-turn interconnection")


# The stop line is 38 mm thick. The strokes of the word painted 13 cm before it are 10 mm
# thick, and close to the camera they merge into a white band too.
MIN_LINE_THICKNESS_M = .02
LINE_HSV = (0, 0, 130), (179, 50, 255)
# Slopes of the line in the picture that are tried. A robot turned by 5 degrees sees the line
# with a slope of 0.03 far away and of 0.06 close to it.
LINE_SLOPES = 0., -.03, .03, -.06, .06, -.09, .09


def stop_line_distance(bgr, camera=CameraModel()):
    """Project the nearest edge of a wide white transverse marking."""
    h, w = bgr.shape[:2]
    top = int(.55 * h)
    roi = bgr[top:int(.98 * h), int(.27 * w):int(.73 * w)]
    white = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), *LINE_HSV)
    height, width = white.shape
    widest, distance = 0, None
    for slope in LINE_SLOPES:
        # Turned back by the slope about the middle column, the line lies along the rows.
        level = white if not slope else cv2.warpAffine(
            white, np.float32([[1, 0, 0], [-slope, 1, slope * width / 2]]), (width, height),
            flags=cv2.INTER_NEAREST)
        rows = np.flatnonzero((level != 0).mean(axis=1) >= .75)
        for band in reversed(np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)):
            if len(band) < 6 or band[-1] >= height - 2:
                continue
            near, far = (camera.road_point(.5, (row + top + .5) / h, h / w)
                         for row in (band[-1], band[0]))
            if near and far and far[0] - near[0] >= MIN_LINE_THICKNESS_M:
                if len(band) > widest:
                    widest, distance = len(band), near[0]
                break
    return distance if distance is not None and .11 <= distance <= .67 else None


def gate_position(bgr):
    """Recognize the red flag lowered across the lane ("closed") or raised at its post ("open").

    With something red in both places the answer is "both": either may be another red thing.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    flag = cv2.inRange(hsv, (0, 135, 65), (14, 255, 255))
    flag |= cv2.inRange(hsv, (170, 135, 65), (179, 255, 255))
    low = flag[int(.26*h):int(.47*h), int(.30*w):int(.56*w)]
    high = flag[int(.01*h):int(.24*h), int(.56*w):int(.87*w)]

    def largest(roi):
        _, _, components, _ = cv2.connectedComponentsWithStats(roi)
        return max(components[1:, cv2.CC_STAT_AREA], default=0)

    floor = max(14, 180 * w * h / (640 * 480))
    lowered, raised = largest(low) >= floor, largest(high) >= floor
    if lowered:
        return "both" if raised else "closed"
    return "open" if raised else None


# On the real track the flag has red and white stripes. The red of a raised flag is paler: there it
# has a saturation of 110, a lowered one 140-200.
STRIPE_RED_HSV = ((0, 95, 90), (10, 255, 255)), ((165, 95, 90), (179, 255, 255))
WHITE_SATURATION, WHITE_SHARE = 70, .8  # at most; and at least so bright as the red beside it
MIN_STRIPE_PX = 45  # in a picture of 640 x 480, as the areas in gate_position()
MAX_STRIPES = 24  # the largest red spots that are looked at


def flag_stripes(bgr):
    """Mask of the red stripes with a white one beside them and another red one behind that."""
    height, width = bgr.shape[:2]
    scale = width * height / (640 * 480)
    hsv = cv2.cvtColor(bgr[:int(.62 * height)], cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, *STRIPE_RED_HSV[0]) | cv2.inRange(hsv, *STRIPE_RED_HSV[1])
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, centres = cv2.connectedComponentsWithStats(red)
    areas = stats[:, cv2.CC_STAT_AREA]
    lengths = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(axis=1)
    spots = 1 + np.argsort(-areas[1:])[:MAX_STRIPES]
    spots = spots[areas[spots] >= MIN_STRIPE_PX * scale]
    stripes = set()
    for number, one in enumerate(spots):
        for other in spots[number + 1:]:
            step = centres[other] - centres[one]
            if (areas[other] < .3 * areas[one]
                    or np.hypot(*step) > 1.6 * max(lengths[one], lengths[other])):
                continue
            x, y = np.round(centres[one] + step * np.linspace(0, 1, 21)[:, None]).astype(int).T
            spot = labels[y, x]
            _, saturation, brightness = hsv[y, x].T
            between = (spot != one) & (spot != other)
            if np.count_nonzero(between) < 4 or between.all() or spot[between].any():
                continue
            white = ((saturation[between] <= WHITE_SATURATION)
                     & (brightness[between] >= WHITE_SHARE * brightness[~between].mean()))
            if white.mean() >= .6:
                stripes |= {one, other}
    mask = np.zeros((height, width), dtype=bool)
    mask[:len(labels)] = np.isin(labels, list(stripes))
    return mask


def striped_flag_position(bgr):
    """Tell the same as gate_position() by the stripes alone: a red bag or a hand has none.

    So the place of the lowered flag may be wider here. A raised one may be cut by the edge of
    the picture into small pieces, therefore they count together.
    """
    h, w = bgr.shape[:2]
    stripes = flag_stripes(bgr)
    floor = max(14, 180 * w * h / (640 * 480))
    lowered = np.count_nonzero(stripes[int(.26*h):, int(.20*w):int(.70*w)]) >= floor
    raised = np.count_nonzero(stripes[:int(.24*h), int(.56*w):int(.87*w)]) >= floor
    if lowered:
        return "both" if raised else "closed"
    return "open" if raised else None


# The arm is 38 cm behind the stop line in the simulator and was 21 cm behind it on the real track.
# Nothing else stands in the lane there.
ARM_BEHIND_LINE_M = .10, .52


def arm_in_scan(points, config):
    """Progress at which the lidar sees the flag of the lowered arm, None if it is not there.

    The points are in the lane's frame. The arm itself is below the scan plane. Its flag reaches
    the plane and stands in the lane; the post beside the lane does not count.
    """
    x, y = points.T
    near, far = (config.stop_line_m + behind for behind in ARM_BEHIND_LINE_M)
    flag = (x >= near) & (x <= far) & (abs(y) <= .16)
    return float(np.median(x[flag])) if np.count_nonzero(flag) >= 2 else None


def final_route(config):
    """Sample the two straights and the local left U-turn."""
    spacing = .008
    straight = np.linspace(0., config.arc_start_m, math.ceil(config.arc_start_m / spacing)+1)
    arc_length = math.pi * config.arc_radius_m
    arc = np.linspace(0., math.pi, math.ceil(arc_length / spacing)+1)[1:]
    back_length = config.arc_start_m - config.finish_x_m
    back = np.linspace(0., back_length, math.ceil(back_length / spacing)+1)[1:]
    return np.vstack((
        np.column_stack((straight, np.zeros_like(straight), np.zeros_like(straight),
                         np.zeros_like(straight), straight)),
        np.column_stack((
            config.arc_start_m + config.arc_radius_m * np.sin(arc),
            config.arc_radius_m * (1-np.cos(arc)), arc, np.full_like(arc, 1/config.arc_radius_m),
            config.arc_start_m + config.arc_radius_m*arc,
        )),
        np.column_stack((
            config.arc_start_m-back, np.full_like(back, 2*config.arc_radius_m),
            np.full_like(back, math.pi), np.zeros_like(back),
            config.arc_start_m+arc_length+back,
        )),
    ))


# How long the way must look free before the robot drives on, seconds.
MIN_STOP_S = .75
OPEN_S = .4  # the closed arm was seen, now the flag is up
LIDAR_FREE_S = 3.  # the lidar saw the flag and it has gone
FLAG_GONE_S = 3.  # the closed arm was seen, now no flag is seen at all
# The judge lifts the arm 3-4 s after the stop. A robot that has never seen it lowered waits
# until the arm is up for certain: standing here to the end costs the finish as well.
NEVER_CLOSED_S, SURELY_OPEN_S = 6., 1.
STRIPED_S = .3  # the lowered flag has shown its stripes: from now on only they count as the flag
NOTHING_SEEN_S = 12.
RECENT_S = 3.  # so long the lowered arm counts after a sensor has seen it last
DOUBTED_S = 20.  # so long one sensor sees the arm against the other one before the robot goes
# The reasons to go against one of the sensors: afterwards it does not stop the robot again.
CAMERA_DOUBTED = "the flag is up and has left the scans, the camera sees something red in the lane"
LIDAR_DOUBTED = "the camera sees that the arm is up, the lidar sees something else"
# If one sensor alone has turned the robot back from under the arm so many times, and the other
# one sees at the line that the arm is up, the first one is mistaken: it does not count any more.
FALSE_RETURNS = 2
LAST_READINGS = 6
# The arm may come down again. Closer to it than this the camera is too slow to stop the robot
# in time, and the scans stop it as for every obstacle on its way.
LAST_STOP_M = .20

BEHIND_AXLE_M = .25  # the rear of the robot with some margin
MIN_SPEED_MPS = .04  # slower than this the motors may not turn at all
BACK_MPS = .08  # back to the stop line, if the arm has come down again
REACH_M, WIDE_REACH_M, BACK_ON_ROUTE_M = .18, .35, .08


class Run:
    """An unbroken run of the same observation, measured by the stamps of its samples."""

    MAX_GAP_NS = 1_200_000_000  # also a camera that gives one frame a second is of use

    def __init__(self):
        self.clear()

    def clear(self):
        self.first = self.last = None
        self.count = 0

    def go_on(self, seen, stamp):
        """Add a sample that shows the same, or end the run."""
        if seen:
            self.add(stamp)
        else:
            self.clear()

    def add(self, stamp):
        if self.last is not None and stamp <= self.last:
            return
        if self.last is None or stamp - self.last > self.MAX_GAP_NS:
            self.first, self.count = stamp, 0
        self.last = stamp
        self.count += 1

    def is_recent(self, now):
        return self.count > 0 and now - self.last < RECENT_S * 1e9

    def lasts(self, seconds, now):
        return (self.count >= 3 and self.last - self.first >= seconds * 1e9
                and now - self.last <= self.MAX_GAP_NS)


class GateFinish:
    """Drive the last section in the frame of the lane that the camera sees.

    The estimated place has drifted by now. The middle of the straight lane before the gate
    gives the axis of the section, and the stop line gives the progress along it.
    """

    def __init__(self, config):
        self.config = config
        self.stage = "approach"
        self.line_estimates = deque(maxlen=3)
        self.line_seen = False
        self.closed_seen = self.arm_seen = False  # by the camera and by the lidar
        self.closed_seen_here = False  # by the camera from the place where the robot stands
        self.arm_x = config.arm_x_m  # until the lidar sees where it is
        self.stop_progress = config.approach_limit_m
        self.shift = 0.  # correction of the progress by the stop line
        self.lane = LaneAxis(config.lane_search_m)
        self.stopped_ns = None  # the stop at the line
        # The camera's frames: red in the lane, only at the post, not in the lane, in both places.
        self.closed, self.opened, self.not_closed, self.both = Run(), Run(), Run(), Run()
        # The first ones again, but frames without the arm between them do not begin a new run.
        self.lowered, self.lowered_here = Run(), Run()
        # Once the flag has shown its stripes, nothing else that is red counts as the flag.
        self.flag_is_striped = False
        self.striped_low, self.striped_high = Run(), Run()
        self.arm, self.free = Run(), Run()  # the lidar's scans: the arm is there, it is not
        # The arm in two or more scans in a row, which one without it does not make forgotten.
        self.arm_twice = Run()
        self.released_by = None
        # Whether each sensor has seen the lowered arm in its last readings since the release.
        self.lately = {name: deque(maxlen=LAST_READINGS) for name in ("camera", "lidar")}
        self.seen_back_by = set()  # sensors that have seen the arm come down again
        self.returns = {"camera": 0, "lidar": 0}  # because of this sensor alone
        self.doubted = set()  # sensors that do not turn the robot back any more
        self.route = final_route(config)
        self.index = 0
        self.reach = REACH_M

    def is_past_the_arm(self):
        """Whether the whole robot has left the barrier behind."""
        return (self.stage == "to_finish"
                and self.route[self.index, 4] >= self.arm_x + BEHIND_AXLE_M)

    def watches_the_arm(self):
        """Whether the arm still decides: at the line and while the robot can stop before it."""
        return self.stage in ("waiting_gate", "backing_up") or (
            self.stage == "to_finish"
            and self.route[self.index, 4] <= self.arm_x - LAST_STOP_M)

    def learn_the_stripes(self, position, stamp):
        """Notice that this flag is striped, lowered or, as seen from the line, raised."""
        self.striped_low.go_on(position in ("closed", "both"), stamp)
        self.striped_high.go_on(position == "open" and self.stage == "waiting_gate", stamp)
        self.flag_is_striped |= (self.striped_low.lasts(STRIPED_S, stamp)
                                 or self.striped_high.lasts(SURELY_OPEN_S, stamp))

    def observe(self, distance, position, progress, stamp, by_stripes=None):
        """Take a frame: the flag by its colour and by its stripes. Return where it is."""
        self.observe_line(distance, progress)
        if self.stage != "approach" and not self.watches_the_arm():
            return position
        self.learn_the_stripes(by_stripes, stamp)
        if self.flag_is_striped:
            position = by_stripes
        lowered = position in ("closed", "both")
        self.lately["camera"].append(lowered)
        if lowered:
            self.lowered.add(stamp)
            self.closed_seen |= self.lowered.lasts(.1, stamp)
        if self.is_from_before_the_stop(stamp):
            return position
        if lowered and self.stage == "waiting_gate":
            self.lowered_here.add(stamp)
            self.closed_seen_here |= self.lowered_here.lasts(.1, stamp)
        self.closed.go_on(lowered, stamp)
        self.not_closed.go_on(not lowered, stamp)
        self.opened.go_on(position == "open", stamp)
        self.both.go_on(position == "both", stamp)
        return position

    def observe_arm(self, points, stamp):
        """Look for the lowered arm in a scan given in the estimated frame of the section."""
        # On the approach the place of the arm is known as soon as the stop line is seen.
        if not (self.watches_the_arm() or self.stage == "approach" and self.line_seen):
            return
        place = arm_in_scan(self.lane.points(points) + (self.shift, 0.), self.config)
        lowered = place is not None
        self.arm_x = place if lowered else self.arm_x
        self.lately["lidar"].append(lowered)
        self.arm.go_on(lowered, stamp)
        if self.arm.count > 1:  # a single one may be false
            self.arm_twice.add(stamp)
        self.arm_seen |= self.arm_twice.lasts(.1, stamp)
        if not self.is_from_before_the_stop(stamp):
            self.free.go_on(not lowered, stamp)

    def is_from_before_the_stop(self, stamp):
        """Such a late sample may show that the arm was there, but not that it has gone."""
        return self.stopped_ns is not None and stamp < self.stopped_ns

    def stop_at_the_gate(self, now):
        self.stage = "waiting_gate"
        self.stopped_ns = now
        # What has been seen on the way was seen from another place.
        for run in (self.closed, self.not_closed, self.opened, self.both, self.lowered_here,
                    self.free):
            run.clear()
        return 0., 0., "waiting_gate"

    def observe_line(self, distance, progress):
        if self.stage not in ("approach", "waiting_gate"):
            return
        c = self.config
        if distance is not None and abs(progress + distance - c.stop_line_m) <= c.stop_line_search_m:
            self.line_estimates.append(progress + distance)
            if len(self.line_estimates) == self.line_estimates.maxlen and (
                max(self.line_estimates) - min(self.line_estimates) <= .027
            ):
                self.line_seen = True
                if self.stage == "approach":
                    self.shift = c.stop_line_m - median(self.line_estimates)
                    self.stop_progress = min(c.approach_limit_m, c.stop_line_m - c.stop_standoff_m)
        else:
            self.line_estimates.clear()

    def way_is_free(self, now):
        """Decide by the camera and the lidar whether the arm is up; return the reason.

        While a sensor sees the lowered arm, the robot stands. Only the raised flag outweighs
        that, and only after a long wait. Something red at the post is no proof: on the real
        track the camera saw it there most of the time that the arm was down.
        If no sensor sees the arm now but one of them has, it must be seen to go, and from the
        same place: the flag leaves the picture as the robot drives too. A sensor may also miss
        the arm for a moment. So without the raised flag each sensor that has seen the arm must
        have lost it for long, not only one of them.
        These waits have no limit, because time alone never sends the robot under a lowered arm.
        If nobody has seen the arm, the wait ends.
        """
        waited = (now - self.stopped_ns) / 1e9
        if waited < MIN_STOP_S:
            return None
        if self.closed.is_recent(now):
            return CAMERA_DOUBTED if (
                self.arm_seen and self.free.lasts(DOUBTED_S, now)
                and self.both.lasts(DOUBTED_S, now)) else None
        surely_open = self.opened.lasts(SURELY_OPEN_S, now)
        if self.arm.count:
            return LIDAR_DOUBTED if (
                surely_open and self.arm.lasts(DOUBTED_S, now)
                and self.not_closed.lasts(DOUBTED_S, now)) else None
        seen_lately = self.lowered.is_recent(now) or self.arm_twice.is_recent(now)
        if self.closed_seen_here or self.arm_seen:
            if self.opened.lasts(OPEN_S, now):
                return "the flag is up"
            if self.arm_seen:
                if self.free.lasts(LIDAR_FREE_S, now) and not seen_lately:
                    return "the lidar no longer sees the arm"
            elif self.not_closed.lasts(FLAG_GONE_S, now) and not seen_lately:
                return "the flag has left the lane"
        elif self.closed_seen:
            if surely_open:
                return "the flag is up"
        elif waited >= NEVER_CLOSED_S and surely_open:
            return "the flag is up, the closed arm was not seen"
        elif waited >= NOTHING_SEEN_S and not seen_lately and (
                self.not_closed.lasts(FLAG_GONE_S, now) or self.free.lasts(LIDAR_FREE_S, now)):
            return "no arm was seen at all"
        return None

    def note_the_arm(self):
        """Remember which sensors have seen the arm down again since the robot was released.

        One reading may be false: two in a row are needed, or half of the last ones.
        """
        self.seen_back_by |= {
            name for name, readings in self.lately.items()
            if all(list(readings)[-2:]) and len(readings) > 1 or 2 * sum(readings) >= LAST_READINGS
        } - self.doubted

    def release(self, now):
        """The reason to drive on, or None; what one sensor alone gets wrong is not trusted."""
        if self.seen_back_by:
            self.note_the_arm()  # the other sensor may see it only from the line
        reason = self.way_is_free(now)
        if reason is None:
            return None
        doubted = {CAMERA_DOUBTED: "camera", LIDAR_DOUBTED: "lidar"}.get(reason)
        alone = min(self.seen_back_by) if len(self.seen_back_by) == 1 else None
        if alone and doubted is None and self.returns[alone] + 1 >= FALSE_RETURNS:
            # The lidar can only tell this if it sees the arm at all.
            arm_has_gone = self.arm_seen and self.free.lasts(LIDAR_FREE_S, now)
            flag_is_up = self.opened.lasts(SURELY_OPEN_S, now)
            if arm_has_gone if alone == "camera" else flag_is_up:
                doubted = alone
            elif (now - self.stopped_ns) / 1e9 < NOTHING_SEEN_S:
                return None
        if alone:
            self.returns[alone] += 1
        if doubted:
            self.doubted.add(doubted)
        self.seen_back_by.clear()
        for readings in self.lately.values():
            readings.clear()  # from now on only new ones count
        return reason

    def arm_came_back(self):
        self.note_the_arm()
        return bool(self.seen_back_by)

    def aligned(self, pose):
        """Pose in the frame of the lane: y = 0 is its middle, the stop line is at stop_line_m."""
        x, y, yaw = self.lane.pose(pose)
        return x + self.shift, y, yaw

    def search_wider(self):
        """Look for the nearest place of the whole route that is still ahead."""
        self.reach = WIDE_REACH_M

    def angular(self, yaw, heading, curvature, speed, cross_error):
        correction = 2.6 * math.remainder(heading - yaw, math.tau) - 5.5 * cross_error
        return float(np.clip(speed * curvature + correction,
                             -self.config.max_angular_rps, self.config.max_angular_rps))

    def route_command(self, pose):
        c = self.config
        x, y, yaw = pose
        start = max(0, self.index - 3)
        window = self.route[start:self.index + 30] if self.reach == REACH_M else self.route[start:]
        errors = np.linalg.norm(window[:, :2] - (x, y), axis=1)
        nearest = int(errors.argmin())
        if errors[nearest] > self.reach:
            return 0., 0., "off_route"
        if errors[nearest] <= BACK_ON_ROUTE_M:
            self.reach = REACH_M
        self.index = max(self.index, start + nearest)
        rx, ry, target_yaw, curvature, distance = self.route[self.index]
        if target_yaw > 3.05 and x <= c.finish_x_m + .007:
            self.stage = "finished"
            return 0., 0., "finished"
        speed = min(c.finish_speed_mps, max(MIN_SPEED_MPS, 2 * (self.route[-1, 4] - distance)))
        cross_error = -math.sin(target_yaw)*(x-rx) + math.cos(target_yaw)*(y-ry)
        return speed, self.angular(yaw, target_yaw, curvature, speed, cross_error), "forwarding"

    def command(self, pose, now):
        x, y, yaw = self.aligned(pose)
        c = self.config
        if self.stage == "approach":
            remaining = self.stop_progress - x
            if remaining <= .006:
                return self.stop_at_the_gate(now)
            speed = min(c.approach_speed_mps, max(MIN_SPEED_MPS, 1.8 * remaining))
            return speed, self.angular(yaw, 0., 0., speed, y), "forwarding"
        if self.stage == "waiting_gate":
            self.released_by = self.release(now)
            if self.released_by:
                self.stage = "to_finish"
                self.index = int(np.argmin((self.route[:, 0]-x)**2 + (self.route[:, 1]-y)**2))
            return 0., 0., "waiting_gate"
        if self.stage == "finished":
            return 0., 0., "finished"
        if self.watches_the_arm() and self.arm_came_back():
            # So close to the arm the camera may not see its flag, whether it is up or down.
            self.stage = "backing_up"
        if self.stage == "backing_up":
            remaining = x - self.stop_progress
            if remaining <= .006:
                return self.stop_at_the_gate(now)
            speed = -min(BACK_MPS, max(MIN_SPEED_MPS, 1.8 * remaining))
            return speed, self.angular(yaw, 0., 0., speed, -y), "backing_up"
        return self.route_command((x, y, yaw))
