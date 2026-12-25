import math
from types import SimpleNamespace

import pytest
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu

from autorace_lane.section_sensors import imu_heading
from gap_scan import scan_with_gap
from sensor_messages import odometry, picture, sensors_without_ros, stamped


MS = 1_000_000
NOW = 100_000 * MS


def make_sensors(use_imu_heading):
    clock = SimpleNamespace(now=lambda: Time(nanoseconds=NOW))
    return sensors_without_ros(clock, use_imu_heading)


def autopilot_imu(yaw):
    """Orientation of a level robot as stock ArduPilot Rover 4.7.2 publishes it."""
    msg = stamped(Imu(), NOW - 10 * MS)
    msg.header.frame_id = "base_link_ned"
    q = msg.orientation
    q.x, q.y, q.z, q.w = math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)  # w, x, y, z
    return msg


def half_a_picture(stamp):
    msg = picture(stamp)
    msg.data = msg.data[:len(msg.data) // 2]
    return msg


BAD_PICTURES = pytest.mark.parametrize("bad, reason", [
    (lambda stamp: picture(stamp, covered=True), "camera_covered"),
    (half_a_picture, "incomplete_frame"), (lambda stamp: stamped(Image(), stamp), "incomplete_frame"),
])


@BAD_PICTURES
def test_robot_stands_while_the_camera_gives_no_picture_to_drive_by(bad, reason):
    sensors = make_sensors(False)
    sensors.on_image(bad(NOW - 10 * MS))
    assert sensors.readiness(NOW, NOW) == reason
    assert (sensors.camera, sensors.frame, len(sensors.pictures)) == (None, None, 0)
    sensors.on_image(picture(NOW - 5 * MS))
    assert sensors.readiness(NOW, NOW) == "scan_unavailable"  # the camera itself is fine again


@BAD_PICTURES
def test_one_bad_picture_does_not_stop_the_robot_but_a_row_of_them_does(bad, reason):
    sensors = sensors_with_a_good_scan()  # its picture is 10 ms old
    good = sensors.camera
    for age in (5, 1):
        sensors.on_image(bad(NOW - age * MS))
    assert sensors.readiness(NOW, NOW) is None
    # Nobody may look at a bad picture: without a flag in it the barrier seems to be open.
    assert sensors.camera is good and [msg for _, msg in sensors.pictures] == [good]
    assert sensors.camera_problem(NOW + 391 * MS, NOW) == reason


def test_robot_stops_when_the_camera_falls_silent():
    sensors = sensors_with_a_good_scan()  # its picture is 10 ms old
    assert sensors.camera_problem(NOW + 390 * MS, NOW + 390 * MS) is None
    assert sensors.camera_problem(NOW + 391 * MS, NOW + 391 * MS) == "stale_frame"
    assert sensors.readiness(NOW + 391 * MS, NOW + 391 * MS) == "stale_frame"
    assert sensors.camera_problem(NOW, NOW + 701 * MS) == "camera_silent"  # its clock stands


@pytest.mark.parametrize("yaw", [0., math.pi / 6, math.pi / 2, math.pi])
def test_autopilot_ned_imu_never_provides_the_heading(yaw):
    assert imu_heading(autopilot_imu(yaw)) is None
    sensors = make_sensors(True)
    sensors.on_imu(autopilot_imu(yaw))
    sensors.on_odom(odometry(NOW - 10 * MS, 0., 0., yaw))
    assert not sensors.odometry  # the robot stays put instead of driving on a false heading
    sensors.logger.warning.assert_called_once()


def test_ros_imu_orientation_provides_the_heading():
    msg = autopilot_imu(0.)
    msg.header.frame_id = "imu_link"
    q = msg.orientation
    q.x, q.y, q.z, q.w = 0., 0., math.sin(.35), math.cos(.35)
    assert imu_heading(msg) == pytest.approx(.70)


def test_odometry_without_jumps_is_passed_through():
    sensors = make_sensors(False)
    for step in range(5):
        sensors.on_odom(odometry(NOW - (500 - 50 * step) * MS, .3 + .01 * step, -.2, 3.1))
    pose = sensors.odometry[-1]
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((.34, -.2, 3.1))
    sensors.logger.warning.assert_not_called()


def test_odometry_restart_keeps_position_and_heading_without_imu():
    sensors = make_sensors(False)
    north = math.pi / 2
    for step, (x, y, yaw) in enumerate([
        (1., 2.00, north), (1., 2.01, north),  # driving along +y
        (0., 0., 0.), (.01, 0., 0.),  # the source restarts at its own origin
    ]):
        sensors.on_odom(odometry(NOW - (500 - 50 * step) * MS, x, y, yaw))
    pose = sensors.odometry[-1]
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((1., 2.02, north))
    sensors.logger.warning.assert_called_once()


def sensors_with_a_good_scan():
    sensors = make_sensors(False)
    sensors.on_image(picture(NOW - 10 * MS))
    sensors.on_odom(odometry(NOW - 250 * MS, 0., 0., 0.))
    sensors.on_scan(laser_scan(NOW - 240 * MS))
    assert sensors.readiness(NOW, NOW) is None
    return sensors


def laser_scan(stamp, blind_deg=0, towards_deg=0):
    return stamped(scan_with_gap(towards_deg, blind_deg, laser_yaw=0., rays=360), stamp)


@pytest.mark.parametrize("speed, turn", [(.3, 0.), (-.1, 0.), (.3, .8), (0., 0.)])
def test_pose_is_moved_on_to_the_present(speed, turn):
    sensors = make_sensors(False)
    start, late = 10**9, 250_000_000

    def place(seconds):
        yaw = turn * seconds
        if not turn:
            return speed * seconds, 0., yaw
        return speed / turn * math.sin(yaw), speed / turn * (1 - math.cos(yaw)), yaw

    for number in range(8):
        sensors.on_odom(odometry(start + number * 40_000_000, *place(number * .04)))
    now = start + 7 * 40_000_000 + late
    pose = sensors.pose_now(now)
    assert (pose.x, pose.y, pose.yaw) == pytest.approx(place((now - start) / 1e9), abs=.004)


def test_one_pose_or_a_gap_before_it_tells_no_motion():
    sensors = make_sensors(False)
    sensors.on_odom(odometry(10**9, 0., 0., 0.))
    assert sensors.pose_now(10**9 + 200_000_000) == sensors.odometry[-1]
    sensors.on_odom(odometry(2 * 10**9, .1, 0., 0.))
    assert sensors.pose_now(2 * 10**9 + 200_000_000) == sensors.odometry[-1]


def test_late_odometry_keeps_the_previous_scan_until_it_is_too_old():
    sensors = sensors_with_a_good_scan()
    sensors.on_scan(laser_scan(NOW - 100 * MS))  # the last pose is 150 ms older
    assert sensors.readiness(NOW, NOW) is None
    later = NOW + 170 * MS
    assert sensors.readiness(later, later) == "stale_scan"
    sensors.on_odom(odometry(NOW - 60 * MS, .05, 0., 0.))  # now the pose of the new scan is known
    assert sensors.scan.stamp == NOW - 100 * MS
    assert sensors.readiness(later, later) is None


def test_obstacle_in_a_scan_that_waits_for_its_pose_is_seen_at_once():
    sensors = sensors_with_a_good_scan()
    for age in (210, 170, 130):  # 0.25 m/s since the pose that is 250 ms old
        sensors.on_odom(odometry(NOW - age * MS, .25 * (250 - age) / 1000, 0., 0.))
    here = sensors.pose_now(NOW)
    assert here.x == pytest.approx(.0625, abs=.001)
    assert abs(sensors.points_around(here)).max() > 1.9  # only the walls 2 m away
    before = sensors.scan
    scan = laser_scan(NOW - 40 * MS)
    scan.ranges[180] = .50  # straight ahead: the ray array begins behind the robot
    sensors.on_scan(scan)
    assert sensors.scan is before  # the sections wait for the odometry
    ahead, = [x for x, y in sensors.points_around(here) if abs(y) < .01 and 0. < x < 1.]
    assert ahead == pytest.approx(.49, abs=.001)  # the robot has driven 1 cm since then
    sensors.on_odom(odometry(NOW - 40 * MS, .0525, 0., 0.))
    assert sensors.scan.stamp == NOW - 40 * MS
    ahead, = [x for x, y in sensors.points_around(sensors.odometry[-1])
              if abs(y) < .01 and 0. < x < 1.]
    assert ahead == pytest.approx(.50, abs=.001)


@pytest.mark.parametrize("age_ms", [125, 120, 60, 10])
def test_obstacle_in_a_scan_between_two_poses_is_seen_where_it_is(age_ms):
    """By the nearest pose alone it seemed 3.6 cm farther away, and the robot drove on."""
    sensors = sensors_with_a_good_scan()  # the last pose is 250 ms old
    scan = laser_scan(NOW - age_ms * MS)
    scan.ranges[180] = .30  # straight ahead
    sensors.on_scan(scan)
    sensors.on_odom(odometry(NOW, .075, 0., 0.))  # 0.30 m/s
    ahead, = [x for x, y in sensors.points_around(sensors.odometry[-1])
              if abs(y) < .01 and 0. < x < 1.]
    assert ahead == pytest.approx(.30 - .0003 * age_ms, abs=.001)


def test_pose_between_two_samples_of_the_odometry():
    sensors = make_sensors(False)
    sensors.on_odom(odometry(NOW - 200 * MS, 0., 0., 3.1))
    sensors.on_odom(odometry(NOW, -.08, .04, -3.1))  # the turn goes over 180 degrees
    pose = sensors.pose_at(NOW - 50 * MS)
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((-.06, .03, 3.1 + .75 * (math.tau - 6.2)))
    pose = sensors.pose_at(NOW - 900 * MS)  # before the odometry has begun
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((0., 0., 3.1))
    pose = sensors.pose_at(NOW + 25 * MS)  # after the last sample: the motion goes on
    assert (pose.x, pose.y) == pytest.approx((-.09, .04), abs=.001)


def test_gap_behind_counts_before_the_pose_of_its_scan_is_known():
    sensors = sensors_with_a_good_scan()
    sensors.on_scan(laser_scan(NOW - 20 * MS, blind_deg=100, towards_deg=180))
    assert sensors.scan.stamp != NOW - 20 * MS
    assert not sensors.shows_the_way(-.06, 0.)
    assert sensors.shows_the_way(.10, 0.)


@pytest.mark.parametrize("late_ms", [250, 298])
def test_odometry_that_is_always_late_still_places_scans_and_pictures(late_ms):
    """Scans and pictures come at once, the odometry so long after the time of its stamp."""
    sensors = sensors_with_a_good_scan()
    seen = scans = last = 0
    for step in range(1, 41):  # 50 Hz
        now = NOW + 20 * step * MS
        sensors.steady = sensors.clock = SimpleNamespace(now=lambda now=now: Time(nanoseconds=now))
        if step % 5 == 0:
            sensors.on_scan(laser_scan(now))
            sensors.on_image(picture(now))
        before = sensors.scan.stamp
        sensors.on_odom(odometry(now - late_ms * MS, .001 * step, 0., 0.))
        scans += sensors.scan.stamp != before
        if step > 20:  # the first scan of the test is older than all that follow
            # The control tick may come just before the next sample too.
            assert sensors.readiness(now, now) is None
            assert sensors.readiness(now + 19 * MS, now + 19 * MS) is None
        sample = sensors.picture(last, now)
        if sample is not None:
            last, _, pose = sample
            seen += 1
            assert abs(pose.stamp - last) <= 40 * MS
    assert seen >= 6
    assert scans >= 5


@pytest.mark.parametrize("gap_ms, step_m, travelled", [
    (2_500, .25, True),  # the link was lost, the robot drove on at 0.10 m/s
    (3_000, .30, True),
    (1_000, .45, False),  # farther than it can drive in that time
    (3_000, .80, False),
    (8_000, .30, True),  # it drove for the first 3 s
    (8_000, .60, False),
])
def test_travel_during_a_lost_link_is_counted(gap_ms, step_m, travelled):
    sensors = make_sensors(False)
    sensors.on_odom(odometry(NOW - (gap_ms + 50) * MS, 0., 0., 0.))
    sensors.on_odom(odometry(NOW - 50 * MS, step_m, 0., 0.))
    assert sensors.odometry[-1].x == pytest.approx(step_m if travelled else 0.)


def test_odometry_that_begins_at_zero_again_has_been_restarted():
    sensors = make_sensors(False)
    sensors.on_odom(odometry(NOW - 9_000 * MS, .10, 0., 0.))
    sensors.on_odom(odometry(NOW - 8_950 * MS, .12, 0., 0.))
    sensors.on_odom(odometry(NOW - 100 * MS, 0., 0., 0.))
    sensors.on_odom(odometry(NOW - 50 * MS, .01, 0., 0.))
    assert sensors.odometry[-1].x == pytest.approx(.13)


def test_restarted_odometry_is_noticed_by_its_heading_too():
    sensors = make_sensors(False)
    for step, yaw in enumerate((.50, .52, 0., .02)):
        sensors.on_odom(odometry(NOW - (500 - 50 * step) * MS, .01, 0., yaw))
    assert sensors.odometry[-1].yaw == pytest.approx(.54)
    sensors.logger.warning.assert_called_once()


def test_far_walls_do_not_stop_the_robot():
    sensors = sensors_with_a_good_scan()
    scan = laser_scan(NOW - 100 * MS, blind_deg=20)  # as in the hall: a gap ahead,
    scan.ranges = [r if i % 3 else math.nan for i, r in enumerate(scan.ranges)]  # a third is lost
    sensors.on_scan(scan)
    sensors.on_odom(odometry(NOW - 100 * MS, 0., 0., 0.))
    assert sensors.scan.stamp == NOW - 100 * MS
    assert sensors.readiness(NOW, NOW) is None


@pytest.mark.parametrize("blind_deg, towards_deg, stops", [
    (34, 0, False), (51, 0, False),  # far walls, measured on the robot
    (53, 0, False), (57, 0, True), (100, 0, True),
    (180, 90, True), (180, -90, True),  # the lidar is covered on one side
])
def test_blind_scan_stops_the_robot_at_once(blind_deg, towards_deg, stops):
    sensors = sensors_with_a_good_scan()
    sensors.on_odom(odometry(NOW - 110 * MS, 0., 0., 0.))
    sensors.on_scan(laser_scan(NOW - 100 * MS, blind_deg=blind_deg, towards_deg=towards_deg))
    assert sensors.readiness(NOW, NOW) == ("scan_unavailable" if stops else None)


def test_blind_scan_stops_the_robot_before_its_pose_is_known():
    sensors = sensors_with_a_good_scan()
    sensors.on_scan(laser_scan(NOW - 20 * MS, blind_deg=100))
    assert sensors.readiness(NOW, NOW) == "scan_unavailable"


@pytest.mark.parametrize("towards, sees_behind", [(-115, True), (90, True), (180, False)])
def test_gap_that_is_not_ahead_does_not_stop_the_robot(towards, sees_behind):
    sensors = sensors_with_a_good_scan()
    assert sensors.shows_the_way(-.06, 0.)
    sensors.on_scan(laser_scan(NOW - 20 * MS, blind_deg=100, towards_deg=towards))
    sensors.on_odom(odometry(NOW - 20 * MS, 0., 0., 0.))  # until now the scan had no pose
    assert sensors.scan.stamp == NOW - 20 * MS
    assert sensors.readiness(NOW, NOW) is None
    assert sensors.shows_the_way(.10, .30)
    assert sensors.shows_the_way(0., 0.)
    # The tail leads when the robot backs up, and it swings when the robot turns on the spot.
    assert sensors.shows_the_way(-.06, 0.) is sees_behind
    assert sensors.shows_the_way(0., .30) is sees_behind


def test_late_scan_does_not_replace_a_newer_one():
    sensors = sensors_with_a_good_scan()
    sensors.on_scan(laser_scan(NOW - 100 * MS))
    sensors.on_scan(laser_scan(NOW - 150 * MS))
    sensors.on_odom(odometry(NOW - 100 * MS, 0., 0., 0.))
    assert sensors.scan.stamp == NOW - 100 * MS
    # A blind scan stays in force too, whatever comes or waits for its pose.
    sensors.on_scan(laser_scan(NOW - 40 * MS))
    sensors.on_scan(laser_scan(NOW - 20 * MS, blind_deg=100))
    sensors.on_scan(laser_scan(NOW - 50 * MS))
    sensors.on_odom(odometry(NOW - 20 * MS, 0., 0., 0.))
    assert sensors.readiness(NOW, NOW) == "scan_unavailable"


def test_scan_from_the_future_stops_the_robot_until_the_next_one():
    sensors = sensors_with_a_good_scan()
    sensors.on_scan(laser_scan(NOW + 2_000 * MS))
    assert sensors.readiness(NOW, NOW) == "scan_unavailable"
    sensors.on_scan(laser_scan(NOW - 230 * MS))
    assert sensors.readiness(NOW, NOW) is None


def test_scan_that_does_not_cover_a_sector_is_blind_there():
    sensors = sensors_with_a_good_scan()
    scan = laser_scan(NOW - 230 * MS)
    scan.angle_min, scan.ranges = math.radians(50), [2.] * 261  # 50 to 310 degrees
    sensors.on_scan(scan)
    assert sensors.readiness(NOW, NOW) == "scan_unavailable"


def test_fast_camera_and_late_odometry_still_give_pictures():
    """30 frames a second, and the odometry comes 285 ms late."""
    sensors = sensors_with_a_good_scan()
    seen = last = 0
    for step in range(1, 1001):
        now = NOW + step * MS
        sensors.steady = sensors.clock = SimpleNamespace(now=lambda now=now: Time(nanoseconds=now))
        if step % 33 == 0:
            sensors.on_image(picture(now))
        if step % 20 == 0:
            sensors.on_odom(odometry(now - 285 * MS, .001 * step, 0., 0.))
        if step % 50 == 0:
            sample = sensors.picture(last, now)
            if sample is not None:
                last, seen = sample[0], seen + 1
    assert seen > 10


@pytest.mark.parametrize("ages_ms, warns", [
    ([298] * 60, False), ([350] * 30, False), ([310] * 60, True), (([350] * 30 + [100]) * 3, False),
])
def test_odometry_stamps_that_stay_old_are_reported(ages_ms, warns):
    sensors, time = make_sensors(False), SimpleNamespace(now=NOW)
    sensors.steady = sensors.clock = SimpleNamespace(now=lambda: Time(nanoseconds=time.now))
    for age in [100, *ages_ms]:
        time.now += 50 * MS
        sensors.on_odom(odometry(time.now - age * MS, 0., 0., 0.))
    assert sensors.logger.warning.called == warns
