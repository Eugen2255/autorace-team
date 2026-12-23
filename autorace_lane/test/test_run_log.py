from pathlib import Path

import pytest

from autorace_lane.run_log import RunLog, log_path


@pytest.fixture
def lines():
    return []


@pytest.fixture
def log(lines):
    log = RunLog(lines.append)
    log.on_status("disabled", 0.)
    log.on_place(0., 0., 0., 0.)
    return log


def drive(log, begin, end, speed=.2, asks=True):
    """Commands at 20 Hz, odometry and the node's timer at 10 Hz."""
    x = log.place[0]
    for i in range(round((end - begin) * 20)):
        now = begin + i * .05
        log.on_command(speed if asks else 0., 0., now)
        if i % 2 == 0:
            log.on_place(x + speed * i * .05, 0., 0., now)
            log.on_tick(now)


def found(lines, text):
    return [line for line in lines if text in line]


def test_summary_counts_the_stops_of_an_attempt_by_reason(log, lines):
    log.on_status("waiting_green", 10.)
    log.on_status("forwarding", 13.)
    drive(log, 13., 15.)
    for start in (15., 17.):
        log.on_status("stale_frame", start)
        log.on_status("forwarding", start + .5)
    log.on_status("finished", 20.)
    log.on_status("disabled", 60.)
    log.close(61.)

    assert len(found(lines, "=== Attempt 1 begins")) == 1
    end, = found(lines, "=== Attempt 1 ended: finished")
    assert "10.0 s" in end
    assert "0.38 m" in end
    assert found(lines, "waiting_green: 1 x, 3.0 s")
    assert found(lines, "stale_frame: 2 x, 1.0 s")
    assert not found(lines, "forwarding:")


def test_sensor_fault_after_the_finish_does_not_begin_another_attempt(log, lines):
    log.on_status("forwarding", 1.)
    log.on_status("finished", 5.)
    log.on_status("stale_scan", 6.)
    log.on_status("finished", 7.)
    assert len(found(lines, "begins")) == len(found(lines, "ended")) == 1
    log.on_status("disabled", 8.)
    log.on_status("waiting_green", 9.)
    assert found(lines, "=== Attempt 2 begins")


@pytest.mark.parametrize("stage_first", [True, False])
def test_new_lap_right_after_the_finish_is_another_attempt(log, lines, stage_first):
    log.on_stage("start/waiting_green", 0.)
    log.on_status("waiting_green", 1.)
    log.on_stage("finished", 90.)
    log.on_status("finished", 91.)
    changes = [lambda: log.on_stage("start/waiting_green", 200.),
               lambda: log.on_status("waiting_green", 200.)]
    for change in changes if stage_first else changes[::-1]:
        change()
    assert len(found(lines, "begins")) == 2
    log.on_status("forwarding", 203.)
    drive(log, 203., 205.)
    log.on_status("finished", 210.)
    end, = found(lines, "=== Attempt 2 ended: finished")
    assert "10.0 s" in end
    assert len(found(lines, "begins")) == 2


@pytest.mark.parametrize("stage_first", [True, False])
@pytest.mark.parametrize("last", ["finished", "stale_scan"])
def test_disabling_after_the_finish_is_not_an_attempt(log, lines, stage_first, last):
    log.on_status("forwarding", 1.)
    log.on_status("finished", 5.)
    log.on_status(last, 6.)
    changes = [lambda: log.on_stage("start/waiting_green", 8.),
               lambda: log.on_status("disabled", 8.)]
    for change in changes if stage_first else changes[::-1]:
        change()
    assert len(found(lines, "begins")) == 1


def test_robot_that_stands_although_asked_to_drive_is_reported_once(log, lines):
    log.on_mode(15, True, .5)
    log.on_status("forwarding", 1.)
    drive(log, 1., 3.)
    assert not found(lines, "STANDS")
    place = log.place
    log.on_mode(4, True, 3.)
    for i in range(200):
        log.on_command(.2, 0., 3. + i * .05)
        log.on_place(place[0] + .001, place[1], place[2], 3. + i * .05)
        log.on_tick(3. + i * .05)
    line, = found(lines, "STANDS")
    assert "mode 4" in line
    drive(log, 13., 14.)
    again, = found(lines, "MOVES AGAIN")
    assert 9.5 < float(again.split("for ")[1].split()[0]) < 10.5
    log.close(14.)
    assert found(lines, "STOOD although asked to drive: 1 x")


@pytest.mark.parametrize("asks, turns", [(False, False), (True, True)])
def test_a_commanded_stop_and_a_slow_turn_are_not_reported(log, lines, asks, turns):
    log.on_status("forwarding", 1.)
    for i in range(200):
        now = 1. + i * .05
        log.on_command(0., .04 if asks else 0., now)
        log.on_place(0., 0., .04 * i * .05 if turns else 0., now)
        log.on_tick(now)
    assert not found(lines, "STANDS")


def test_repeated_messages_are_counted_not_written(log, lines):
    refused = "Control enable refused: waiting for /ap/status Hold=4 after stop"
    for i in range(20):
        log.on_message(30, "robocar_runtime", refused, i * .5)
        log.on_message(30, "cmd_session", f"Dropped a motion command: age {i}.25 s", i * .5)
    assert len(found(lines, refused)) == len(found(lines, "Dropped")) == 2
    assert found(lines, "(and 9 more like this)")
    log.close(10.)
    assert found(lines, "20 x robocar_runtime: Control enable refused")
    assert found(lines, "20 x cmd_session")


def test_only_the_session_nodes_may_write_information(log, lines):
    log.on_message(20, "autorace_lap", "start/braking", 1.)
    log.on_message(10, "cmd_session", "debug", 1.)
    log.on_message(20, "cmd_session", "Control session enabled", 1.)
    log.on_message(40, "v4l2_camera", "no such device", 1.)
    assert not found(lines, "start/braking") and not found(lines, "debug")
    assert found(lines, "INFO        cmd_session") and found(lines, "ERROR       v4l2_camera")


def test_silent_controller_is_reported_once(log, lines):
    log.on_status("forwarding", 1.)
    drive(log, 1., 2.)
    for i in range(40):
        log.on_tick(2. + i * .1)
    assert len(found(lines, "none from the controller")) == 1
    assert not found(lines, "STANDS")
    log.on_command(0., 0., 7.)
    assert found(lines, "are back")


def test_log_lies_beside_the_recording():
    assert log_path("/data/run-1") == log_path("/data/run-1/") == Path("/data/run-1.log")
    assert log_path("~/run.2") == Path.home() / "run.2.log"
