import time
from types import SimpleNamespace
from unittest.mock import Mock

from geometry_msgs.msg import TwistStamped
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from std_srvs.srv import SetBool

from autorace_lane.cmd_session import (
    CALL_TIMEOUT_NS, GUIDED, HOLD, HOLD_PATIENCE_NS, MAX_COMMAND_AGE_NS, MAX_COMMAND_LEAD_NS,
    RETRY_NS, SILENCE_NS, STATUS_GRACE_NS, CommandSession, CommandSessionNode, usable_command,
)
from autorace_lane.guard import velocity_message


MS = 1_000_000


def started():
    session = CommandSession()
    assert session.on_command(.1, 0., 0) == "enable"
    session.on_enabled(True, 10 * MS)
    return session


def test_waiting_with_zero_never_enables_control():
    session = CommandSession()
    for t in range(0, 2_000 * MS, 50 * MS):
        assert session.on_command(0., 0., t) == "forward"
    assert session.state == "idle"


def test_first_motion_enables_control_then_forwards():
    session = CommandSession()
    assert session.on_command(.1, 0., 0) == "enable"
    assert session.on_command(.1, 0., 50 * MS) == "drop"  # while the services answer
    session.on_enabled(True, 60 * MS)
    assert session.on_command(.1, .2, 100 * MS) == "forward"


def test_stop_ends_the_session_and_next_motion_enables_again():
    session = started()
    assert session.on_command(0., 0., 100 * MS) == "forward"  # braking zone, parking, gate
    assert session.state == "idle"
    assert session.on_command(.2, 0., 1_200 * MS) == "enable"


def test_silent_stream_ends_the_session():
    session = started()
    session.on_command(.1, 0., 20 * MS)
    assert not session.on_tick(20 * MS + SILENCE_NS)
    assert session.on_tick(21 * MS + SILENCE_NS)
    assert session.on_command(.1, 0., 400 * MS) == "enable"


def test_refused_enable_is_retried_after_a_pause():
    session = CommandSession()
    session.on_command(.1, 0., 0)
    session.on_enabled(False, 10 * MS)
    assert session.on_command(.1, 0., 10 * MS + RETRY_NS - 1) == "drop"
    assert session.on_command(.1, 0., 10 * MS + RETRY_NS) == "enable"


def test_stop_by_the_autopilot_is_not_overridden():
    session = started()
    assert not session.on_status(HOLD, True, 10 * MS + STATUS_GRACE_NS - 1)  # still stale
    assert session.on_status(HOLD, True, 11 * MS + STATUS_GRACE_NS)  # the operator's Hold
    assert session.on_command(.1, 0., 2_000 * MS) == "drop"
    assert session.on_command(0., 0., 2_050 * MS) == "forward"  # controller stops itself
    assert session.on_command(.1, 0., 2_100 * MS) == "enable"


def test_guided_status_keeps_the_session():
    session = started()
    status_at = 10 * MS + 2 * STATUS_GRACE_NS
    for received in range(100 * MS, status_at, 100 * MS):
        assert session.on_command(.1, 0., received) == "forward"
    assert not session.on_status(GUIDED, True, status_at)
    assert session.on_command(.1, 0., status_at + 10 * MS) == "forward"


@pytest.fixture
def enabling_node():
    node = CommandSessionNode.__new__(CommandSessionNode)
    node.session = CommandSession()
    node.attempt = 1
    node.enable_started_ns = 0
    node.guided_since_ns = None
    node.now = Mock(return_value=100 * MS)
    node.request_enable = Mock()
    node.publisher = Mock()
    node.get_logger = Mock()
    node.get_clock = Mock(return_value=SimpleNamespace(now=lambda: Time(seconds=2)))
    assert node.session.on_command(.1, 0., 0) == "enable"
    return node


def test_late_guided_answer_after_stop_cannot_request_control(enabling_node):
    assert enabling_node.session.on_command(0., 0., 50 * MS) == "forward"
    future = Mock()
    future.result.return_value = SimpleNamespace(status=True)

    enabling_node.after_mode(enabling_node.attempt, future)

    enabling_node.request_enable.assert_not_called()
    assert enabling_node.session.state == "idle"


@pytest.mark.parametrize("timed_out", [False, True], ids=["silent_stream", "service_timeout"])
def test_expired_guided_answer_cannot_request_control(enabling_node, timed_out):
    if timed_out:
        for received in range(100 * MS, CALL_TIMEOUT_NS + 1, 100 * MS):
            assert enabling_node.session.on_command(.1, 0., received) == "drop"
        enabling_node.now.return_value = CALL_TIMEOUT_NS + 1
    else:
        enabling_node.now.return_value = SILENCE_NS + 1
    future = Mock()
    future.result.return_value = SimpleNamespace(status=True)

    enabling_node.after_mode(enabling_node.attempt, future)

    enabling_node.request_enable.assert_not_called()
    assert enabling_node.session.state == "idle"


def test_late_control_success_after_stop_sends_a_fresh_zero(enabling_node):
    assert enabling_node.session.on_command(0., 0., 50 * MS) == "forward"
    future = Mock()
    future.result.return_value = SimpleNamespace(success=True, message="")

    enabling_node.after_enable(enabling_node.attempt, future)

    enabling_node.publisher.publish.assert_called_once()
    stop, = enabling_node.publisher.publish.call_args.args
    assert (stop.twist.linear.x, stop.twist.angular.z) == (0., 0.)
    assert stop.header.stamp.sec == 2
    assert enabling_node.session.state == "idle"


def test_late_answer_to_an_old_attempt_leaves_the_new_attempt_alone(enabling_node):
    # Stop and go again before the runtime has answered the first request.
    assert enabling_node.session.on_command(0., 0., 50 * MS) == "forward"
    assert enabling_node.session.on_command(.1, 0., 60 * MS) == "enable"
    enabling_node.attempt = 2
    future = Mock()
    future.result.return_value = SimpleNamespace(success=True, message="")

    enabling_node.after_enable(1, future)
    enabling_node.publisher.publish.assert_not_called()

    enabling_node.after_enable(2, future)
    enabling_node.publisher.publish.assert_not_called()
    assert enabling_node.session.on_command(.1, 0., 110 * MS) == "forward"


@pytest.mark.parametrize("linear, angular, age_ns, usable", [
    (.1, 0., 10 * MS, True),
    (.1, 0., MAX_COMMAND_AGE_NS + 1, False),
    (.1, 0., -MAX_COMMAND_LEAD_NS - 1, False),
    (float("nan"), 0., 0, False),
    (.1, float("inf"), 0, False),
    (0., 0., 9_000 * MS, True),  # a stop is never held back
])
def test_only_current_finite_motion_is_usable(linear, angular, age_ns, usable):
    assert usable_command(linear, angular, age_ns) is usable


@pytest.mark.parametrize("linear, stamp_s", [(.1, 1), (float("nan"), 2)], ids=["old", "nan"])
def test_unusable_motion_neither_enables_control_nor_reaches_the_runtime(
        enabling_node, linear, stamp_s):
    enabling_node.session = CommandSession()
    enabling_node.begin_enable = Mock()

    enabling_node.on_command(velocity_message(linear, 0., Time(seconds=stamp_s).to_msg()))

    enabling_node.begin_enable.assert_not_called()
    enabling_node.publisher.publish.assert_not_called()
    assert enabling_node.session.state == "idle"


def watched():
    """A session with an autopilot in Guided, already driving."""
    session = CommandSession(watch_mode=True)
    assert session.on_command(.1, 0., 0) == "enable"
    session.on_status(GUIDED, True, 5 * MS)
    session.on_enabled(True, 10 * MS)
    return session


def test_new_session_waits_until_hold_is_reported():
    session = watched()
    assert session.on_command(0., 0., 100 * MS) == "forward"
    assert session.on_command(.1, 0., 150 * MS) == "drop"  # the runtime still waits for Hold
    session.on_status(GUIDED, True, 160 * MS)
    assert session.on_command(.1, 0., 200 * MS) == "drop"
    session.on_status(HOLD, True, 210 * MS)
    assert session.on_command(.1, 0., 250 * MS) == "enable"


def test_missed_hold_is_requested_again():
    session = watched()
    session.on_command(0., 0., 100 * MS)
    due = 100 * MS + HOLD_PATIENCE_NS
    assert not session.needs_hold(due - 1)
    assert session.needs_hold(due)
    assert not session.needs_hold(due + 1)  # not on every tick
    assert session.needs_hold(due + HOLD_PATIENCE_NS)
    session.on_status(HOLD, True, due + HOLD_PATIENCE_NS + 1)
    assert not session.needs_hold(due + 3 * HOLD_PATIENCE_NS)


def test_mode_chosen_by_the_operator_after_a_stop_is_left_alone():
    session = watched()
    session.on_command(0., 0., 100 * MS)
    session.on_status(0, True, 200 * MS)  # Manual
    assert not session.needs_hold(5_000 * MS)
    assert session.on_command(.1, 0., 5_000 * MS) == "drop"


def test_two_refusals_go_through_hold():
    session = CommandSession(watch_mode=True)
    session.on_status(GUIDED, True, 0)
    for t in (0, RETRY_NS + 10 * MS):
        assert session.on_command(.1, 0., t) == "enable"
        session.on_enabled(False, t + 5 * MS)
    later = t + 5 * MS + RETRY_NS
    assert session.needs_hold(later)
    assert session.on_command(.1, 0., later) == "drop"
    session.on_status(HOLD, True, later + 1)
    assert session.on_command(.1, 0., later + 2) == "enable"


@pytest.mark.parametrize("mode", [0, HOLD])
def test_refused_guided_is_requested_again_from_any_mode(mode):
    """For example, the autopilot does not know its position yet."""
    session = CommandSession(watch_mode=True)
    session.on_status(mode, True, 0)
    for attempt in range(6):
        t = attempt * (RETRY_NS + 10 * MS)
        assert session.on_command(.1, 0., t) == "enable"
        session.on_enabled(False, t + 5 * MS)


def test_stop_during_a_refused_attempt_in_manual_does_not_wait_for_hold():
    session = CommandSession(watch_mode=True)
    session.on_status(0, True, 0)
    assert session.on_command(.1, 0., 0) == "enable"
    assert session.on_command(0., 0., 50 * MS) == "forward"
    assert session.on_command(.1, 0., 100 * MS) == "enable"


def test_stop_of_the_runtime_itself_does_not_block_the_session():
    session = watched()
    assert session.on_command(.1, 0., 100 * MS) == "forward"
    assert session.on_runtime_stop(110 * MS)  # its zero on /ap/cmd_vel comes before Hold
    assert not session.on_status(HOLD, True, 210 * MS)
    assert not session.blocked
    assert session.on_command(.1, 0., 250 * MS) == "enable"
    session.on_command(0., 0., 300 * MS)
    assert not session.on_runtime_stop(350 * MS)  # the zero that we have commanded


def test_hold_received_before_the_zero_of_the_runtime_does_not_block_the_session():
    session = watched()
    for t in range(200, 2_001, 200):
        assert session.on_command(.1, 0., t * MS) == "forward"
    assert session.on_status(HOLD, True, 2_010 * MS)
    assert session.on_command(.1, 0., 2_020 * MS) == "drop"
    assert session.on_runtime_stop(2_030 * MS)
    assert session.on_command(.1, 0., 2_050 * MS) == "enable"


@pytest.mark.parametrize("mode, zero_ms", [(HOLD, 4_000), (0, 2_030)])
def test_other_zeros_do_not_cancel_a_stop_by_the_operator(mode, zero_ms):
    session = watched()
    for t in range(200, 2_001, 200):
        session.on_command(.1, 0., t * MS)
    assert session.on_status(mode, True, 2_010 * MS)
    assert not session.on_runtime_stop(zero_ms * MS)
    assert session.on_command(.1, 0., (zero_ms + 10) * MS) == "drop"


@pytest.mark.parametrize("mode", [0, HOLD])
def test_refusals_before_the_first_report_do_not_wait_for_a_hold(mode):
    session = CommandSession(watch_mode=True)
    for t in (0, RETRY_NS + 10 * MS):
        assert session.on_command(.1, 0., t) == "enable"
        session.on_enabled(False, t + 5 * MS)
    session.on_status(mode, True, 1_100 * MS)
    assert session.on_command(.1, 0., 1_200 * MS) == "enable"


class Robot:
    """cmd_session, the runtime's stop logic and an autopilot that reports its mode late.

    Rover 4.7.2 compares the mode with the reported one every 0.1 s and repeats it every
    0.5 s; the runtime refuses control until it has seen the Hold it asked for, and stops
    the robot when it has not seen any report for 1.5 s.
    """

    STEP = 5 * MS

    def __init__(self, phase_ns, latency_ns=50 * MS, zero_delay_ns=0):
        self.t, self.phase_ns, self.latency_ns = 0, phase_ns, latency_ns
        self.zero_delay_ns = zero_delay_ns
        self.calls = []  # (time, function) of the services on their way
        self.mode, self.safety_off = HOLD, True
        self.reported, self.reported_at = None, 0
        self.link, self.received_at = True, 0  # of the reports
        self.owned = self.waits_for_hold = False
        self.runtime_mode = None
        node = self.node = CommandSessionNode.__new__(CommandSessionNode)
        node.session = CommandSession(watch_mode=True)
        node.attempt, node.enable_started_ns, node.guided_since_ns = 0, None, None
        node.now = lambda: self.t
        node.get_logger = Mock()
        node.get_clock = lambda: SimpleNamespace(now=lambda: Time(nanoseconds=self.t + 10**9))
        node.publisher = SimpleNamespace(publish=self.on_cmd_vel)
        node.motors_on, node.silent_ticks, node.motors_pub = None, 0, Mock()
        node.mode_type = SimpleNamespace(Request=lambda mode: mode)
        node.mode_client = self.client(self.switch, self.latency_ns)
        node.enable_client = self.client(self.enable, MS)
        self.driven = 0

    def client(self, serve, latency_ns):
        def call_async(request):
            future = SimpleNamespace(callbacks=[], value=None)
            future.add_done_callback = future.callbacks.append
            future.result = lambda: future.value

            def answer():
                future.value = serve(request)
                for callback in future.callbacks:
                    callback(future)

            self.calls.append((self.t + latency_ns, answer))
            return future
        return SimpleNamespace(service_is_ready=lambda: True, call_async=call_async)

    def switch(self, mode):
        self.mode = mode
        return SimpleNamespace(status=True, curr_mode=mode)

    def enable(self, request):
        ok = not self.owned and self.runtime_mode == GUIDED and not self.waits_for_hold
        self.stop_runtime()
        self.owned = ok
        return SimpleNamespace(success=ok, message="" if ok else "refused")

    def stop_runtime(self):
        if self.owned and self.runtime_mode == GUIDED:
            self.waits_for_hold = True
            zero = velocity_message(0., 0., Time(nanoseconds=self.t + 10**9).to_msg())
            self.calls.append((self.t + self.zero_delay_ns,
                               lambda: self.node.on_runtime_output(zero)))
            self.calls.append((self.t + self.latency_ns, lambda: self.switch(HOLD)))
        self.owned = False

    def on_cmd_vel(self, msg):
        if msg.twist.linear.x == 0.:
            self.stop_runtime()
        elif self.owned and self.mode == GUIDED:
            self.driven += 1

    def run(self, seconds, speed):
        end = self.t + round(seconds * 1e9)
        while self.t < end:
            self.t += self.STEP
            due = [call for call in self.calls if call[0] <= self.t]
            self.calls = [call for call in self.calls if call[0] > self.t]
            for _, answer in due:
                answer()
            if (self.t + self.phase_ns) % (100 * MS) < self.STEP and (
                    self.mode != self.reported or self.t - self.reported_at >= 500 * MS):
                self.reported, self.reported_at = self.mode, self.t
                if self.link:
                    self.receive_status()
            if self.t - self.received_at > 1_500 * MS:
                self.stop_runtime()
            if self.t % (50 * MS) == 0:
                self.node.on_command(velocity_message(speed, 0., Time(
                    nanoseconds=self.t + 10**9).to_msg()))
                self.node.on_tick()

    def receive_status(self):
        self.received_at, self.runtime_mode = self.t, self.mode
        self.waits_for_hold &= self.mode != HOLD
        self.owned &= self.mode == GUIDED
        self.node.on_status(SimpleNamespace(mode=self.mode, armed=True, flying=self.safety_off))

    def motor_reports(self):
        return [call.args[0].data for call in self.node.motors_pub.publish.call_args_list]


@pytest.mark.parametrize("stop_ticks", [1, 2, 4, 10])
@pytest.mark.parametrize("latency_ms", [10, 50, 150])
def test_robot_drives_on_after_a_stop_of_any_length(stop_ticks, latency_ms):
    for phase in range(0, 100, 5):
        robot = Robot(phase * MS, latency_ms * MS)
        robot.run(2., .1)
        assert robot.driven
        for _ in range(3):
            robot.run(stop_ticks * .05, 0.)
            before = robot.driven
            robot.run(1.6, .1)
            assert robot.driven > before + 5, f"stuck at phase {phase} ms"


def test_robot_drives_on_after_the_runtime_stopped_by_itself():
    robot = Robot(0)
    robot.run(2., .1)
    robot.stop_runtime()  # for example after a gap in /scan
    before = robot.driven
    robot.run(2., .1)
    assert robot.driven > before + 5
    assert robot.motor_reports() == [True]


def test_one_lost_status_changes_nothing():
    for phase in range(0, 100, 5):
        robot = Robot(phase * MS)
        robot.run(2., .1)
        attempts, before, reported_at = robot.node.attempt, robot.driven, robot.reported_at
        robot.link = False
        while robot.reported_at == reported_at:
            robot.run(.05, .1)
        robot.link = True
        robot.run(2., .1)
        assert robot.motor_reports() == [True]
        assert robot.node.attempt == attempts
        assert robot.driven >= before + 40


@pytest.mark.parametrize("silent_s", [2., 3., 10.])
def test_silent_autopilot_ends_the_run(silent_s):
    """The robot must not drive off by itself when the autopilot is heard again."""
    for phase in range(0, 100, 20):
        robot = Robot(phase * MS)
        robot.run(2., .1)
        robot.receive_status()
        robot.link = False
        robot.run(1.3, .1)
        assert robot.motor_reports() == [True]
        robot.run(.15, .1)
        assert robot.motor_reports() == [True, False]
        assert not robot.owned  # before the runtime gives up by itself
        before = robot.driven
        robot.run(silent_s - 1.45, .1)
        robot.link = True
        robot.run(5., .1)  # even a controller that has not noticed anything
        assert robot.motor_reports() == [True, False, True]
        assert robot.driven == before
        robot.run(.1, 0.)  # it has been turned off, and the operator enables it again
        robot.run(3., .1)
        assert robot.driven > before + 20


def test_computer_that_was_stuck_does_not_end_the_run():
    robot = Robot(0)
    robot.run(2., .1)
    for _ in range(3):
        robot.t += 1_500 * MS  # nothing runs, and the reports wait too
        robot.link = False
        robot.run(.3, .1)
        robot.link = True
        robot.receive_status()
        robot.run(1., .1)
    assert robot.motor_reports() == [True]


def test_zero_of_the_session_before_does_not_end_the_new_one():
    for delay_ms in range(0, 1_000, 50):
        robot = Robot(0, zero_delay_ns=delay_ms * MS)
        robot.run(2., .1)
        robot.run(.05, 0.)
        robot.run(3., .1)
        attempts, before = robot.node.attempt, robot.driven
        assert attempts == 2, f"zero {delay_ms} ms late"
        robot.run(1., .1)
        assert (robot.node.attempt, robot.driven) == (attempts, before + 20)


def test_robot_stays_where_the_operator_stopped_it():
    robot = Robot(0)
    robot.run(3., .1)
    robot.mode = HOLD
    robot.run(1., .1)
    before = robot.driven
    robot.run(5., .1)
    assert robot.driven == before


def test_safety_is_reported_to_the_controllers_once():
    robot = Robot(0)
    robot.run(1., 0.)
    robot.safety_off = False
    robot.run(2., 0.)
    robot.safety_off = True
    robot.run(1., 0.)
    assert robot.motor_reports() == [True, False, True]


def broken(client, fault):
    """The same client, whose service is not there, refuses, answers nothing or fails."""
    if fault == "not ready":
        return SimpleNamespace(service_is_ready=lambda: False, call_async=client.call_async)

    def call_async(request):
        future = client.call_async(request)
        if fault == "error":
            future.result = Mock(side_effect=RuntimeError("lost"))
        elif fault == "nothing":
            future.result = lambda: None
        else:
            future.result = lambda: SimpleNamespace(status=False, success=False, message="")
        return future
    return SimpleNamespace(service_is_ready=lambda: True, call_async=call_async)


@pytest.mark.parametrize("service", ["mode_client", "enable_client"])
@pytest.mark.parametrize("fault", ["not ready", "refused", "nothing", "error"])
def test_robot_drives_as_soon_as_a_failing_service_works_again(service, fault):
    robot = Robot(0)
    client = getattr(robot.node, service)
    setattr(robot.node, service, broken(client, fault))
    robot.run(3., .1)
    assert robot.driven == 0
    assert 3 <= robot.node.attempt <= 7  # every half a second and more, not in every tick
    assert robot.node.get_logger().warning.called
    setattr(robot.node, service, client)
    robot.run(3., .1)
    assert robot.driven > 10


@pytest.mark.parametrize("reported, seconds", [(True, .3), (False, 1.)])
def test_control_is_requested_when_guided_is_reported_or_overdue(enabling_node, reported, seconds):
    node = enabling_node
    node.session.watch_mode, node.session.mode, node.motors_on = True, HOLD, True
    node.silent_ticks = 0
    node.mode_client = None
    accepted = Mock()
    accepted.result.return_value = SimpleNamespace(status=True)
    node.after_mode(node.attempt, accepted)
    requested = None
    for t in range(150, 2_000, 50):
        node.now.return_value = t * MS
        node.session.on_command(.1, 0., t * MS)
        if reported and t == 300:
            node.on_status(SimpleNamespace(mode=GUIDED, armed=True, flying=True))
        node.on_tick()
        if node.request_enable.called:
            requested = t / 1000
            break
    assert requested == pytest.approx(seconds, abs=.2)


@pytest.mark.parametrize("watch_mode, mode", [(False, None), (False, HOLD), (True, GUIDED)])
def test_control_is_requested_at_once_if_no_report_is_awaited(enabling_node, watch_mode, mode):
    enabling_node.session.watch_mode, enabling_node.session.mode = watch_mode, mode
    accepted = Mock()
    accepted.result.return_value = SimpleNamespace(status=True)
    enabling_node.after_mode(enabling_node.attempt, accepted)
    enabling_node.request_enable.assert_called_once_with(enabling_node.attempt)


def test_node_enables_control_and_forwards_commands_without_an_autopilot():
    context = rclpy.Context()
    context.init(["--ros-args", "-p", "mode_service:=''", "-p", "status_topic:=''"], domain_id=87)
    nodes = [CommandSessionNode(context=context), rclpy.create_node("runtime", context=context)]
    session, runtime = nodes
    executor = SingleThreadedExecutor(context=context)
    for node in nodes:
        executor.add_node(node)
    enabled, received = [], []

    def enable(request, response):
        enabled.append(request.data)
        response.success = True
        return response

    runtime.create_service(SetBool, "/robocar/enable_control", enable)
    runtime.create_subscription(TwistStamped, "/cmd_vel", received.append, 10)
    output = runtime.create_publisher(TwistStamped, "/ap/cmd_vel", qos_profile_sensor_data)
    request = runtime.create_publisher(TwistStamped, "/cmd_vel_request", 1)

    def drive(until, seconds=15.):
        deadline = time.monotonic() + seconds
        while not until() and time.monotonic() < deadline:
            request.publish(velocity_message(.1, .2, runtime.get_clock().now().to_msg()))
            executor.spin_once(timeout_sec=.02)
            time.sleep(.01)
        return until()

    try:
        assert drive(lambda: len(received) > 3)
        assert enabled == [True]
        assert {(m.twist.linear.x, m.twist.angular.z) for m in received} == {(.1, .2)}
        # The runtime's own zero ends the session, and the next motion enables it again.
        output.publish(velocity_message(0., 0., runtime.get_clock().now().to_msg()))
        assert drive(lambda: len(enabled) == 2)
        # Silence of the controller stops the robot.
        assert drive(lambda: session.session.state == "active")
        received.clear()
        deadline = time.monotonic() + 5.
        while not received or received[-1].twist.linear.x:
            assert time.monotonic() < deadline
            executor.spin_once(timeout_sec=.05)
    finally:
        for node in nodes:
            node.destroy_node()
        executor.shutdown()
        context.shutdown()
