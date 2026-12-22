from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rclpy.time import Time

from autorace_lane.cmd_session import (
    CALL_TIMEOUT_NS, GUIDED, MAX_COMMAND_AGE_NS, RETRY_NS, SILENCE_NS, STATUS_GRACE_NS,
    CommandSession, CommandSessionNode, usable_command,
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
    assert not session.on_status(4, 10 * MS + STATUS_GRACE_NS - 1)  # status still stale
    assert session.on_status(4, 11 * MS + STATUS_GRACE_NS)  # Hold: operator or runtime stop
    assert session.on_command(.1, 0., 2_000 * MS) == "drop"
    assert session.on_command(0., 0., 2_050 * MS) == "forward"  # controller stops itself
    assert session.on_command(.1, 0., 2_100 * MS) == "enable"


def test_guided_status_keeps_the_session():
    session = started()
    status_at = 10 * MS + 2 * STATUS_GRACE_NS
    for received in range(100 * MS, status_at, 100 * MS):
        assert session.on_command(.1, 0., received) == "forward"
    assert not session.on_status(GUIDED, status_at)
    assert session.on_command(.1, 0., status_at + 10 * MS) == "forward"


@pytest.fixture
def enabling_node():
    node = CommandSessionNode.__new__(CommandSessionNode)
    node.session = CommandSession()
    node.attempt = 1
    node.enable_started_ns = 0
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
    (.1, 0., -MAX_COMMAND_AGE_NS - 1, False),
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
