from autorace_lane.cmd_session import (
    GUIDED, RETRY_NS, SILENCE_NS, STATUS_GRACE_NS, CommandSession,
)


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
    assert not session.on_status(GUIDED, 10 * MS + 2 * STATUS_GRACE_NS)
    assert session.on_command(.1, 0., 2_000 * MS) == "forward"
