from geometry_msgs.msg import Twist, TwistStamped
import pytest
from rclpy.time import Time

from autorace_lane.guard import velocity_message


def test_legacy_command_remains_twist():
    command = velocity_message(0.10, -0.2)
    assert type(command) is Twist
    assert (command.linear.x, command.angular.z) == (0.10, -0.2)


@pytest.mark.parametrize("linear, angular", [(0.10, -0.2), (0.0, 0.0)])
def test_pr13_move_and_stop_are_stamped(linear, angular):
    stamp = Time(seconds=3, nanoseconds=10).to_msg()
    command = velocity_message(linear, angular, stamp)
    assert type(command) is TwistStamped
    assert command.header.stamp == stamp
    assert command.header.frame_id == "base_link"
    assert (command.twist.linear.x, command.twist.angular.z) == (linear, angular)
