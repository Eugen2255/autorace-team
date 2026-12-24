"""Safety, Disarm and a silent autopilot end the attempt: the controller has to be enabled again.

Without this the robot would drive off by itself as soon as Safety is released, for example
when it has just been carried back to the start line. On the robot the controller cannot be
enabled either before the autopilot has reported its state.
"""

from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool


MOTORS_TOPIC = "/cmd_session/motors_on"
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class EnableSwitch:
    """Watch over the parameter enabled of a controller that has declared it."""

    def __init__(self, node):
        self.node = node
        self.ended = False
        self.is_over = False  # the run has come to its own end, enabled is still true
        # In the simulator nobody reports the state of the motors: they are always on.
        waits = node.declare_parameter("wait_for_autopilot", False,
                                       descriptor=ParameterDescriptor(read_only=True)).value
        self.motors_on = None if waits else True
        node.add_on_set_parameters_callback(self.check)
        node.create_subscription(Bool, MOTORS_TOPIC, self.on_motors, LATCHED)
        if waits and node.get_parameter("enabled").value:
            node.set_parameters([Parameter("enabled", value=False)])

    def check(self, parameters):
        values = [p.value for p in parameters if p.name == "enabled"]
        if any(values) and not self.motors_on:
            return SetParametersResult(successful=False, reason=(
                "The autopilot has not reported its state yet" if self.motors_on is None
                else "Safety is on, the robot is disarmed or the autopilot is silent"))
        self.ended |= False in values or self.is_over and any(values)
        return SetParametersResult(successful=True)

    def take_end(self):
        """Whether the run was ended since the last call, even if it is enabled again."""
        ended, self.ended = self.ended, False
        self.is_over &= not ended
        return ended

    def on_motors(self, msg):
        self.motors_on = msg.data
        if not msg.data and self.node.get_parameter("enabled").value:
            self.node.set_parameters([Parameter("enabled", value=False)])
            self.node.get_logger().warning(
                "Safety, Disarm or a silent autopilot has ended the run; "
                "set enabled to true for a new one")
