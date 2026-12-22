"""Safety and Disarm end the attempt: the controller has to be enabled again after them.

Without this the robot would drive off by itself as soon as Safety is released, for example
when it has just been carried back to the start line.
"""

from rcl_interfaces.msg import SetParametersResult
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool


MOTORS_TOPIC = "/cmd_session/motors_on"
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class EnableSwitch:
    """Watch over the parameter enabled of a controller that has declared it."""

    def __init__(self, node):
        self.node = node
        self.motors_on = True  # in the simulator nobody reports otherwise
        node.add_on_set_parameters_callback(self.check)
        node.create_subscription(Bool, MOTORS_TOPIC, self.on_motors, LATCHED)

    def check(self, parameters):
        if not self.motors_on and any(p.name == "enabled" and p.value for p in parameters):
            return SetParametersResult(
                successful=False, reason="Safety is on or the robot is disarmed")
        return SetParametersResult(successful=True)

    def on_motors(self, msg):
        self.motors_on = msg.data
        if not msg.data and self.node.get_parameter("enabled").value:
            self.node.set_parameters([Parameter("enabled", value=False)])
            self.node.get_logger().warning(
                "Safety or Disarm has ended the run; set enabled to true for a new one")
