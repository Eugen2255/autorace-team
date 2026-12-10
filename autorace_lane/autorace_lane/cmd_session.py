"""Keep the robocar runtime's control session in step with the team's commands.

robocar_runtime ends its control session on a zero TwistStamped and when /cmd_vel
stays silent for 0.3 s; the next motion needs Guided (mode 15) and a new
/robocar/enable_control. The team's controllers publish zero whenever they wait
(traffic light, braking zone, parking, barrier, safety stops), so this node sits
between them and /cmd_vel. It forwards every command and, before the first
non-zero command after a stop, switches to Guided and enables control again.

If the autopilot leaves Guided while a session is active (an operator stop, a
runtime safety Hold), the node does not re-enable control until the controller
itself commands a stop. A hardware Safety stop or Disarm is never overridden.
"""

from rcl_interfaces.msg import ParameterDescriptor
from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import SetBool


GUIDED = 15
MOVE_EPS = 1e-6
SILENCE_NS = 250_000_000  # the runtime watchdog ends a silent session after 0.3 s
STATUS_GRACE_NS = 1_000_000_000  # /ap/status is slow; ignore it right after enabling
RETRY_NS = 500_000_000
CALL_TIMEOUT_NS = 2_000_000_000


class CommandSession:
    """Session bookkeeping without ROS; times are steady-clock nanoseconds."""

    def __init__(self):
        self.state = "idle"  # idle, enabling or active
        self.blocked = False  # the runtime stopped on its own: wait for a commanded stop
        self.last_forward_ns = self.active_since_ns = None
        self.next_attempt_ns = 0

    def on_command(self, linear, angular, now_ns):
        """Return "forward", "enable" (enable first, drop this command) or "drop"."""
        if abs(linear) <= MOVE_EPS and abs(angular) <= MOVE_EPS:
            self.blocked = False
            if self.state == "active":
                self.state = "idle"  # the forwarded zero ends the runtime session
            return "forward"
        if self.blocked:
            return "drop"
        if self.state == "active":
            self.last_forward_ns = now_ns
            return "forward"
        if self.state == "idle" and now_ns >= self.next_attempt_ns:
            self.state = "enabling"
            return "enable"
        return "drop"

    def on_enabled(self, ok, now_ns):
        if self.state != "enabling":
            return
        if ok:
            self.state = "active"
            self.active_since_ns = self.last_forward_ns = now_ns
        else:
            self.state = "idle"
            self.next_attempt_ns = now_ns + RETRY_NS

    def on_tick(self, now_ns):
        """Return True when the runtime watchdog has ended a session gone silent."""
        if self.state == "active" and now_ns - self.last_forward_ns > SILENCE_NS:
            self.state = "idle"
            return True
        return False

    def on_status(self, mode, now_ns):
        """Return True when the autopilot left Guided although no stop was commanded."""
        if (self.state == "active" and mode != GUIDED
                and now_ns - self.active_since_ns > STATUS_GRACE_NS):
            self.state = "idle"
            self.blocked = True
            return True
        return False


class CommandSessionNode(Node):
    def __init__(self):
        super().__init__("cmd_session")
        read_only = ParameterDescriptor(read_only=True)
        mode_service = self.declare_parameter(
            "mode_service", "/ap/mode_switch", descriptor=read_only).value
        enable_service = self.declare_parameter(
            "enable_service", "/robocar/enable_control", descriptor=read_only).value
        status_topic = self.declare_parameter(
            "status_topic", "/ap/status", descriptor=read_only).value
        self.session = CommandSession()
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.attempt = 0
        self.enable_started_ns = None
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        self.create_subscription(TwistStamped, "/cmd_vel_request", self.on_command, 1)
        self.enable_client = self.create_client(SetBool, enable_service)
        self.mode_client = self.mode_request = None
        if mode_service or status_topic:
            try:
                from ardupilot_msgs.msg import Status
                from ardupilot_msgs.srv import ModeSwitch
            except ImportError as error:
                raise RuntimeError(
                    "ardupilot_msgs is missing; on a machine without the autopilot set "
                    "mode_service:='' and status_topic:=''") from error
            if mode_service:
                self.mode_client = self.create_client(ModeSwitch, mode_service)
                self.mode_request = ModeSwitch.Request(mode=GUIDED)
            if status_topic:
                self.create_subscription(Status, status_topic, self.on_status,
                                         qos_profile_sensor_data)
        self.create_timer(.05, self.on_tick, clock=self.steady)

    def now(self):
        return self.steady.now().nanoseconds

    def on_command(self, msg):
        action = self.session.on_command(msg.twist.linear.x, msg.twist.angular.z, self.now())
        if action == "forward":
            self.publisher.publish(msg)
        elif action == "enable":
            self.begin_enable()

    def begin_enable(self):
        self.attempt += 1
        attempt, self.enable_started_ns = self.attempt, self.now()
        if self.mode_client is None:
            self.request_enable(attempt)
        elif not self.mode_client.service_is_ready():
            self.finish(attempt, False, "mode service is not available")
        else:
            self.mode_client.call_async(self.mode_request).add_done_callback(
                lambda future: self.after_mode(attempt, future))

    def after_mode(self, attempt, future):
        result = future.result()
        if result is None or not result.status:
            self.finish(attempt, False, "switch to Guided was refused")
        else:
            self.request_enable(attempt)

    def request_enable(self, attempt):
        if not self.enable_client.service_is_ready():
            self.finish(attempt, False, "enable_control service is not available")
            return
        self.enable_client.call_async(SetBool.Request(data=True)).add_done_callback(
            lambda future: self.after_enable(attempt, future))

    def after_enable(self, attempt, future):
        result = future.result()
        if result is None:
            self.finish(attempt, False, "enable_control did not answer")
        else:
            self.finish(attempt, result.success, result.message or "enable_control refused")

    def finish(self, attempt, ok, detail):
        if attempt != self.attempt or self.session.state != "enabling":
            return  # a late answer to an attempt that already timed out
        self.session.on_enabled(ok, self.now())
        if ok:
            self.get_logger().info("Control session enabled")
        else:
            self.get_logger().warning(f"Could not enable control: {detail}",
                                      throttle_duration_sec=2.0)

    def on_tick(self):
        now = self.now()
        if (self.session.state == "enabling"
                and now - self.enable_started_ns > CALL_TIMEOUT_NS):
            self.finish(self.attempt, False, "no answer within 2 s")
        self.session.on_tick(now)

    def on_status(self, msg):
        if self.session.on_status(msg.mode, self.now()):
            self.get_logger().warning(
                f"Autopilot left Guided (mode {msg.mode}) without a commanded stop; "
                "control stays off until the controller stops")


def main():
    rclpy.init()
    node = None
    try:
        node = CommandSessionNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
