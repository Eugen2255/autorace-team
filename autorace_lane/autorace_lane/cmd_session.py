"""Keep the robocar runtime's control session in step with the team's commands.

robocar_runtime ends its control session on a zero TwistStamped and when /cmd_vel
stays silent for 0.3 s; the next motion needs Guided (mode 15) and a new
/robocar/enable_control. The team's controllers publish zero whenever they wait
(traffic light, braking zone, parking, barrier, safety stops), so this node sits
between them and /cmd_vel. It forwards stops immediately and, before forwarding
motion after a stop, switches to Guided and enables control again.

If the autopilot leaves Guided while a session is active (an operator stop, a
runtime safety Hold), the node does not re-enable control until the controller
itself commands a stop. A hardware Safety stop or Disarm is never overridden.

After a silent stream the runtime itself switches to Hold, so an operator's Hold cannot
be told apart then. Stop a run with enabled:=false, Safety or Disarm, not with Hold.
"""

import math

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
MAX_COMMAND_AGE_NS = 300_000_000


def is_stop(linear, angular):
    return abs(linear) <= MOVE_EPS and abs(angular) <= MOVE_EPS


def usable_command(linear, angular, age_ns):
    """A stop always passes; motion needs finite speeds and a current stamp."""
    return is_stop(linear, angular) or (
        math.isfinite(linear) and math.isfinite(angular) and abs(age_ns) <= MAX_COMMAND_AGE_NS)


class CommandSession:
    """Session bookkeeping without ROS; times are steady-clock nanoseconds."""

    def __init__(self):
        self.state = "idle"  # idle, enabling or active
        self.blocked = False  # the runtime stopped on its own: wait for a commanded stop
        self.last_motion_ns = self.active_since_ns = None
        self.next_attempt_ns = 0

    def on_command(self, linear, angular, now_ns):
        """Return "forward", "enable" (enable first, drop this command) or "drop"."""
        if is_stop(linear, angular):
            self.blocked = False
            self.state = "idle"
            return "forward"
        if self.blocked:
            return "drop"
        self.on_tick(now_ns)
        if self.state != "idle":
            self.last_motion_ns = now_ns
            return "forward" if self.state == "active" else "drop"
        if now_ns >= self.next_attempt_ns:
            self.state = "enabling"
            self.last_motion_ns = now_ns
            return "enable"
        return "drop"

    def on_enabled(self, ok, now_ns):
        if self.state != "enabling" or self.on_tick(now_ns):
            return
        if ok:
            self.state = "active"
            self.active_since_ns = now_ns
        else:
            self.state = "idle"
            self.next_attempt_ns = now_ns + RETRY_NS

    def on_tick(self, now_ns):
        """End an active or pending session when the command stream goes silent."""
        if self.state != "idle" and now_ns - self.last_motion_ns > SILENCE_NS:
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
        linear, angular = msg.twist.linear.x, msg.twist.angular.z
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        age = self.get_clock().now().nanoseconds - stamp
        if not usable_command(linear, angular, age):
            self.get_logger().warning(
                f"Dropped a motion command: linear {linear}, angular {angular}, "
                f"age {age / 1e9:.2f} s", throttle_duration_sec=2.0)
            return
        action = self.session.on_command(linear, angular, self.now())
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
            self.finish(False, "mode service is not available")
        else:
            self.mode_client.call_async(self.mode_request).add_done_callback(
                lambda future: self.after_mode(attempt, future))

    def after_mode(self, attempt, future):
        if not self.is_current_attempt(attempt, self.now()):
            return
        try:
            result = future.result()
        except Exception as error:
            self.finish(False, f"switch to Guided failed: {error}")
            return
        if result is None or not result.status:
            self.finish(False, "switch to Guided was refused")
        else:
            self.request_enable(attempt)

    def request_enable(self, attempt):
        if not self.enable_client.service_is_ready():
            self.finish(False, "enable_control service is not available")
            return
        self.enable_client.call_async(SetBool.Request(data=True)).add_done_callback(
            lambda future: self.after_enable(attempt, future))

    def after_enable(self, attempt, future):
        current = self.is_current_attempt(attempt, self.now())
        try:
            result = future.result()
        except Exception as error:
            if current:
                self.finish(False, f"enable_control failed: {error}")
            return
        ok = result is not None and result.success
        if current:
            detail = "enable_control did not answer" if result is None else result.message
            self.finish(ok, detail or "enable_control refused")
        if ok and self.session.state == "idle":
            # The runtime may have accepted the request after our previous zero. While a
            # newer attempt is pending, this zero would close the session it has opened.
            stop = TwistStamped()
            stop.header.stamp = self.get_clock().now().to_msg()
            self.publisher.publish(stop)

    def is_current_attempt(self, attempt, now):
        if attempt != self.attempt or self.session.state != "enabling":
            return False
        if self.session.on_tick(now):
            return False
        if now - self.enable_started_ns > CALL_TIMEOUT_NS:
            self.finish(False, "no answer within 2 s")
            return False
        return True

    def finish(self, ok, detail):
        self.session.on_enabled(ok, self.now())
        if self.session.state == "active":
            self.get_logger().info("Control session enabled")
        elif not ok:
            self.get_logger().warning(f"Could not enable control: {detail}",
                                      throttle_duration_sec=2.0)

    def on_tick(self):
        now = self.now()
        if self.session.state == "enabling":
            self.is_current_attempt(self.attempt, now)
        else:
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
