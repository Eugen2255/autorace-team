"""Keep the robocar runtime's control session in step with the team's commands.

robocar_runtime ends its control session on a zero TwistStamped and when /cmd_vel
stays silent for 0.3 s; the next motion needs Guided (mode 15) and a new
/robocar/enable_control. The team's controllers publish zero whenever they wait
(traffic light, braking zone, parking, barrier, safety stops), so this node sits
between them and /cmd_vel. It forwards stops immediately and, before forwarding
motion after a stop, switches to Guided and enables control again.

The order matters. After a stop the runtime asks the autopilot for Hold and refuses
control until /ap/status has shown it. The autopilot compares its mode with the reported
one only every 0.1 s, so Guided requested too early hides that Hold for good and the robot
never drives again. Hence: wait until Hold is reported, ask for Guided, wait until Guided
is reported, enable control.

A stop that nobody commanded is one of two kinds. The runtime stops by itself, for example
after a gap in /scan: it sends one zero to /ap/cmd_vel first, and the session is opened
again as soon as Hold is reported. An operator's stop comes without that zero, and control
then stays off until the controller itself commands a stop. The two messages may be received
in either order. A hardware Safety stop or Disarm
is never overridden. It also ends the run: ~/motors_on turns the controller off, so releasing
Safety or arming again does not set the robot in motion. The same goes for an autopilot that
falls silent: nobody can tell then whether the operator has stopped the robot.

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
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from .enable_switch import LATCHED
from .guard import velocity_message


HOLD, GUIDED = 4, 15
MOVE_EPS = 1e-6
SILENCE_NS = 250_000_000  # the runtime watchdog ends a silent session after 0.3 s
STATUS_GRACE_NS = 1_000_000_000  # /ap/status is slow; ignore it right after enabling
RETRY_NS = 500_000_000
CALL_TIMEOUT_NS = 2_000_000_000
# The runtime ends the session on a command older than 0.3 s or stamped 0.05 s ahead.
MAX_COMMAND_AGE_NS = 250_000_000
MAX_COMMAND_LEAD_NS = 40_000_000
# /ap/status repeats twice a second and shows a new mode within 0.1 s. Hold that has not
# appeared by now was missed or never requested, so it is requested again.
HOLD_PATIENCE_NS = 700_000_000
# If the new mode is not reported by now, let the runtime judge by its own copy of the status.
GUIDED_PATIENCE_NS = 700_000_000
# So many refusals in a row mean that the runtime still waits for a Hold it has not seen.
REFUSALS_BEFORE_HOLD = 2
# The runtime's zero may be received this much later than the Hold that it has asked for.
LATE_ZERO_NS = 1_000_000_000
# /ap/status comes every 0.5 to 0.6 s, so one lost message makes a pause of up to 1.2 s. After
# 1.5 s the runtime stops the robot by itself, and the run must have ended by then. The ticks are
# counted, not the time: if this node itself gets stuck, the reports wait together with it.
TICK_S = .05
STATUS_SILENCE_TICKS = 27


def is_stop(linear, angular):
    return abs(linear) <= MOVE_EPS and abs(angular) <= MOVE_EPS


def usable_command(linear, angular, age_ns):
    """A stop always passes; motion needs finite speeds and a current stamp."""
    return is_stop(linear, angular) or (
        math.isfinite(linear) and math.isfinite(angular)
        and -MAX_COMMAND_LEAD_NS <= age_ns <= MAX_COMMAND_AGE_NS)


class CommandSession:
    """Session bookkeeping without ROS; times are steady-clock nanoseconds.

    With watch_mode the autopilot reports its mode, and a new session waits for Hold after
    the previous one. Without an autopilot (a simulator) there is nothing to wait for.
    """

    def __init__(self, watch_mode=False):
        self.state = "idle"  # idle, enabling or active
        self.blocked = False  # stopped by the operator: wait for a commanded stop
        self.blocked_ns = None  # when the autopilot reported that stop
        self.watch_mode = watch_mode
        self.mode = None  # the last one reported
        self.hold_due_ns = None  # when to ask for Hold ourselves; None if it is not awaited
        self.last_motion_ns = self.active_since_ns = None
        self.next_attempt_ns = 0
        self.refusals = 0

    def await_hold(self, now_ns, patience_ns=HOLD_PATIENCE_NS):
        if self.watch_mode:
            self.hold_due_ns = now_ns + patience_ns

    def end(self, now_ns):
        if self.state == "active" or self.may_be_guided():
            self.await_hold(now_ns)
        self.state = "idle"

    def may_be_guided(self):
        """In every other mode the runtime has no session that Hold would have to end."""
        return self.mode in (None, GUIDED)

    def on_command(self, linear, angular, now_ns):
        """Return "forward", "enable" (enable first, drop this command) or "drop"."""
        if is_stop(linear, angular):
            self.blocked = False
            if self.state != "idle":
                self.end(now_ns)
            return "forward"
        if self.blocked:
            return "drop"
        self.on_tick(now_ns)
        if self.state != "idle":
            self.last_motion_ns = now_ns
            return "forward" if self.state == "active" else "drop"
        if self.hold_due_ns is None and now_ns >= self.next_attempt_ns:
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
            self.refusals = 0
        else:
            self.state = "idle"
            self.next_attempt_ns = now_ns + RETRY_NS
            self.refusals += 1
            if self.refusals >= REFUSALS_BEFORE_HOLD and self.may_be_guided():
                self.refusals = 0
                self.await_hold(now_ns, patience_ns=0)

    def on_tick(self, now_ns):
        """End an active or pending session when the command stream goes silent."""
        if self.state != "idle" and now_ns - self.last_motion_ns > SILENCE_NS:
            self.end(now_ns)
            return True
        return False

    def needs_hold(self, now_ns):
        """Whether to request Hold now: it is awaited, but the autopilot does not report it.

        Another mode than Guided was chosen by the operator and is left alone.
        """
        if self.hold_due_ns is None or now_ns < self.hold_due_ns or not self.may_be_guided():
            return False
        self.hold_due_ns = now_ns + HOLD_PATIENCE_NS
        return True

    def on_status(self, mode, armed, now_ns):
        """Return True when the autopilot left Guided although no stop was commanded."""
        # The runtime does not wait for Hold any longer either, or it never did: the first
        # report shows that the robot was not in Guided.
        if mode == HOLD or not armed or (self.mode is None and mode != GUIDED):
            self.hold_due_ns = None
        self.mode = mode
        if (self.state == "active" and mode != GUIDED
                and now_ns - self.active_since_ns > STATUS_GRACE_NS):
            self.state = "idle"
            self.blocked, self.blocked_ns = True, now_ns
            return True
        return False

    def on_lost_status(self, now_ns):
        """The autopilot has fallen silent: control stays off until a stop is commanded."""
        if self.state != "idle":
            self.end(now_ns)
        self.blocked, self.blocked_ns = True, None

    def on_runtime_stop(self, now_ns):
        """The runtime has ended the session by itself; return True if that is news."""
        if (self.blocked and self.blocked_ns is not None and self.mode == HOLD
                and now_ns - self.blocked_ns <= LATE_ZERO_NS):
            self.blocked = False  # so it was not the operator's Hold
            return True
        if self.state == "idle":
            return False
        self.end(now_ns)
        return True


class CommandSessionNode(Node):
    def __init__(self, **node_options):
        super().__init__("cmd_session", **node_options)
        read_only = ParameterDescriptor(read_only=True)

        def name(parameter, default):
            return self.declare_parameter(parameter, default, descriptor=read_only).value

        mode_service = name("mode_service", "/ap/mode_switch")
        enable_service = name("enable_service", "/robocar/enable_control")
        status_topic = name("status_topic", "/ap/status")
        output_topic = name("runtime_output_topic", "/ap/cmd_vel")
        self.session = CommandSession(watch_mode=bool(mode_service and status_topic))
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.attempt = 0
        self.enable_started_ns = None
        self.attempt_stamp_ns = 0  # the same moment by the clock of the message stamps
        self.guided_since_ns = None  # when the switch to Guided was accepted, not yet reported
        self.motors_on = None  # what the last /ap/status said
        self.silent_ticks = 0  # since then
        self.motors_pub = self.create_publisher(Bool, "~/motors_on", LATCHED)
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 1)
        self.create_subscription(TwistStamped, "/cmd_vel_request", self.on_command, 1)
        if output_topic:
            self.create_subscription(TwistStamped, output_topic, self.on_runtime_output,
                                     qos_profile_sensor_data)
        self.enable_client = self.create_client(SetBool, enable_service)
        self.mode_client = self.mode_type = None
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
                self.mode_type = ModeSwitch
            if status_topic:
                self.create_subscription(Status, status_topic, self.on_status,
                                         qos_profile_sensor_data)
        self.create_timer(TICK_S, self.on_tick, clock=self.steady)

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
        self.attempt_stamp_ns = self.get_clock().now().nanoseconds
        self.guided_since_ns = None
        if self.mode_client is None:
            self.request_enable(attempt)
        elif not self.mode_client.service_is_ready():
            self.finish(False, "mode service is not available")
        else:
            self.mode_client.call_async(self.mode_type.Request(mode=GUIDED)).add_done_callback(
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
        elif self.session.watch_mode and self.session.mode != GUIDED:
            self.guided_since_ns = self.now()  # on_status or on_tick goes on
        else:
            self.request_enable(attempt)

    def request_enable(self, attempt):
        self.guided_since_ns = None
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
            self.publish_stop()
            self.session.await_hold(self.now())

    def publish_stop(self):
        self.publisher.publish(velocity_message(0., 0., self.get_clock().now().to_msg()))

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
        self.guided_since_ns = None
        self.session.on_enabled(ok, self.now())
        if self.session.state == "active":
            self.get_logger().info("Control session enabled")
        elif not ok:
            self.get_logger().warning(f"Could not enable control: {detail}",
                                      throttle_duration_sec=2.0)

    def on_tick(self):
        now = self.now()
        self.silent_ticks += 1
        if self.motors_on and self.silent_ticks > STATUS_SILENCE_TICKS:
            self.get_logger().error("The autopilot is silent: the run is over. "
                                    "Enable the controller again when /ap/status is back")
            self.report_motors(False)
            self.session.on_lost_status(now)
            self.publish_stop()
        if self.session.state == "enabling":
            if (self.is_current_attempt(self.attempt, now) and self.guided_since_ns is not None
                    and now - self.guided_since_ns > GUIDED_PATIENCE_NS):
                self.request_enable(self.attempt)
        elif self.session.on_tick(now):
            self.publish_stop()
        if self.session.needs_hold(now) and self.mode_client is not None:
            self.get_logger().info("Hold is not reported after a stop: requesting it")
            self.mode_client.call_async(self.mode_type.Request(mode=HOLD))

    def report_motors(self, on):
        """Tell the controllers whether the robot can drive; False ends their run."""
        if on != self.motors_on:
            self.motors_on = on
            self.motors_pub.publish(Bool(data=on))

    def on_status(self, msg):
        self.silent_ticks = 0
        self.report_motors(bool(msg.armed and msg.flying))  # flying: Safety is released
        if self.session.on_status(msg.mode, bool(msg.armed), self.now()):
            self.get_logger().warning(
                f"Autopilot left Guided (mode {msg.mode}) without a commanded stop; "
                "control stays off until the controller stops")
        if (msg.mode == GUIDED and self.guided_since_ns is not None
                and self.is_current_attempt(self.attempt, self.now())):
            self.request_enable(self.attempt)

    def on_runtime_output(self, msg):
        # The runtime's last command before its own Hold request is an exact zero. One that is
        # older than this attempt has ended the session before and comes late.
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if (msg.twist.linear.x == 0. and msg.twist.angular.z == 0.
                and stamp >= self.attempt_stamp_ns):
            if self.session.on_runtime_stop(self.now()):
                self.get_logger().warning("The runtime ended the control session by itself; "
                                          "driving on as soon as Hold is reported")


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
