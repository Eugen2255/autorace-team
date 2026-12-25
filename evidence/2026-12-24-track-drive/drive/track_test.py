"""Let the lap controller drive a part of the real track, with spoken prompts: track_test.py UNTIL [--go]

UNTIL is the stage of the lap at which the robot has to stop: start/stopped, bumps, roadworks, finished... The names and the
longest way to each are in stages.py.
The lap controller (robocar_real.launch.py) drives. This program arms the robot, switches the controller on after
the person at Safety has released the button, and switches it off at UNTIL, after too long a way or time, and when
something goes wrong. The robot starts at the green light. Without --go nothing is armed or moved.
Lines that begin with SAY are read aloud by speak.py on the Mac.
"""
import argparse
import atexit
import math
import os
import queue
import sys
import threading
import time

import numpy as np
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from autorace_lane.check_robocar_sensors import COMMAND_TOPIC, command_path
from autorace_lane.start_brake import signal_color
from floor_drive import ROBOT_DOMAIN, FloorDrive
from stages import WAYS, is_over
from wheels import ArmMotors, HOLD, Stop, Trigger, ignore_signals, init

TOPICS = ("stage", "status", "signal", "first_block", "free_cell", "barrier", "correction")
PHRASES = {
    "start/accelerating": "Зелёный. Поехал.", "start/braking": "Вижу зону торможения.",
    "start/stopped": "Остановился в зоне.", "to_bumps": "Еду в поворот.", "bumps": "Неровности и зигзаг.",
    "to_roadworks": "Подъезжаю к стройке.", "roadworks": "Стройка.", "to_parking": "Еду к парковке.",
    "parking/survey_turn": "Парковка. Ищу свободное место.", "parking/entering": "Заезжаю.",
    "parking/parked": "Стою на парковке.", "to_gate": "Еду к шлагбауму.", "gate/approach": "Ищу стоп-линию.",
    "gate/waiting_gate": "Стою у шлагбаума. Поднимите стрелу.", "gate/to_finish": "Еду к финишу.", "finished": "Финиш.",
}
# The robot stands in every stage while it cannot see. It is told only after a second: a single lost picture is no news.
NO_SIGHT = {
    **dict.fromkeys(("waiting_for_frame", "invalid_frame_stamp", "stale_frame", "camera_silent", "incomplete_frame"),
                    "Стою. Нет картинки с камеры."),
    "camera_covered": "Стою. Камера закрыта.",
    **dict.fromkeys(("scan_unavailable", "stale_scan"), "Стою. Лидар не видит, что впереди."),
    **dict.fromkeys(("odometry_unavailable", "stale_odometry"), "Стою. Нет данных о движении колёс."),
}
STANDS = ("start/waiting_green", "gate/waiting_gate", "finished")  # stages in which the robot may stand for long


class OwnThread:
    """What is printed goes to the file from a thread of its own: the memory card of the robot can be busy for seconds."""
    def __init__(self, stream):
        self.stream, self.texts = stream, queue.SimpleQueue()
        self.thread = threading.Thread(target=self.write_out, daemon=True)
        self.thread.start()

    def write(self, text):
        self.texts.put(text)
        return len(text)

    def flush(self):
        """The thread does it after every text."""

    def write_out(self):
        while (text := self.texts.get()) is not None:
            self.stream.write(text)
            self.stream.flush()

    def finish(self):
        self.texts.put(None)
        self.thread.join(20.)


class Silence:
    """Seconds without news, counting only the time in which this program was able to listen.

    When the program itself is held up, the news wait for it, and its own pause must not stop the robot.
    """
    def __init__(self, now):
        self.heard_at, self.asked_at, self.seconds = None, now, 0.

    def after(self, heard_at, now):
        self.seconds = self.seconds + min(now - self.asked_at, .2) if heard_at == self.heard_at else 0.
        self.heard_at, self.asked_at = heard_at, now
        return self.seconds


class TrackTest(FloorDrive):
    def __init__(self):
        super().__init__(False)  # the commands of this node go to a topic that nobody reads
        self.seen, self.news = {}, []
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for name in TOPICS:
            self.create_subscription(String, "/autorace_lap/" + name, lambda m, key=name: self.on_news(key, m.data), latched)
        self.setter = self.create_client(SetParameters, "/autorace_lap/set_parameters")
        self.getter = self.create_client(GetParameters, "/autorace_lap/get_parameters")
        self.light, self.light_at, self.eye = None, 0., None

    def on_news(self, key, value):
        self.seen[key] = value
        self.news.append((time.time(), key, value))

    def on_picture(self, msg):
        now = time.monotonic()
        if now - self.light_at < .2:
            return
        picture = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :3*msg.width]
        picture = picture.reshape(msg.height, msg.width, 3)
        self.light = signal_color(picture[..., ::-1].copy() if msg.encoding == "rgb8" else picture.copy())
        self.light_at = now

    def wait_for_red(self, seconds):
        """The person at the robot needs time to step back, so the start must not find a green light."""
        self.eye = self.eye or self.create_subscription(Image, "/camera/image_raw", self.on_picture, qos_profile_sensor_data)
        end, said, since = time.monotonic() + seconds, time.monotonic() - 12., None
        while time.monotonic() < end:
            self.spin(.05)
            now = time.monotonic()
            since = (since or now) if self.light == "red" and now - self.light_at < .6 else None
            if since and now - since > .8:
                return
            if since is None and now - said > 15. and self.light_at:
                said = now
                self.say("Включите на светофоре красный.")
        raise Stop("no red light")

    def commands(self):
        """Who sends the commands of motion and who carries them out."""
        return command_path(self.get_publishers_info_by_topic(COMMAND_TOPIC), self.get_subscriptions_info_by_topic(COMMAND_TOPIC))

    def switch(self, on, seconds=3.):
        if on:
            self.news.clear()  # the stages of an earlier lap
        answer = self.call(self.setter, SetParameters.Request(
            parameters=[Parameter("enabled", value=on).to_parameter_msg()]), seconds).results[0]
        self.marks.append((time.time(), f"enabled {on}: {answer.successful}"))
        if not answer.successful:
            raise Stop("the controller refused: " + answer.reason)

    def is_enabled(self):
        return self.call(self.getter, GetParameters.Request(names=["enabled"])).values[0].bool_value

    def follow(self, until, metres, seconds):
        """Tell what the controller does, and return when it has reached the stage."""
        began = moved = time.monotonic()
        way, place, first, blind_since, told, on_at = 0., None, self.poses[-1], None, False, began
        silence = Silence(began)
        while True:
            self.spin(.02)
            news, self.news = self.news, []
            for t, key, value in news:
                self.marks.append((t, f"{key} {value}"))
                x, y = self.poses[-1][1] - first[1], self.poses[-1][2] - first[2]
                print("%6.1f s %5.2f m  %s: %s" % (time.monotonic() - began, way, key, value), flush=True)
                if key == "stage" and value in PHRASES:
                    self.say(PHRASES[value])
                if key == "stage" and is_over(until, value):
                    self.switch(False)
                    if value == until:
                        return
                    raise Stop(f"{until} was left out, the robot is at {value}, its reason is in lap.log")
                if key == "signal" and value in ("red", "yellow") and self.seen["stage"] == "start/waiting_green":
                    self.say("Вижу красный.") if not any("Вижу красный" in m for _, m in self.marks) else None
                if key == "status" and value == "obstacle_in_sweep":
                    self.say("Что-то мешает " + (self.side or "рядом") + ".")
            now, pose = time.monotonic(), self.poses[-1]
            if self.seen.get("status") not in NO_SIGHT:
                blind_since, told = None, False
            elif blind_since is None:
                blind_since = now
            elif now - blind_since > 1. and not told:
                told = True
                self.say(NO_SIGHT[self.seen["status"]])
            on_at = on_at if self.seen.get("status") == "disabled" else now
            step = 0. if place is None else math.hypot(pose[1] - place[1], pose[2] - place[2])
            if place is None or step > .02:
                way, place, moved = way + step, pose, now
            if silence.after(self.status_at, now) > 2.:  # the robot stands by now: cmd_session and the runtime do not wait for so long
                raise Stop("no news from the Pixhawk")
            if not (self.status.armed and self.status.flying):
                raise Stop(f"armed={self.status.armed} safety_off={self.status.flying} mode={self.status.mode}")
            if now - on_at > 1.:
                raise Stop("the controller has ended the run, its reason is in lap.log")
            if abs(pose[4]) > .45 or abs(pose[5]) > 1.2:
                raise Stop(f"too fast: {pose[4]:+.2f} m/s {pose[5]:+.2f} rad/s")
            if way > metres:
                raise Stop(f"{way:.1f} m driven without reaching {until}")
            if now - began > seconds:
                raise Stop(f"{seconds:.0f} s without reaching {until}")
            if self.seen["stage"] in STANDS:
                moved = now
            elif now - moved > 25.:
                raise Stop(f"stands for 25 s in {self.seen['stage']}: {self.seen.get('status')}")


def spoken(reason, armed):
    text = str(reason)
    if "safety_off=False" in text:
        return "Кнопка сработала, стою."
    if not armed:
        return "Проезд не начат, причина на экране."
    return "Стою. Проезд остановлен, причина на экране."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("until", choices=WAYS)
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--now", action="store_true", help="the light may be green already: five seconds after Safety is released")
    parser.add_argument("--fake", action="store_true", help="talk to fake_track.py, never in the domain of the robot")
    parser.add_argument("--metres", type=float, help="longest way, by default that of the stage")
    parser.add_argument("--seconds", type=float, default=600.)
    parser.add_argument("--wait", type=float, default=300., help="seconds given to the person at Safety")
    parser.add_argument("--out", default="track.npz")
    args = parser.parse_args()
    if args.fake == (os.environ.get("ROS_DOMAIN_ID") == ROBOT_DOMAIN):
        raise SystemExit("--fake belongs to a domain of its own, the robot to domain " + ROBOT_DOMAIN)
    init()
    sys.stdout = OwnThread(sys.stdout)
    atexit.register(sys.stdout.finish)
    node, ours, clean, off = TrackTest(), False, False, True
    try:
        if not node.wait(lambda: node.gaps and node.poses and "stage" in node.seen, 12.):
            raise Stop("no status, scans, odometry or lap controller")
        node.spin(1.5)
        turned = math.degrees(math.atan2(math.sin(node.mount[2]), math.cos(node.mount[2])))
        print("lidar in base_link: x %.3f y %.3f turned by %.1f deg" % (*node.mount[:2], turned), flush=True)
        if abs(turned) > 5.:  # ours is turned by 2
            raise Stop("the model has the lidar turned, start robocar_runtime with laser_rpy:='0 0 0.037'")
        if node.status.armed:
            raise Stop("the robot is armed already, somebody else controls it")
        if node.count_publishers("/ap/status") != 1:
            raise Stop("not one robot is in the domain")
        # The names of the nodes may come a little later than the nodes.
        if not node.wait(lambda: node.commands()["pass"] and node.commands()["publishers"], 3.):
            raise Stop(f"the way of the commands is not ours alone: {node.commands()}")
        if node.is_enabled() or not node.seen["stage"] in ("start/waiting_green", "finished"):
            raise Stop("the lap controller is at work already")
        node.show_gaps()
        print("before arming:", node.call(node.prearm, Trigger.Request()).message, "| mode", node.status.mode, flush=True)
        if args.go:
            if node.status.mode != HOLD:
                node.set_mode(HOLD)
            ours = True
            if not node.call(node.arm, ArmMotors.Request(arm=True)).result or not node.wait(lambda: node.status.armed, 2.):
                raise Stop("the Pixhawk refused to arm")
            print("ARMED in Hold", flush=True)
            node.spin(1.5)
            if node.status.flying:  # released earlier; the start has to be the decision of the person at the robot
                node.wait_for_button(False, "Удержите кнопку, пока она не замигает.", args.wait)
                node.say("Замигала, отпустите.")
                node.spin(3.)
            if not args.now:
                node.wait_for_red(args.wait)
            node.wait_for_button(True, "Когда все готовы, удержите кнопку до ровного света. " + (
                "Через пять секунд робот поедет." if args.now else "Робот поедет на зелёный."), args.wait)
            print("Safety is released", flush=True)
            if not node.wait(lambda: node.setter.service_is_ready(), 3.):
                raise Stop("the lap controller is gone")
            node.spin(1.)  # cmd_session tells the controller about it
            if args.now:
                node.say("Отойдите. Еду через пять секунд.")
                node.spin(5.)
                node.switch(True)
            else:
                node.wait_for_red(args.wait)
                node.destroy_subscription(node.eye)
                node.switch(True)
                node.say("Готов. Когда отойдёте, включите зелёный.")
            node.follow(args.until, args.metres or WAYS[args.until], args.seconds)
        else:
            node.say("Проверка голоса. Робот никуда не поедет.")
        clean = True
    except (Stop, KeyboardInterrupt) as reason:
        print("STOP:", reason, flush=True)
        if args.go or args.fake:
            node.say(spoken(reason, ours), at_once=True)
    finally:
        ignore_signals()
        if ours:
            try:
                node.switch(False, 1.)
            except Exception as error:
                print(f"switching off the controller FAILED: {error}", flush=True)
            off = node.switch_off()
            if off:
                node.say(("Проезд закончен. " if clean else "") + "Моторы выключены. " + (
                    "Удержите кнопку, чтобы она замигала." if node.released else "Кнопка мигает, больше не нажимайте."))
        if node.scans:
            node.save(args.out)
        if clean and off:
            print("DONE", flush=True)
        print(node.end_line(off), flush=True)
    return 0 if clean and off else 1


if __name__ == "__main__":
    raise SystemExit(main())
