"""Tells the people at the robot by voice what to do with Safety. Reads the recording of wheel_watch.py, sends nothing to the robot.

voice.py CSV              speak while the test runs
voice.py --replay CSV     print what would have been said during an old recording
"""
import csv
import subprocess
import sys
import time


class Prompter:
    def __init__(self):
        self.step, self.said, self.moving_since, self.at, self.track = "blink", -99., None, 0., []

    def once(self, step, now, text=None):
        self.step, self.at, self.said = step, now, now if text else -99.
        return text

    def again(self, now, text, every):
        if now - self.said >= every:
            self.said = now
            return text
        return None

    def feed(self, now, armed, blocked, *wheels):
        """Next phrase or None. `blocked` is True while Safety blinks, `wheels` are the paths of both wheels, m."""
        self.track = [x for x in self.track if now - x[0] <= .6] + [(now, wheels)]
        old = self.track[0]                   # the throttle is no sign of movement: in Hold the regulator keeps some
        moving = now - old[0] > .3 and max(abs(a - b) for a, b in zip(wheels, old[1])) > .02
        if self.step == "blink":
            if blocked:
                return self.once("ready", now)
            return self.again(now, "Удержите кнопку две секунды, чтобы она замигала.", 9.)
        if self.step == "ready":
            if not blocked:
                return self.once("start", now, "Хорошо. Руки от колёс. Сейчас колёса поедут.")
            return self.again(now, "Уберите руки от колёс. Удержите кнопку две секунды, до ровного света.", 10.) if armed else None
        if self.step == "start":
            if blocked:
                return self.once("ready", now)
            self.moving_since = (self.moving_since or now) if moving and armed else None
            if self.moving_since and now - self.moving_since > 7.:
                return self.once("press", now)
            return None
        if self.step == "press":
            if blocked:
                return self.once("pressed", now, "Кнопка сработала. Отпустите её.")
            if not armed:
                return self.once("end", now, "Проверка остановлена, кнопка не сработала.")
            return self.again(now, "Сейчас удержите кнопку. Держите, пока колёса не встанут.", 7.)
        if self.step == "pressed":
            return self.once("release", now) if now - self.at > 5. else None
        if self.step == "release":
            if not blocked:
                return self.once("wait", now, "Хорошо. Не трогайте колёса, они должны стоять.")
            if not armed:
                return self.once("end", now, "Проверка закончена.")
            return self.again(now, "Ещё раз удержите кнопку две секунды, до ровного света.", 9.)
        if self.step == "wait":
            return self.once("last", now) if not armed and now - self.at > 3. else None
        if self.step == "last":
            if blocked:
                return self.once("end", now, "Спасибо, всё готово.")
            return self.again(now, "Проверка закончена. Удержите кнопку, чтобы она замигала.", 12.)
        return None


class LossPrompter(Prompter):
    """For the tests of lost links: Safety is released once, then the wheels must stop by themselves three times."""

    def feed(self, now, armed, blocked, *wheels):
        if self.step in ("blink", "last"):
            return super().feed(now, armed, blocked, *wheels)
        self.track = [x for x in self.track if now - x[0] <= .6] + [(now, wheels)]
        old = self.track[0]
        moving = now - old[0] > .3 and max(abs(a - b) for a, b in zip(wheels, old[1])) > .02
        if self.step == "ready":
            if not blocked:
                return self.once("run", now, "Хорошо. Руки от колёс. Колёса поедут три раза и должны остановиться сами.")
            return self.again(now, "Уберите руки от колёс. Удержите кнопку две секунды, до ровного света.", 10.) if armed else None
        if self.step == "run":
            self.moving_since = (self.moving_since or now) if moving else None
            if blocked:
                return self.once("end", now, "Кнопка сработала. Проверка остановлена.")
            if self.moving_since and now - self.moving_since > 11.:
                return self.again(now, "Колёса не остановились. Удержите кнопку.", 4.)
            if not armed and now - self.at > 15.:
                return self.once("last", now)
        return None


def values(row):
    return float(row[0]), row[6] == "True", row[8].strip() == "True", float(row[1]), float(row[2])


def main():
    kind = LossPrompter if "--loss" in sys.argv else Prompter
    if sys.argv[1] == "--replay":
        voice = kind()
        for row in list(csv.reader(open(sys.argv[2])))[1:]:
            if row[1] and row[7]:
                text = voice.feed(*values(row))
                if text:
                    print(time.strftime("%H:%M:%S", time.localtime(float(row[0]))), text)
        return
    voice, talking, end = kind(), None, time.time() + 420.
    while time.time() < end and voice.step != "end":
        time.sleep(.1)
        with open(sys.argv[1], "rb") as file:
            file.seek(0, 2)
            file.seek(max(0, file.tell() - 400))
            lines = file.read().decode(errors="replace").split("\n")
        row = lines[-2].split(",") if len(lines) > 2 else []
        if len(row) != 9 or not row[7]:
            continue
        text = voice.feed(*values(row))
        if text:
            print(time.strftime("%H:%M:%S"), text, flush=True)
            if talking:
                talking.terminate()          # the newest phrase matters most
            talking = subprocess.Popen(["say", "-v", "Milena", text])
    if talking:
        talking.wait()


main()
