#!/usr/bin/env python3
"""Turn each motor alone for a moment (MAV_CMD_DO_MOTOR_TEST over USB) and measure both wheels.

The robot must stand with its wheels in the air. Without --go the motors are not asked to turn.
The Pixhawk ends every step by itself after its time, also when the cable is pulled out.
"""
import argparse
import csv
import glob
import os
import select
import struct
import sys
import termios
import time
import tty

U8, U16, I16, U32, U64 = "uint8_t", "uint16_t", "int16_t", "uint32_t", "uint64_t"
# id: (name, fields in wire order, payload size, known checksum seed)
DEFS = {
    0: ("HEARTBEAT", [(U32, "custom_mode", 0)] + [(U8, n, 0) for n in (
        "type", "autopilot", "base_mode", "system_status", "mavlink_version")], 9, 50),
    1: ("SYS_STATUS", [(U32, "onboard_control_sensors_" + n, 0) for n in ("present", "enabled", "health")]
        + [(U16, "load", 0), (U16, "voltage_battery", 0), (I16, "current_battery", 0)]
        + [(U16, n, 0) for n in ("drop_rate_comm", "errors_comm", "errors_count1", "errors_count2",
                                 "errors_count3", "errors_count4")] + [("int8_t", "battery_remaining", 0)], 31, 124),
    36: ("SERVO_OUTPUT_RAW", [(U32, "time_usec", 0)] + [(U16, "servo%d_raw" % i, 0) for i in range(1, 9)]
         + [(U8, "port", 0)], 21, 222),
    76: ("COMMAND_LONG", [("float", "param%d" % i, 0) for i in range(1, 8)]
         + [(U16, "command", 0)] + [(U8, n, 0) for n in ("target_system", "target_component", "confirmation")], 33, 152),
    77: ("COMMAND_ACK", [(U16, "command", 0), (U8, "result", 0)], 3, 143),
    253: ("STATUSTEXT", [(U8, "severity", 0), ("char", "text", 50)], 51, 83),
    9000: ("WHEEL_DISTANCE", [(U64, "time_usec", 0), ("double", "distance", 16), (U8, "count", 0)], 137, None),
}


def crc16(data, crc=0xFFFF):
    for byte in data:
        tmp = (byte ^ crc) & 0xFF
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def seed(name, fields):
    crc = crc16((name + " ").encode())
    for kind, field, size in fields:
        crc = crc16((kind + " " + field + " ").encode(), crc)
        if size:
            crc = crc16(bytes([size]), crc)
    return (crc & 0xFF) ^ (crc >> 8)


SEEDS = {key: seed(name, fields) for key, (name, fields, _, _) in DEFS.items()}


def frame(msgid, payload, seq=0):
    body = struct.pack("<BBBBBB", len(payload), 0, 0, seq, 255, 190) + msgid.to_bytes(3, "little") + payload
    return b"\xfd" + body + struct.pack("<H", crc16(body + bytes([SEEDS[msgid]])))


def frames(buf):
    """Take whole checked messages out of buf: (id, system, component, payload)."""
    out = []
    while buf:
        if buf[0] not in (0xFD, 0xFE):
            del buf[0]
            continue
        v2 = buf[0] == 0xFD
        head = 10 if v2 else 6
        if len(buf) < head:
            break
        size = head + buf[1] + 2 + (13 if v2 and buf[2] & 1 else 0)
        if len(buf) < size:
            break
        msgid = int.from_bytes(buf[7:10], "little") if v2 else buf[5]
        end = head + buf[1]
        if msgid in SEEDS:
            if crc16(bytes(buf[1:end]) + bytes([SEEDS[msgid]])) != struct.unpack("<H", buf[end:end + 2])[0]:
                del buf[0]
                continue
            who = (buf[5], buf[6]) if v2 else (buf[3], buf[4])
            out.append((msgid, who[0], who[1], bytes(buf[head:end]).ljust(DEFS[msgid][2], b"\0")))
        elif len(buf) > size and buf[size] not in (0xFD, 0xFE):
            del buf[0]
            continue
        del buf[:size]
    return out


def self_test():
    for key, (name, _, _, known) in DEFS.items():
        assert known is None or SEEDS[key] == known, (name, SEEDS[key], known)
    payload = struct.pack("<Q16dB", 7, 1.5, -2.25, *([0.] * 14), 2)
    beat = frame(0, struct.pack("<IBBBBB", 4, 10, 3, 81, 4, 3))
    buf = bytearray(b"noise" + frame(9000, payload) + beat[:7])
    got = frames(buf)
    assert [g[0] for g in got] == [9000], got
    assert struct.unpack("<Q16dB", got[0][3])[1:3] == (1.5, -2.25)
    buf += beat[7:]
    assert [g[0] for g in frames(buf)] == [0] and not buf
    # a stray start byte: the reader waits for its false length, then finds the real messages
    buf = bytearray(b"\xfd" + frame(9000, payload) + beat * 12)
    assert [g[0] for g in frames(buf)][:2] == [9000, 0]
    spoiled = bytearray(frame(9000, payload))
    spoiled[20] ^= 1
    assert [g[0] for g in frames(spoiled + beat * 12)][0] == 0
    print("self test passed, checksum seed of WHEEL_DISTANCE is", SEEDS[9000])


TURN = 0.26704  # metres in one turn of a wheel, 2 * pi * 0.0425

def open_port(port):
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    tty.setraw(fd)
    mode = termios.tcgetattr(fd)
    mode[2] |= termios.CLOCAL | termios.CREAD
    mode[4] = mode[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, mode)
    return fd


MOTORS = {3: "LEFT motor (MAIN1)", 4: "RIGHT motor (MAIN3)"}
STEP_S, PAUSE_S = 1.5, 2.
MOST_PERCENT = 60


class Stop(Exception):
    pass


class Pixhawk:
    def __init__(self, path):
        self.fd, self.buf, self.log = open_port(sorted(glob.glob("/dev/cu.usbmodem*"))[0]), bytearray(), None
        self.target = self.armed = self.mode = self.blocked = self.wheels = None
        self.servo, self.answers, self.beat, self.points = (0,) * 8, [], 0., []
        self.log = csv.writer(open(path, "w", newline="", buffering=1))
        self.log.writerow(["time", "left_m", "right_m", "servo1", "servo3", "servo7", "armed", "mode", "safety_blocks"])

    def command(self, number, *params):
        params = list(params) + [0.] * (7 - len(params))
        os.write(self.fd, frame(76, struct.pack("<7fHBBB", *params, number, *self.target, 0)))

    def spin(self, seconds, until=lambda: False):
        end = time.time() + seconds
        while time.time() < end:
            if select.select([self.fd], [], [], .05)[0]:
                try:
                    self.buf += os.read(self.fd, 4096)
                except BlockingIOError:
                    pass
            now = time.time()
            for msgid, system, component, data in frames(self.buf):
                if msgid == 0 and component == 1:
                    custom, _, _, base, _, _ = struct.unpack("<IBBBBB", data)
                    self.target, self.armed, self.mode, self.beat = (system, component), bool(base & 128), custom, now
                elif msgid == 1:
                    self.blocked = not struct.unpack_from("<I", data, 4)[0] & 0x8000
                elif msgid == 36:
                    self.servo = struct.unpack_from("<8H", data, 4)
                elif msgid == 77:
                    self.answers.append(struct.unpack_from("<HB", data))
                elif msgid == 253:
                    print("      Pixhawk says:", data[1:51].split(b"\0")[0].decode(errors="replace"), flush=True)
                elif msgid == 9000:
                    self.wheels = struct.unpack_from("<2d", data, 8)
                    self.points.append((now, *self.wheels, self.servo[0], self.servo[2]))
                    self.log.writerow(["%.3f" % now, "%.4f" % self.wheels[0], "%.4f" % self.wheels[1], self.servo[0],
                                       self.servo[2], self.servo[6], self.armed, self.mode, self.blocked])
            if until():
                return True
            if self.beat and now - self.beat > 4.:
                raise Stop("the Pixhawk went silent")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", action="store_true", help="really turn the motors")
    parser.add_argument("--percent", type=int, nargs="+", default=[30, 40, 50, 60])
    parser.add_argument("--motors", type=int, nargs="+", default=[3, 4], choices=sorted(MOTORS))
    parser.add_argument("--wait", type=float, default=300., help="seconds given to the person at Safety")
    parser.add_argument("--csv", required=True)
    args = parser.parse_args()
    if max(map(abs, args.percent)) > MOST_PERCENT:
        sys.exit("not more than %d %%" % MOST_PERCENT)
    link = Pixhawk(args.csv)
    try:
        if not link.spin(4., lambda: link.target is not None):
            raise Stop("no heartbeat")
        for wanted, period in ((9000, 20000), (36, 50000), (1, 200000)):
            link.command(511, wanted, period)
        if not link.spin(4., lambda: None not in (link.wheels, link.blocked)):
            raise Stop("no wheel distance or no state of Safety")
        print("armed=%s mode=%s safety_blocks=%s wheels: left %+.3f right %+.3f m" % (
            link.armed, link.mode, link.blocked, *link.wheels), flush=True)
        if link.armed or link.mode != 4:
            raise Stop("the robot must be disarmed and in Hold")
        if args.go:
            if link.blocked:
                print("WAITING FOR SAFETY: hold the button until its light is steady", flush=True)
                if not link.spin(args.wait, lambda: not link.blocked):
                    raise Stop("Safety was not released in %.0f s" % args.wait)
            print("Safety is released, the first motor turns in 8 s", flush=True)
            if link.spin(8., lambda: link.blocked):
                raise Stop("Safety was pressed")
        for motor in args.motors:
            for percent in args.percent:
                start, link.points, link.answers = link.wheels, [], []
                print("%s  %s at %+d %% for %.1f s" % (time.strftime("%H:%M:%S"), MOTORS[motor], percent, STEP_S), flush=True)
                if not args.go:
                    link.spin(.2)
                    continue
                link.command(209, motor, 0, percent, STEP_S)
                link.spin(STEP_S + .4)
                results = [r for c, r in link.answers if c == 209]
                if results != [0]:
                    raise Stop("the Pixhawk refused the motor test: %s" % (results or "no answer"))
                if link.blocked:
                    raise Stop("Safety was pressed")
                p = link.points
                speed = [max((abs(p[k + 10][w] - p[k][w]) / (p[k + 10][0] - p[k][0]) for k in range(len(p) - 10)), default=0.) for w in (1, 2)]
                pwm = [max(x[c] for x in p) for c in (3, 4)]
                print("      LEFT wheel %+.3f m (up to %.2f m/s), RIGHT wheel %+.3f m (up to %.2f m/s) | MAIN1 %d MAIN3 %d" % (
                    link.wheels[0] - start[0], speed[0], link.wheels[1] - start[1], speed[1], *pwm), flush=True)
                link.spin(PAUSE_S)
        print("ALL STEPS DONE" if args.go else "REHEARSED: no motor was asked to turn")
    except (Stop, OSError, KeyboardInterrupt) as error:
        print("STOP:", error or "interrupted")
    finally:
        try:
            link.spin(1.5, lambda: link.armed is False)
            if link.armed:
                link.command(400, 0.)
                link.spin(2., lambda: link.armed is False)
        except (Stop, OSError) as error:
            print("the state after the test is unknown:", error)
        print("end: armed=%s mode=%s safety_blocks=%s" % (link.armed, link.mode, link.blocked), flush=True)


if __name__ == "__main__":
    main()
