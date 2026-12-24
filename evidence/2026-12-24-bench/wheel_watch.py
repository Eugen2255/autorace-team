#!/usr/bin/env python3
"""Write down every movement of each wheel (MAVLink WHEEL_DISTANCE over USB).

Without --limit only telemetry is read and nothing but a request for how often messages should
come is sent. With --limit the Pixhawk is disarmed when a wheel is too fast or goes on turning in Hold.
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
WHEELS = ("LEFT ", "RIGHT")  # channel 0 is AUX5 and AUX6, channel 1 is AUX3 and AUX4


def open_port(port):
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    tty.setraw(fd)
    mode = termios.tcgetattr(fd)
    mode[2] |= termios.CLOCAL | termios.CREAD
    mode[4] = mode[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, mode)
    return fd


class Guard:
    """Says when the motors must be cut: a wheel is too fast, or it goes on turning in Hold."""

    def __init__(self, limit):
        self.limit, self.seen, self.since = limit, [], None

    def check(self, now, here, armed, mode):
        self.seen = [x for x in self.seen if now - x[0] <= .35] + [(now, here)]
        span = now - self.seen[0][0]
        if not armed or span < .15:
            self.since = None
            return None
        fast = max(abs(here[i] - self.seen[0][1][i]) for i in (0, 1)) / span
        if fast > self.limit:
            return "a wheel is too fast: %.2f m/s" % fast
        if mode != 4 or fast < .05:
            self.since = None
        elif self.since is None:
            self.since = now
        elif now - self.since > 1.5:              # the mode comes once a second
            return "a wheel goes on turning in Hold: %.2f m/s" % fast
        return None


def say(text, now=None):
    print(time.strftime("%H:%M:%S", time.localtime(now)), text, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=60.)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--limit", type=float, help="disarm the Pixhawk when a wheel is faster, m/s")
    args = parser.parse_args()
    end, fd, buf, asked, got = time.time() + args.minutes * 60., None, bytearray(), 0., 0.
    log = csv.writer(open(args.csv, "w", newline="", buffering=1), lineterminator="\n")
    log.writerow(["time", "left_m", "right_m", "servo1", "servo3", "servo7", "armed", "mode", "safety_blocks"])
    state, shown, servo, last = {"armed": None, "mode": None, "safety_blocks": None}, None, (0,) * 8, None
    runs, guard, cut, link = [None, None], Guard(args.limit or 9.), 0., None
    while time.time() < end:
        now = time.time()
        if fd is None:
            ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*"))
            if not ports:
                time.sleep(.5)
                continue
            try:
                fd, buf = open_port(ports[0]), bytearray()
                say("connected to " + ports[0])
            except OSError as error:
                say("cannot open %s: %s" % (ports[0], error))
                time.sleep(2.)
                continue
        try:
            if select.select([fd], [], [], .1)[0]:
                data = os.read(fd, 4096)
                if not data:
                    raise OSError("the cable was unplugged")
                buf += data
        except BlockingIOError:
            pass
        except OSError as error:
            say("link lost: %s" % error)
            os.close(fd)
            fd = None
            time.sleep(1.)
            continue
        now = time.time()
        for msgid, system, component, data in frames(buf):
            if msgid == 0 and component == 1:
                custom, _, _, base, _, _ = struct.unpack("<IBBBBB", data)
                state["armed"], state["mode"] = bool(base & 128), custom
                if args.limit and link is None:   # shows that the command to cut the motors gets through
                    os.write(fd, frame(76, struct.pack("<7fHBBB", 0, 21196, 0, 0, 0, 0, 0, 400, system, component, 0), 9))
                link = system, component
                if now - got > 1.5 and now - asked > 2.:
                    asked = now
                    for number, (wanted, period) in enumerate(((9000, 50000), (36, 100000), (1, 500000))):
                        os.write(fd, frame(76, struct.pack("<7fHBBB", wanted, period, 0, 0, 0, 0, 0, 511,
                                                           system, component, 0), number))
            elif msgid == 1:
                state["safety_blocks"] = not struct.unpack_from("<I", data, 4)[0] & 0x8000
            elif msgid == 36:
                servo = struct.unpack_from("<8H", data, 4)
            elif msgid == 77 and struct.unpack_from("<H", data.ljust(3, b"\0"))[0] == 400:
                say("answer to the command to cut the motors: %d (0 = accepted)" % data.ljust(3, b"\0")[2])
            elif msgid == 253:
                say("Pixhawk says: " + data[1:51].split(b"\0")[0].decode(errors="replace"))
            elif msgid == 9000:
                got, here = now, struct.unpack_from("<2d", data, 8)
                why = guard.check(now, here, state["armed"], state["mode"]) if args.limit else None
                if why and now - cut > .25:
                    cut = now
                    os.write(fd, frame(76, struct.pack("<7fHBBB", 0, 21196, 0, 0, 0, 0, 0, 400, *link, 0), 10))
                    say("GUARD, motors are cut: " + why)
                log.writerow(["%.3f" % now, "%.4f" % here[0], "%.4f" % here[1], servo[0], servo[2], servo[6],
                              state["armed"], state["mode"], state["safety_blocks"]])
                if last is None or min(abs(a) for a in here) == 0. and max(abs(a) for a in last) > .01:
                    say("counters: left %+.3f m, right %+.3f m" % here)
                    last = here
                for i in (0, 1):
                    step = here[i] - last[i]
                    if abs(step) > .0002:
                        if runs[i] is None:
                            runs[i] = {"t0": now, "from": last[i], "steps": [], "servo": []}
                        runs[i]["t1"] = now
                    if runs[i]:
                        runs[i]["steps"].append((now, here[i]))
                        runs[i]["servo"].append((servo[0], servo[2], servo[6]))
                        if now - runs[i]["t1"] > 1.5:
                            run, runs[i] = runs[i], None
                            path = here[i] - run["from"]
                            if abs(path) > .004 or len(run["steps"]) > 45:
                                pts = run["steps"]
                                speed = [(pts[k + 6][1] - pts[k][1]) / (pts[k + 6][0] - pts[k][0]) for k in range(len(pts) - 6)] or [0.]
                                out = ["%d..%d" % (min(c), max(c)) for c in zip(*run["servo"])]
                                say("%s wheel %+.3f m = %+.2f turns in %.1f s, speed %+.2f..%+.2f m/s, total %+.3f m | MAIN1 %s MAIN3 %s MAIN7 %s armed=%s" % (
                                    WHEELS[i], path, path / TURN, run["t1"] - run["t0"], min(speed), max(speed), here[i], *out, state["armed"]), run["t0"])
                last = here
        if state != shown and None not in state.values():
            say("state: armed=%(armed)s mode=%(mode)s safety_blocks=%(safety_blocks)s" % state)
            shown = dict(state)
    say("end of the recording")


if __name__ == "__main__":
    main()
