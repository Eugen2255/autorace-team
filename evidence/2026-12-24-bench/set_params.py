#!/usr/bin/env python3
"""Write settings of the Pixhawk over USB and read them back. Refuses when it is armed or Safety is released."""
import argparse
import csv
import glob
import json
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
    20: ("PARAM_REQUEST_READ", [(I16, "param_index", 0), (U8, "target_system", 0), (U8, "target_component", 0), ("char", "param_id", 16)], 20, 214),
    22: ("PARAM_VALUE", [("float", "param_value", 0), (U16, "param_count", 0), (U16, "param_index", 0), ("char", "param_id", 16), (U8, "param_type", 0)], 25, 220),
    23: ("PARAM_SET", [("float", "param_value", 0), (U8, "target_system", 0), (U8, "target_component", 0), ("char", "param_id", 16), (U8, "param_type", 0)], 23, 168),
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



def open_port(port):
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    tty.setraw(fd)
    mode = termios.tcgetattr(fd)
    mode[2] |= termios.CLOCAL | termios.CREAD
    mode[4] = mode[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, mode)
    return fd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("settings", nargs="+", help="NAME to read, NAME=VALUE to write")
    parser.add_argument("--out", required=True, help="JSON with the values before and after")
    args = parser.parse_args()
    for key, (name, _, _, known) in DEFS.items():
        assert known is None or SEEDS[key] == known, (name, SEEDS[key], known)
    fd, buf = open_port(sorted(glob.glob("/dev/cu.usbmodem*"))[0]), bytearray()
    state, values = {"target": None, "armed": None, "mode": None, "blocked": None}, {}

    def spin(seconds, until):
        end = time.time() + seconds
        while time.time() < end and not until():
            if select.select([fd], [], [], .05)[0]:
                try:
                    buf.extend(os.read(fd, 4096))
                except BlockingIOError:
                    pass
            for msgid, system, component, data in frames(buf):
                if msgid == 0 and component == 1:
                    custom, _, _, base, _, _ = struct.unpack("<IBBBBB", data)
                    state.update(target=(system, component), armed=bool(base & 128), mode=custom)
                elif msgid == 1:
                    state["blocked"] = not struct.unpack_from("<I", data, 4)[0] & 0x8000
                elif msgid == 22:
                    values[data[8:24].split(b"\0")[0].decode()] = round(struct.unpack_from("<f", data)[0], 6)
        return until()

    def read(name):
        for _ in range(4):
            values.pop(name, None)
            os.write(fd, frame(20, struct.pack("<hBB16s", -1, *state["target"], name.encode())))
            if spin(1., lambda: name in values):
                return values[name]
        sys.exit("no answer about " + name)

    if not spin(4., lambda: state["target"]):
        sys.exit("no heartbeat")
    os.write(fd, frame(76, struct.pack("<7fHBBB", 1, 200000, 0, 0, 0, 0, 0, 511, *state["target"], 0)))
    spin(3., lambda: state["blocked"] is not None)
    print("armed=%(armed)s mode=%(mode)s safety_blocks=%(blocked)s" % state)
    names = [x.split("=")[0] for x in args.settings]
    before = {name: read(name) for name in names}
    print("before:", before)
    wanted = {x.split("=")[0]: float(x.split("=")[1]) for x in args.settings if "=" in x}
    if wanted:
        if state["armed"] or state["mode"] != 4 or state["blocked"] is not True:
            sys.exit("NOT WRITTEN: the robot must be disarmed, in Hold, with Safety blinking")
        for name, value in wanted.items():
            os.write(fd, frame(23, struct.pack("<fBB16sB", value, *state["target"], name.encode(), 9)))
            spin(1., lambda: values.get(name) == value)
        after = {name: read(name) for name in names}
        print("after: ", after)
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "before": before, "after": after}, open(args.out, "w"), indent=1)
        print("WRITTEN AND READ BACK" if all(after[k] == v for k, v in wanted.items()) else "THE VALUES DIFFER FROM WHAT WAS ASKED")
    os.close(fd)


if __name__ == "__main__":
    main()
