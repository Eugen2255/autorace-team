"""Reads aloud what a program on the robot says: the lines of its log that begin with SAY. Runs on the Mac.

speak.py "ssh orangepi@ADDRESS" LOG    until the program has written "end:"; LOG is the full path on the robot
speak.py -                             the same from the standard input: race.sh gives it what ssh -t brings
speak.py --print LOCAL_LOG             only print the phrases of an old log
It sends nothing to the robot, so the drive does not depend on the voice.
"""
import collections
import shlex
import subprocess
import sys
import threading
import time


def phrase(line):
    """(text, at once) of a line of the log, or None."""
    for mark, at_once in (("SAY! ", True), ("SAY ", False)):
        if line.startswith(mark):
            return line[len(mark):].strip(), at_once
    return None


class Voice:
    """Says one phrase after the other. An urgent one cuts off the current one and those that wait."""

    def __init__(self, command=("say", "-v", "Milena")):
        self.command, self.queue, self.now, self.closed = command, collections.deque(), None, False
        self.lock = threading.Condition()
        self.thread = threading.Thread(target=self.run)
        self.thread.start()

    def add(self, text, at_once):
        with self.lock:
            if at_once:
                self.queue.clear()
                if self.now:
                    self.now.terminate()
            self.queue.append(text)
            self.lock.notify()

    def run(self):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.queue or self.closed)
                if not self.queue:
                    return
                self.now = subprocess.Popen([*self.command, self.queue.popleft()])
            self.now.wait()

    def close(self):
        with self.lock:
            self.closed = True
            self.lock.notify()
        self.thread.join()


def main():
    if sys.argv[1] == "--print":
        for line in open(sys.argv[2], encoding="utf-8"):
            if said := phrase(line):
                print(("! " if said[1] else "  ") + said[0])
        return
    voice = Voice()
    if sys.argv[1] == "-":
        try:
            for line in sys.stdin:
                line = line.rstrip()
                if said := phrase(line):
                    voice.add(*said)
                # ssh -t leaves the terminal raw, so a new line needs its \r
                print(">>> " + said[0] if said else line, end="\r\n", flush=True)
        finally:
            voice.close()
        return
    log = subprocess.Popen([*shlex.split(sys.argv[1]), f"tail -n +1 -F {shlex.quote(sys.argv[2])} 2>/dev/null"], stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        for line in log.stdout:
            print(time.strftime("%H:%M:%S"), line.rstrip(), flush=True)
            if said := phrase(line):
                voice.add(*said)
            if line.startswith("end:"):
                break
    finally:
        log.terminate()
        voice.close()


if __name__ == "__main__":
    main()
