#!/bin/bash
# All scenarios of fake_robot.py at once, each in a domain of its own on this computer only.
# fake_all.sh [SCENARIO...]
here=$(cd "$(dirname "$0")" && pwd)
source ~/robocar_env.sh >/dev/null 2>&1
export ROS_LOCALHOST_ONLY=1 PYTHONPATH=$here/../2026-12-24-bench:$PYTHONPATH
cp "$here"/{floor_drive,fake_robot}.py "$(mktemp -d /tmp/fake-robot.XXXX)" && cd "$(ls -td /tmp/fake-robot.* | head -1)"
n=90; for s in ${@:-blocked released busy ahead behind beside pressed silent turned}; do ROS_DOMAIN_ID=$n timeout 115 python3 fake_robot.py $s > fake-$s.out 2>&1 & n=$((n+1)); done; wait
for s in ${@:-blocked released busy ahead behind beside pressed silent turned}; do grep -E '^(PASS|FAIL)' fake-$s.out || { echo "BROKEN $s"; tail -5 fake-$s.out; }; done
