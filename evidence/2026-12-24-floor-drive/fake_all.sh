#!/bin/bash
# All scenarios of fake_robot.py at once, each in a domain of its own on this computer only.
# fake_all.sh [SCENARIO...]
all=(blocked released busy ahead behind beside pressed silent turned covered "steps in" blinded refused "cut off"); [ $# = 0 ] && set -- "${all[@]}"
here=$(cd "$(dirname "$0")" && pwd)
source ~/robocar_env.sh >/dev/null 2>&1; source ~/autorace_ws/install/setup.bash
export ROS_LOCALHOST_ONLY=1 PYTHONPATH=$here/../2026-12-24-bench:$PYTHONPATH
cp "$here"/{floor_drive,fake_robot}.py "$(mktemp -d /tmp/fake-robot.XXXX)" && cd "$(ls -td /tmp/fake-robot.* | head -1)"
n=84; for s; do ROS_DOMAIN_ID=$n timeout 115 python3 fake_robot.py "$s" > "fake-$s.out" 2>&1 & n=$((n+1)); done; wait
for s; do grep -E '^(PASS|FAIL)' "fake-$s.out" || { echo "BROKEN $s"; tail -5 "fake-$s.out"; }; done
