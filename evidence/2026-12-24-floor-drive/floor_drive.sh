#!/bin/bash
# floor_drive.sh LOG ARGS: the drive on the robot. Its lines go to LOG, from which speak.py reads them aloud.
here=$(cd "$(dirname "$0")" && pwd)
source ~/robocar_env.sh >/dev/null 2>&1; source ~/autorace_ws/install/setup.bash
export PYTHONPATH=$here/../2026-12-24-bench:$PYTHONPATH  # wheels.py
log=$1; shift
python3 -u "$here/floor_drive.py" "$@" 2>&1 | tee "$log"
