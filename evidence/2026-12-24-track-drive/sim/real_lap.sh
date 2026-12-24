#!/bin/bash
# real_lap.sh NAME DOMAIN LAYOUT "launch options": a lap in Gazebo as on the real robot. The robot stands 23 cm behind
# the start line, the runtime turns no faster than 0.30 rad/s, and only the first straight is driven at 0.30 m/s.
# LAYOUT is one of those in real_blocks.py. The result goes to /tmp/laps/NAME. Source ROS, the workspace with my_robot
# and autorace_lane, and robocar_runtime first. RUNTIME_SRC is the folder of robocar_runtime with the limits
# 0.30 m/s and 0.80 rad/s (evidence/2026-12-23-humble-check); this script lowers the turn in its own copy.
set -eu
here=$(cd "$(dirname "$0")" && pwd); E=$(cd "$here/../.." && pwd); W=$(mktemp -d); export ROS_DOMAIN_ID=$2
cp -r "$RUNTIME_SRC/robocar_runtime" "$W/"; export PYTHONPATH="$W:${PYTHONPATH:-}"
sed -i -e 's/max(-0.8, min(0.8, w))/max(-0.3, min(0.3, w))/' -e 's/(0.25, 3.0)/(0.25, 0.75)/' "$W/robocar_runtime/core.py"
mkdir -p "$W/2026-12-03-full-lap"; cp -r "$E/2026-12-23-spec-completion" "$W/"
for d in 2026-12-23-place-correction 2026-12-24-far-walls; do ln -s "$E/$d" "$W/$d"; done
cd "$W/2026-12-23-spec-completion"
python3 make_world.py "$W/plain.sdf" --light right
python3 "$here/real_blocks.py" "$3" "$W/plain.sdf" "$W/real.sdf" "$E/2026-12-03-full-lap/run_lap.py" "$W/2026-12-03-full-lap/run_lap.py"
# The world is ready, and the robot stands behind the line: the same in the script, the check and the controller.
sed -i -e "s#^python3 \"\$here/make_world.py\".*#cp $W/real.sdf \"\$out.sdf\"#" -e "s/x: -1.42,/x: -1.65,/" lap.sh
sed -i 's/samples\["poses"\]\[-1\]\[1\]+1.42) < .009/samples["poses"][-1][1]+1.65) < .012/' ../2026-12-03-full-lap/run_lap.py
sed -i 's/"use_imu_heading": False,/"use_imu_heading": False, "start_behind_m": .23, "max_turn_rps": .30, "max_speed_mps": .10,/' spec_lap.launch.py
[ "$(cat spec_lap.launch.py lap.sh ../2026-12-03-full-lap/run_lap.py | grep -c 'max_turn_rps\|x: -1.65\|1.65) < .012')" = 3 ] || { echo "the lap scripts have changed"; exit 1; }
./lap.sh "/tmp/laps/$1" "" "correct_by_blocks:=false $4" "--light right --blocks-nearer 1" "0 0"
