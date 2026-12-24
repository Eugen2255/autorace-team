#!/bin/bash
# real_lap.sh NAME DOMAIN LAYOUT "launch options": a lap in Gazebo as on the real robot.
# The place of the robot at the start and in the braking zone, its speed and its fastest turn come
# from robocar_real.yaml, LAYOUT is one of those in real_blocks.py, and the result goes to
# /tmp/laps/NAME. These may stand before the command:
# MAX_SPEED=.10 MAX_TURN=.45 OCCUPIED=right (the parking cell) GATE_WAIT=4
# (seconds until the arm rises) WHEEL_LAG_S=0 (the wheels of the real robot answer 0.2 s late).
# Source ROS, the workspace with my_robot and autorace_lane, and robocar_runtime first.
# RUNTIME_SRC is the folder of robocar_runtime with the limits 0.30 m/s and 0.80 rad/s
# (evidence/2026-12-23-humble-check); this script lowers the turn in its own copy.
set -eu
here=$(cd "$(dirname "$0")" && pwd); E=$(cd "$here/../.." && pwd); W=$(mktemp -d); export ROS_DOMAIN_ID=$2
export WHEEL_LAG_S=${WHEEL_LAG_S:-0.2}
cp -r "$RUNTIME_SRC/robocar_runtime" "$W/"; export PYTHONPATH="$W:${PYTHONPATH:-}"
read -r behind inside speed turn < <(python3 -c "
import yaml
p = yaml.safe_load(open('$E/../autorace_lane/config/robocar_real.yaml'))['autorace_lap']['ros__parameters']
print(p['start_behind_m'], p['stop_inside_m'], '${MAX_SPEED:-}' or p['max_speed_mps'], '${MAX_TURN:-}' or p['max_turn_rps'])")
sed -i -e "s/max(-0.8, min(0.8, w))/max(-$turn, min($turn, w))/" -e 's/(0.25, 3.0)/(0.25, 0.75)/' "$W/robocar_runtime/core.py"
mkdir -p "$W/2026-12-03-full-lap"; cp -r "$E/2026-12-23-spec-completion" "$W/"
for d in 2026-12-23-place-correction 2026-12-24-far-walls 2026-12-24-review-fixes; do ln -s "$E/$d" "$W/$d"; done
cd "$W/2026-12-23-spec-completion"
python3 make_world.py "$W/plain.sdf" --light right
python3 "$here/real_blocks.py" "$3" "$W/plain.sdf" "$W/real.sdf" "$E/2026-12-03-full-lap/run_lap.py" "$W/2026-12-03-full-lap/run_lap.py"
# The world is ready, and the robot stands behind the line: the same in the script, the check and the controller.
sed -i -e "s#^python3 \"\$here/make_world.py\".*#cp $W/real.sdf \"\$out.sdf\"#" -e "s/x: -1.42,/x: -1.65,/" lap.sh
sed -i 's/samples\["poses"\]\[-1\]\[1\]+1.42) < .009/samples["poses"][-1][1]+1.65) < .012/' ../2026-12-03-full-lap/run_lap.py
sed -i 's/result = {"first": args.first,/result = {"start_ns": start, "first": args.first,/' ../2026-12-03-full-lap/run_lap.py
sed -i "s/\"use_imu_heading\": False,/\"use_imu_heading\": False, \"start_behind_m\": $behind, \"stop_inside_m\": $inside, \"max_turn_rps\": $turn, \"max_speed_mps\": $speed,/" spec_lap.launch.py
[ "$(cat spec_lap.launch.py lap.sh ../2026-12-03-full-lap/run_lap.py | grep -c 'max_turn_rps\|x: -1.65\|1.65) < .012\|"start_ns"')" = 4 ] || { echo "the lap scripts have changed"; exit 1; }
./lap.sh "/tmp/laps/$1" "" "correct_by_blocks:=false $4" \
  "--light right --blocks-nearer 1 --occupied ${OCCUPIED:-left} --gate-wait ${GATE_WAIT:-2.4}" "0 0"
