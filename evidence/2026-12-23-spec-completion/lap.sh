#!/bin/bash
# One recorded lap in a fresh Gazebo without a window, through cmd_session and robocar_runtime.
#
#   lap.sh OUTPUT "world options" "launch options" "run_lap options" ["degrees metres"]
#   lap.sh /tmp/laps/a "--light right" "scale:=0.02 turn:=0.005 drift:=4" \
#          "--first left --occupied right --light right" "4 0.02"
#
# The last argument puts the robot down askew: turned to the left and moved to the left.
# Source ROS, the workspace with my_robot and autorace_lane, and robocar_runtime first. Every
# lap that runs at the same time needs a ROS_DOMAIN_ID of its own.
set -u
out=$1; here=$(cd "$(dirname "$0")" && pwd)
export GZ_PARTITION="lap_$ROS_DOMAIN_ID" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export LIBGL_ALWAYS_SOFTWARE=1 PYTHONPATH="$here/stand_in:${PYTHONPATH:-}"
[ ! -e "$out" ] || { echo "$out exists"; exit 1; }
mkdir -p "$(dirname "$out")"
# The options are lists of words on purpose.
# shellcheck disable=SC2086
python3 "$here/make_world.py" "$out.sdf" $2 || exit 1
# shellcheck disable=SC2086
setsid ros2 launch "$here/spec_lap.launch.py" world:="$out.sdf" log:="$out" $3 \
  > "$out.launch.log" 2>&1 & world=$!
trap 'kill -INT -- -$world; sleep 8; kill -KILL -- -$world 2>/dev/null' EXIT

service() { gz service -s "/world/autorace_2026/$1" --reqtype "gz.msgs.$2" \
  --reptype gz.msgs.Boolean --timeout 6500 --req "$3"; }

id=
for _ in $(seq 60); do
  id=$(timeout 5 gz model -m robocar -p 2>/dev/null | sed -n 's/^Model: \[\([0-9]*\)\]/\1/p')
  [ -n "$id" ] && break
  sleep 1
done
[ -n "$id" ] || { echo "the robot has not appeared"; exit 1; }
# run_lap.py takes the true place of the robot from this plugin.
service entity/system/add EntityPlugin_V "entity: {id: $id, type: MODEL} plugins: {
  name: \"gz::sim::systems::PosePublisher\" filename: \"gz-sim-pose-publisher-system\"
  innerxml: \"<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose><use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>25</update_frequency>\"}"
aside=0
if [ -n "${5:-}" ]; then
  read -r degrees aside <<< "$5"
  service set_pose Pose "$(python3 -c "
import math, sys
half = math.radians(float(sys.argv[1])) / 2
print(f'name: \"robocar\", position: {{x: -1.42, y: {-1.74 + float(sys.argv[2])}, z: 0.043}}, '
      f'orientation: {{z: {math.sin(half)}, w: {math.cos(half)}}}')" "$degrees" "$aside")"
  sleep 2
fi
# shellcheck disable=SC2086
timeout 780 python3 "$here/../2026-12-03-full-lap/run_lap.py" "$out" --aside "$aside" $4
