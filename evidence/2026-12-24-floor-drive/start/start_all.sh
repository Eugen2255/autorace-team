# usage: bash start_all.sh <log folder>
# Starts the Agent, the camera, the lidar and, only if the robot is disarmed in Hold, robocar_runtime,
# each in its own window of the tmux session "robocar". Sends no arm, mode or drive command.
L=$1; source ~/robocar_env.sh; here=$(cd "$(dirname "$0")" && pwd)
start(){ local c="bash $here/$1.sh 2>&1 | tee $L/$1.log"
  if tmux has-session -t robocar 2>/dev/null; then tmux new-window -d -t robocar -n "$1" "$c"; else tmux new-session -d -s robocar -n "$1" -x 200 -y 50 "$c"; fi
  tmux set-option -w -t "robocar:$1" remain-on-exit on >/dev/null; }
for p in /dev/ttyS3:agent /dev/video0:camera /dev/ttyS0:lidar; do fuser -s ${p%%:*} && echo "${p##*:}: the port is busy, not started" || start ${p##*:}; done
for i in $(seq 40); do sleep .5; [ "$(grep -c "replier created" $L/agent.log 2>/dev/null)" -ge 6 ] && break; done
S=$(timeout 10 ros2 topic echo /ap/status ardupilot_msgs/msg/Status --once --no-daemon --qos-reliability best_effort 2>/dev/null | grep -E "armed|mode|flying|failsafe" | tr '\n' ' ')
echo "Pixhawk in domain $ROS_DOMAIN_ID: ${S:-no answer}"
case "$S" in *"armed: false"*"mode: 4"*) start runtime; sleep 5;; *) echo "not disarmed in Hold, the runtime is not started";; esac
tmux list-windows -t robocar -F '#{window_name} stopped=#{pane_dead}'
