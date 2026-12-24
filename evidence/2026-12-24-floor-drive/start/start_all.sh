# usage: bash start_all.sh [log folder], by default ~/robocar_check_logs/<time>
# Starts the Agent, the camera, the lidar and, only if the robot is disarmed in Hold, robocar_runtime,
# each in its own window of the tmux session "robocar". Sends no arm, mode or drive command.
L=${1:-~/robocar_check_logs/$(date +%Y%m%d-%H%M%S)}; mkdir -p "$L"; echo "logs: $L"; source ~/robocar_env.sh; here=$(cd "$(dirname "$0")" && pwd)
start(){ local c="bash $here/$1.sh 2>&1 | tee $L/$1.log"; tmux kill-window -t "robocar:$1" 2>/dev/null  # left by a program that has ended
  if tmux has-session -t robocar 2>/dev/null; then tmux new-window -d -t robocar -n "$1" "$c"; else tmux new-session -d -s robocar -n "$1" -x 200 -y 50 "$c"; fi
  tmux set-option -w -t "robocar:$1" remain-on-exit on >/dev/null; }
fresh=; for p in /dev/ttyS3:agent /dev/video0:camera /dev/ttyS0:lidar; do n=${p##*:}
  if fuser -s ${p%%:*}; then echo "$n: the port is busy, not started"; else start $n; [ $n = agent ] && fresh=1; fi; done
[ $fresh ] && for i in $(seq 40); do sleep .5; [ "$(cat $L/agent.log 2>/dev/null | grep -c "replier created")" -ge 6 ] && break; done
S=$(timeout 10 ros2 topic echo /ap/status ardupilot_msgs/msg/Status --once --no-daemon --qos-reliability best_effort 2>/dev/null | grep -E "armed|mode|flying|failsafe" | tr '\n' ' ')
echo "Pixhawk in domain $ROS_DOMAIN_ID: ${S:-no answer}"
if pgrep -f "lib/robocar_runtime/runtime " >/dev/null; then echo "runtime: already running, not started"
else case "$S" in *"armed: false"*"mode: 4"*) start runtime; sleep 5;; *) echo "not disarmed in Hold, the runtime is not started";; esac; fi
tmux list-windows -t robocar -F '#{window_name} stopped=#{pane_dead}'
