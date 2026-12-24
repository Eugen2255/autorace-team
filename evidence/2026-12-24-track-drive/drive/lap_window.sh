#!/bin/bash
# lap_window.sh: the lap controller of the real robot in a tmux window of its own. It sends nothing until it is enabled.
source ~/robocar_env.sh >/dev/null 2>&1; source ~/autorace_ws/install/setup.bash
tmux kill-window -t robocar:lap 2>/dev/null
tmux new-window -d -t robocar -n lap "bash -c 'source ~/robocar_env.sh; source ~/autorace_ws/install/setup.bash; ros2 launch autorace_lane robocar_real.launch.py $* 2>&1 | tee ~/track-24/lap.log'"; tmux set-option -w -t robocar:lap remain-on-exit on >/dev/null
