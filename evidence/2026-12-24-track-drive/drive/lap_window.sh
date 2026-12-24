#!/bin/bash
# lap_window.sh [launch options]: the lap controller of the real robot in a tmux window of its own. It sends nothing until it is enabled.
# lap_window.sh stop: only ends it. Ctrl+C, unlike a closed window, lets record:=true finish its file, else ros2 bag info cannot read it.
source ~/robocar_env.sh >/dev/null 2>&1; source ~/autorace_ws/install/setup.bash
if tmux list-panes -t robocar:lap >/dev/null 2>&1; then
  tmux send-keys -t robocar:lap C-c
  for i in $(seq 40); do [ "$(tmux list-panes -t robocar:lap -F '#{pane_dead}')" = 0 ] || break; sleep .5; done
  tmux kill-window -t robocar:lap
fi
[ "${1:-}" = stop ] && exit
tmux new-window -d -t robocar -n lap "bash -c 'source ~/robocar_env.sh; source ~/autorace_ws/install/setup.bash; ros2 launch autorace_lane robocar_real.launch.py $* 2>&1 | tee ~/track-24/lap.log'"; tmux set-option -w -t robocar:lap remain-on-exit on >/dev/null
